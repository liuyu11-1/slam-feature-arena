"""Export SuperPoint or XFeat dense CNN and compare with the original implementation."""

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F

if __package__:
    from .run_dense import decode, load_backend, preprocess, read_gray, size_stride
else:
    from run_dense import decode, load_backend, preprocess, read_gray, size_stride


class DenseSuperPoint(nn.Module):
    """Select existing layers from a locally installed LightGlue SuperPoint instance."""

    def __init__(self, model, detector_only=False):
        super().__init__()
        blocks = []
        for i in range(1, 5):
            for suffix in "ab":
                blocks.extend([getattr(model, f"conv{i}{suffix}"), nn.ReLU()])
            if i < 4:
                blocks.append(model.pool)
        self.encoder = nn.Sequential(*blocks)
        self.features = None if detector_only else nn.Sequential(model.convDa, nn.ReLU(), model.convDb)
        self.detector = nn.Sequential(model.convPa, nn.ReLU(), model.convPb)

    def forward(self, image):
        x = self.encoder(image)
        if self.features is None:
            return self.detector(x)
        return self.features(x), self.detector(x)


class DenseXFeat(nn.Module):
    """Static inference adapter for verlab/accelerated_features (Apache-2.0)."""

    def __init__(self, net):
        super().__init__()
        self.net = copy.deepcopy(net)
        # Each 8x8 patch is flattened row-major before the first 1x1 projection.
        # Combine both operations into one strided convolution.
        first = self.net.keypoint_head[0].layer
        if first[0].weight.shape != (64, 64, 1, 1) or first[0].bias is not None:
            raise ValueError("Unexpected XFeat keypoint projection")
        conv = nn.Conv2d(1, 64, 8, stride=8, bias=False)
        with torch.no_grad():
            conv.weight.copy_(first[0].weight.reshape_as(conv.weight))
        first[0] = conv

    def forward(self, image):
        # Mean subtraction and instance normalization are done by preprocess().
        net = self.net
        level = net.block3(net.block2(net.block1(image) + net.skip1(image)))
        half = net.block4(level)
        quarter = net.block5(half)
        level = level + F.interpolate(half, scale_factor=2, mode="bilinear", align_corners=False)
        level = level + F.interpolate(quarter, scale_factor=4, mode="bilinear", align_corners=False)
        features = net.block_fusion(level)
        return features, net.keypoint_head(image), net.heatmap_head(features)


def reference_superpoint(model, image):
    # Capture the upstream raw convolution outputs before normalization and NMS.
    raw = {}
    hooks = [layer.register_forward_hook(
        lambda _, inputs, out, key=name: raw.__setitem__(key, out))
        for name, layer in (("features", model.convDb), ("logits", model.convPb))]
    try:
        features = model.extract(image, resize=None)
    finally:
        for hook in hooks:
            hook.remove()
    sparse = {key: value[0] for key, value in features.items()}
    sparse["scores"] = sparse["keypoint_scores"]
    return (raw["features"], raw["logits"]), sparse


@torch.no_grad()
def verify(original, infer, gray, extractor, top_k, detector_only):
    image = torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None]
    if extractor == "superpoint":
        expected, ref = reference_superpoint(original, image)
        if detector_only:
            expected = (expected[1],)
    else:
        expected = original.net(image)
        ref = original.detectAndCompute(image, top_k=top_k)[0]
    actual = infer(preprocess(gray, extractor))
    if len(actual) != len(expected):
        raise ValueError(f"Expected {len(expected)} outputs, got {len(actual)}")
    dense_errors = {}
    for raw, out in zip(expected, actual):
        np.testing.assert_allclose(out, raw.numpy(), rtol=1e-4, atol=2e-3)
        dense_errors[str(out.shape[1])] = float(np.max(np.abs(raw.numpy() - out)))
    xy, scores, desc = decode(actual, extractor, top_k, descriptors=not detector_only)
    # Ties and FP32 rounding can reorder keypoints. Compare by exact pixel address.
    lookup = {tuple(p): i for i, p in enumerate(xy.tolist())}
    pairs = [(i, lookup[tuple(p)]) for i, p in enumerate(ref["keypoints"].tolist())
             if tuple(p) in lookup]
    report = dict(output_bytes=sum(a.nbytes for a in actual),
                  max_abs_by_channels=dense_errors, torch_points=len(ref["keypoints"]),
                  onnx_points=len(xy), shared_pixels=len(pairs))
    if len(pairs) < 0.99 * max(len(xy), len(ref["keypoints"])):
        raise ValueError(f"Sparse coordinates diverged: {report}")
    if pairs:
        i, j = np.asarray(pairs).T
        if desc is not None:
            cosine = (ref["descriptors"].numpy()[i] * desc[j]).sum(axis=1)
            report["min_cosine"] = float(cosine.min())
        report["max_score_error"] = float(np.max(np.abs(ref["scores"].numpy()[i] - scores[j])))
        if report.get("min_cosine", 1) < 0.999 or report["max_score_error"] > 0.001:
            raise ValueError(f"Sparse scores or descriptors diverged: {report}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extractor", choices=("xfeat", "superpoint"), required=True)
    parser.add_argument("--repo", type=Path, required=True, help="Local accelerated_features or LightGlue checkout")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, nargs=2, default=(512, 512), metavar=("W", "H"))
    parser.add_argument("--top-k", type=int, default=500)
    parser.add_argument("--detector-only", action="store_true",
                        help="SuperPoint only: omit the descriptor head for LK tracking")
    parser.add_argument("--check", type=Path, nargs="+", help="Images for numerical checks")
    args = parser.parse_args()
    if args.detector_only and args.extractor != "superpoint":
        parser.error("--detector-only requires --extractor superpoint")
    stride = size_stride(args.extractor)
    if args.top_k < 1 or any(v < 32 or v % stride for v in args.size):
        parser.error(f"Use positive --top-k and --size dimensions >=32 divisible by {stride}")
    sys.path.insert(0, str(args.repo.resolve()))
    torch.set_num_threads(2)
    outputs = ["features", "logits"]
    if args.extractor == "superpoint":
        from lightglue import SuperPoint

        original = SuperPoint(max_num_keypoints=args.top_k).cpu().eval()
        net = DenseSuperPoint(original, args.detector_only).eval()
        if args.detector_only:
            outputs = ["logits"]
    else:
        from modules.xfeat import XFeat

        state = torch.load(args.repo / "weights" / "xfeat.pt", map_location="cpu", weights_only=True)
        original = XFeat(weights=state).cpu().eval()
        original.dev = torch.device("cpu")
        net = DenseXFeat(original.net).eval()
        outputs.append("reliability")
    w, h = args.size
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, torch.zeros(1, 1, h, w), str(args.out), opset_version=13,
                      dynamo=False, input_names=["image"], output_names=outputs)
    model = onnx.load(str(args.out))
    onnx.checker.check_model(model)
    print(json.dumps(dict(operators=sorted({n.op_type for n in model.graph.node}),
                          shape=[1, 1, h, w], model=str(args.out))))
    infer = load_backend(args.out, args.size)
    for path in args.check or [None]:
        gray = (read_gray(path, args.size) if path else
                np.random.default_rng(0).integers(0, 256, (h, w), dtype=np.uint8))
        print(json.dumps(dict(image=path.name if path else "seed0",
                              **verify(original, infer, gray, args.extractor, args.top_k,
                                       args.detector_only))))


if __name__ == "__main__":
    main()
