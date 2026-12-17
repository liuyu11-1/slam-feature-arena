"""Load LuSNAR stereo/time pairs directly from Moon_*.zip and score point matches.

Calibration references:
https://github.com/zqyu9/LuSNAR-dataset/issues/6#issuecomment-2609954882
https://github.com/zqyu9/LuSNAR-dataset/issues/1#issuecomment-2328124277
https://arxiv.org/abs/2407.06512

This is a depth-assisted reprojection reference. The right camera has no depth
file. Its visibility check uses a left-to-right z-buffer, so occlusion estimates
are approximate. The temporal mode additionally depends on camera extrinsics.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

F = 610.17784
C = 512.0
BASELINE = 0.31
SIDE = 1024


def _depth(data: bytes, sequence: int) -> np.ndarray:
    # The released PFM buffers are in image row order. Generic PFM readers
    # often flip them vertically. Parse the little/big-endian payload directly.
    kind, dims, scale, raw = data.split(b"\n", 3)
    if kind.strip() != b"Pf" or dims.split() != [b"1024", b"1024"] or abs(float(scale)) != 1:
        raise ValueError("Unexpected LuSNAR depth header")
    z = np.frombuffer(raw, dtype="<f4" if float(scale) < 0 else ">f4")
    z = z.reshape(SIDE, SIDE).astype(np.float32, copy=True)
    z[(z <= 0) | (z >= 65504) | ~np.isfinite(z)] = np.nan
    # Empirically verified by stereo photometric reprojection. Only Moon_9
    # stores range along the ray, while Moon_1 through Moon_8 store optical Z.
    if sequence == 9:
        r2 = ((np.arange(SIDE, dtype=np.float32) - C) / F) ** 2
        z /= np.sqrt(1 + r2[:, None] + r2[None, :])
    return z


def _right_zbuffer(z: np.ndarray) -> np.ndarray:
    """Splat left pixels to nearest right pixel, keeping the closest surface."""
    x = np.arange(SIDE, dtype=np.float32) - F * BASELINE / z
    rows, cols = np.nonzero(x >= -0.5)
    right = np.full_like(z, np.inf)
    np.minimum.at(right, (rows, np.rint(x[rows, cols]).astype(int)), z[rows, cols])
    return right


def _camera_pose(fields: list[bytes]) -> np.ndarray:
    # gt.txt body-to-world quaternion ordering is w,x,y,z. Camera optical
    # axes are right/down/forward, body axes forward/right/down.
    pose = np.array(fields[1:8], dtype=np.float64)
    w, x, y, z = pose[3:] / np.linalg.norm(pose[3:])
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    rotation = np.eye(3) + 2 * (w * cross + cross @ cross)
    a = np.deg2rad(20.0)
    camera = np.eye(4)
    camera[:3, :3] = rotation @ np.array([
        [0, -np.sin(a), np.cos(a)],
        [1, 0, 0],
        [0, np.cos(a), np.sin(a)],
    ])
    camera[:3, 3] = pose[:3] + rotation @ [1.0, -0.155, -1.5]
    return camera


def _relative_pose(data: bytes, t1: int, t2: int) -> np.ndarray:
    records = [line.split(b",") for line in data.splitlines() if line and not line.startswith(b"#")]
    ts = np.array([int(row[0]) for row in records], dtype=np.int64)

    def at(t: int) -> np.ndarray:
        idx = np.argmin(np.abs(ts - t))
        # Image filenames and gt.txt differ by up to 128 ns in the nine zips.
        if abs(ts[idx] - t) > 1000:
            raise ValueError(f"Missing synchronized pose for {t}")
        return _camera_pose(records[idx])

    return np.linalg.inv(at(t2)) @ at(t1)


@dataclass
class Pair:
    gray1: np.ndarray
    gray2: np.ndarray
    timestamp1: int
    timestamp2: int
    depth1: np.ndarray
    depth2: np.ndarray
    transform: np.ndarray | None  # None for rectified stereo

    def project(self, xy1: np.ndarray) -> np.ndarray:
        """Nx2 source (x,y) -> target pixels. NaN for unscorable projections."""
        points = np.asarray(xy1, dtype=np.float64).reshape(-1, 2)
        side = self.gray1.shape[0]
        scale = side / SIDE
        valid = np.all((points >= 0) & (points < side), axis=1)
        # OpenCV resize maps pixel centers by (x + 0.5) / scale - 0.5.
        src = (np.where(valid[:, None], points, 0) + 0.5) / scale - 0.5
        x, y = np.clip(np.rint(src), 0, SIDE - 1).astype(int).T
        z = self.depth1[y, x].astype(np.float64)
        if self.transform is None:
            dst = src.copy()
            dst[:, 0] -= F * BASELINE / z
        else:
            xyz = np.column_stack(((src - C) * z[:, None] / F, z))
            xyz = xyz @ self.transform[:3, :3].T + self.transform[:3, 3]
            z = xyz[:, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                dst = xyz[:, :2] * F / z[:, None] + C
        mapped = (dst + 0.5) * scale - 0.5
        valid &= (z > 0) & np.all((mapped >= 0) & (mapped < side), axis=1)
        ix, iy = np.clip(np.rint(np.where(valid[:, None], dst, 0)), 0, SIDE - 1).astype(int).T
        target = self.depth2[iy, ix]
        if self.transform is None:
            # A right z-buffer hole has no evidence of a nearer occluder.
            valid &= z <= 1.05 * target
        else:
            valid &= np.isfinite(target) & (np.abs(z - target) <= 0.05 * target)
        mapped[~valid] = np.nan
        return mapped

    def errors(self, xy1: np.ndarray, xy2: np.ndarray) -> np.ndarray:
        """One Euclidean error per match, in pixels of the returned images."""
        mapped = self.project(xy1)
        target = np.asarray(xy2, dtype=np.float64).reshape(-1, 2)
        if len(mapped) != len(target):
            raise ValueError("Different numbers of matched points")
        return np.linalg.norm(mapped - target, axis=1)


def load_pair(root: str | Path, sequence: int, index: int, other: int | None = None,
              size: int | None = 512) -> Pair:
    """Read a zero-based stereo pair, or left-to-left if other is a frame index."""
    prefix = f"Moon_{sequence}"
    side = SIDE if size is None else size
    if not 1 <= sequence <= 9 or side <= 0:
        raise ValueError("Expected sequence 1..9 and a positive image size")
    with ZipFile(Path(root) / f"{prefix}.zip") as archive:
        timestamps = sorted(int(Path(name).stem) for name in archive.namelist()
                            if name.startswith(f"{prefix}/image0/color/") and name.endswith(".png"))
        if index < 0 or (other is not None and other < 0):
            raise IndexError("Frame index cannot be negative")
        t1 = timestamps[index]
        t2 = t1 if other is None else timestamps[other]

        def gray(cam: int, t: int) -> np.ndarray:
            data = archive.read(f"{prefix}/image{cam}/color/{t}.png")
            img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None or img.shape != (SIDE, SIDE):
                raise ValueError(f"Invalid LuSNAR image at {t}")
            return img if side == SIDE else cv2.resize(img, (side, side), interpolation=cv2.INTER_AREA)

        def depth(t: int) -> np.ndarray:
            return _depth(archive.read(f"{prefix}/image0/depth/{t}.pfm"), sequence)

        first = gray(0, t1)
        second = gray(1 if other is None else 0, t2)
        z = depth(t1)
        if other is None:
            return Pair(first, second, t1, t2, z, _right_zbuffer(z), None)
        transform = _relative_pose(archive.read(f"{prefix}/gt.txt"), t1, t2)
        return Pair(first, second, t1, t2, z, depth(t2), transform)
