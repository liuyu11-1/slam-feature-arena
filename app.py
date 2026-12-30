"""Gradio Web Application for Open-Source CV & SLAM Feature Extraction & Matching."""

from __future__ import annotations

from typing import Optional, Tuple

import gradio as gr
import numpy as np

import src  # noqa: F401 - triggers registration of all extractors and matchers
from src.core import (
    REGISTRY,
    draw_matches,
    draw_single_features,
    get_device_str,
    run_extraction,
    run_matching,
)

# ModelScope provides a version-matched web client. Keep its installed Gradio
# instead of downgrading it to a different major version during the build.
_GRADIO_6 = int(gr.__version__.split(".", 1)[0]) >= 6


PRESETS = {
    "GFTT + LK (VINS-Mono / OpenVINS)": ("GFTT (Shi-Tomasi)", "LK Optical Flow (KLT)"),
    "FAST + BRIEF + BF-Hamming": ("FAST + BRIEF", "BF-Hamming (Ratio Test)"),
    "ORB + BF-Hamming (ORB-SLAM3)": ("ORB", "BF-Hamming (Ratio Test)"),
    "BRISK + FLANN-LSH": ("BRISK", "FLANN (KD-Tree / LSH)"),
    "AKAZE + FLANN-LSH": ("AKAZE", "FLANN (KD-Tree / LSH)"),
    "SIFT + FLANN (KD-Tree)": ("SIFT", "FLANN (KD-Tree / LSH)"),
    "SuperPoint + BF-L2": ("SuperPoint", "BF-L2 (Ratio Test)"),
    "SuperPoint + LightGlue": ("SuperPoint", "LightGlue"),
    "SuperPoint + LK (帧间跟踪)": ("SuperPoint", "LK Optical Flow (KLT)"),
    "ALIKED + LightGlue": ("ALIKED", "LightGlue"),
    "ALIKED + LK (帧间跟踪)": ("ALIKED", "LK Optical Flow (KLT)"),
    "XFeat + LighterGlue (轻量级深度上下文匹配)": ("XFeat", "LighterGlue (XFeat)"),
    "XFeat + LK (帧间跟踪)": ("XFeat", "LK Optical Flow (KLT)"),
    "XFeat + BF-L2 (端侧极速深度)": ("XFeat", "BF-L2 (Ratio Test)"),
    "RaCo + LightGlue": ("RaCo", "LightGlue"),
    "RaCo + LK (帧间跟踪)": ("RaCo", "LK Optical Flow (KLT)"),
    "SuperPoint + MNN + Ratio (双目 / 关键帧)": ("SuperPoint", "MNN + Ratio"),
    "ALIKED + MNN + Ratio": ("ALIKED", "MNN + Ratio"),
    "SuperPoint 自适应 + LK": ("SuperPoint (Adaptive)", "LK Optical Flow (KLT)"),
    "SuperPoint 自适应 + 曝光补偿 LK": ("SuperPoint (Adaptive)", "LK + Exposure"),
    "SuperPoint 网格选点 + LK": ("SuperPoint (Grid)", "LK Optical Flow (KLT)"),
    "SuperPoint 网格选点 + MNN + Ratio": ("SuperPoint (Grid)", "MNN + Ratio"),
    "SuperPoint 网格选点 + LightGlue": ("SuperPoint (Grid)", "LightGlue"),
    "XFeat 网格选点 + LK": ("XFeat (Grid)", "LK Optical Flow (KLT)"),
    "SIFT + LightGlue": ("SIFT", "LightGlue"),
    "LoFTR (无检测器端到端)": ("SuperPoint", "LoFTR (End-to-End)"),
    "LSD + Line-Band (PL-SLAM 线特征)": ("LSD (Line)", "Line-Band Matcher"),
}


def _on_extractor_change(extractor_name: str):
    compatible = REGISTRY.get_compatible_matchers(extractor_name)
    default_matcher = compatible[0] if compatible else None
    ext_cls = REGISTRY.get_extractor_cls(extractor_name)
    desc = f"**当前提取器 `{extractor_name}`**：{ext_cls.description}"
    return gr.update(choices=compatible, value=default_matcher), desc


def _apply_preset(preset_name: str):
    ext, mat = PRESETS[preset_name]
    compatible = REGISTRY.get_compatible_matchers(ext)
    ext_cls = REGISTRY.get_extractor_cls(ext)
    desc = f"**当前提取器 `{ext}`**：{ext_cls.description}"
    return ext, gr.update(choices=compatible, value=mat), desc


def _grid_row(feat, label="图 1") -> str:
    if feat is None or feat.lines is not None:
        return ""
    xy = np.clip((feat.keypoints * 8 / feat.image_size).astype(int), 0, 7)
    counts = np.bincount(xy[:, 0] + 8 * xy[:, 1], minlength=64)
    return f"| {label} 覆盖格数（8×8，≥1 点 / ≥3 点） | {(counts > 0).sum()} / {(counts >= 3).sum()} |\n"


def _format_single_metrics(metrics, feat) -> str:
    return (
        f"### 单图特征提取统计\n"
        f"| 指标 | 数值 |\n"
        f"| :--- | :--- |\n"
        f"| 特征提取算法 | `{metrics.extractor_name}` |\n"
        f"| 主机可用设备 | `{metrics.device}` |\n"
        f"| **提取到的特征数** | **{metrics.num_features_img1}** |\n"
        f"{_grid_row(feat)}"
        f"| **特征提取耗时** | **{metrics.extract_time_ms:.2f} ms** |\n"
        f"| **总耗时** | **{metrics.total_time_ms:.2f} ms** |\n"
    )


def _format_match_metrics(metrics, verified, feat1, feat2) -> str:
    tracking = metrics.matcher_name in ("LK Optical Flow (KLT)", "LK + Exposure")
    joint = metrics.matcher_name == "LoFTR (End-to-End)"
    label1 = "图 1 对应点数" if joint else "图 1 提取特征数"
    label2 = "图 2 跟踪点数" if tracking else ("图 2 对应点数" if joint else "图 2 提取特征数")
    grid = "" if joint else _grid_row(feat1) + ("" if tracking else _grid_row(feat2, "图 2"))
    ratio = 100 * metrics.num_inliers / max(1, metrics.num_matches)
    ext_detail = (
        f"{metrics.extract_time_ms:.2f} ms "
        f"(图1: {metrics.extract_time_img1_ms:.2f} ms / 图2: {metrics.extract_time_img2_ms:.2f} ms)"
    )
    ransac_row = (
        f"| RANSAC 几何验证耗时 | {metrics.ransac_time_ms:.2f} ms |\n"
        f"| **RANSAC 内点 / 原始匹配** | **{metrics.num_inliers} / {metrics.num_matches}** ({ratio:.1f}%) |\n"
        if verified
        else f"| **原始匹配数（未做几何验证）** | **{metrics.num_matches}** |\n"
    )
    notes_line = f"\n> {metrics.notes}" if metrics.notes else ""
    return (
        f"### 双图特征提取与匹配统计\n"
        f"| 指标 | 数值 |\n"
        f"| :--- | :--- |\n"
        f"| 算法组合 | `{metrics.extractor_name}` + `{metrics.matcher_name}` |\n"
        f"| 主机可用设备 | `{metrics.device}` |\n"
        f"| **{label1}** | **{metrics.num_features_img1}** |\n"
        f"| **{label2}** | **{metrics.num_features_img2}** |\n"
        f"{grid}{ransac_row}"
        f"| **特征提取耗时** | **{ext_detail}** |\n"
        f"| **特征匹配耗时** | **{metrics.match_time_ms:.2f} ms** |\n"
        f"| **总耗时 (提取 + 匹配{' + RANSAC' if verified else ''})** | **{metrics.total_time_ms:.2f} ms** |\n"
        f"{notes_line}"
    )


def run_pipeline_ui(
    img1: Optional[np.ndarray],
    img2: Optional[np.ndarray],
    extractor_name: str,
    matcher_name: str,
    max_keypoints: int,
    use_ransac: bool,
    ransac_thresh: float,
    show_unmatched: bool,
    show_lines: bool,
    show_outliers: bool,
    native_resolution: bool = False,
) -> Tuple[Optional[np.ndarray], str]:
    if img1 is None and img2 is None:
        return None, "⚠️ 请至少上传 **图像 1**（单图提取特征）或同时上传 **图像 1 + 图像 2**（双图特征匹配）。"

    # If user only uploaded img2, treat it as single-image extraction
    if img1 is None and img2 is not None:
        img1, img2 = img2, None

    try:
        # Single-image extraction mode
        if img2 is None:
            feat, metrics = run_extraction(
                img1, extractor_name, max_keypoints=int(max_keypoints), native_resolution=native_resolution
            )
            vis = draw_single_features(img1, feat)
            return vis, _format_single_metrics(metrics, feat)

        # Two-image extraction + matching mode
        feat1, feat2, match_res, metrics = run_matching(
            img1,
            img2,
            extractor_name=extractor_name,
            matcher_name=matcher_name,
            max_keypoints=int(max_keypoints),
            use_ransac=use_ransac,
            ransac_thresh=float(ransac_thresh),
            native_resolution=native_resolution,
        )
        vis = draw_matches(
            img1,
            img2,
            feat1,
            feat2,
            match_res,
            show_unmatched=show_unmatched,
            show_lines=show_lines,
            show_outliers=show_outliers,
        )
        verified = use_ransac and match_res.inlier_mask is not None and metrics.num_matches >= 8
        return vis, _format_match_metrics(metrics, verified, feat1, feat2)
    except Exception as exc:
        return None, f"❌ **运行出错**：{exc}"


def build_demo() -> gr.Blocks:
    extractors = REGISTRY.list_extractors()
    default_ext = "ORB" if "ORB" in extractors else extractors[0]
    default_matchers = REGISTRY.get_compatible_matchers(default_ext)
    default_mat = PRESETS["ORB + BF-Hamming (ORB-SLAM3)"][1]

    # Theme belongs to launch() in Gradio 6, Blocks() in 4/5.
    options = {} if _GRADIO_6 else {"theme": gr.themes.Soft()}
    with gr.Blocks(title="CV & SLAM Feature Extraction & Matching Arena", **options) as demo:
        gr.Markdown(
            f"""
            # 🧭 Open-Source CV & SLAM Feature Extraction & Matching Arena
            上传 **1 张图片** 即可在线提取图像特征；上传 **2 张图片** 即可完成特征提取与特征匹配。
            支持自由切换 **传统 CV/SLAM 算法**（ORB、SIFT、AKAZE、BRISK、GFTT/FAST + LK光流、LSD 线特征）与 **深度学习算法**（SuperPoint、ALIKED、DISK、XFeat、LightGlue、LoFTR）。
            主机可用设备（OpenCV 算法使用 CPU）：`{get_device_str()}`
            """
        )

        with gr.Row():
            preset_dd = gr.Dropdown(
                choices=list(PRESETS.keys()),
                value="ORB + BF-Hamming (ORB-SLAM3)",
                label="⚡ 经典 SLAM / CV 快捷组合预设",
            )
            extractor_dd = gr.Dropdown(
                choices=extractors,
                value=default_ext,
                label="🔍 特征提取算法 (Extractor)",
            )
            matcher_dd = gr.Dropdown(
                choices=default_matchers,
                value=default_mat,
                label="🔗 特征匹配算法 (Matcher)",
            )

        algo_info = gr.Markdown(f"**当前提取器 `{default_ext}`**：{REGISTRY.get_extractor_cls(default_ext).description}")

        with gr.Row():
            img1_in = gr.Image(type="numpy", label="图像 1 (单图提取 / 匹配左图)")
            img2_in = gr.Image(type="numpy", label="图像 2 (可选：上传后自动进入双图匹配)")

        with gr.Accordion("⚙️ 高级参数与可视化设置", open=False):
            with gr.Row():
                max_kpts_slider = gr.Slider(100, 4000, value=1000, step=100, label="最大特征点数 (Max Keypoints)")
                use_ransac_cb = gr.Checkbox(value=True, label="启用 RANSAC 几何验证 (剔除外点)")
                ransac_thresh_slider = gr.Slider(0.5, 10.0, value=3.0, step=0.5, label="RANSAC 阈值 (px)")
            with gr.Row():
                show_unmatched_cb = gr.Checkbox(value=True, label="显示未匹配特征 (红色)")
                show_lines_cb = gr.Checkbox(value=True, label="显示匹配连线 (绿色)")
                show_outliers_cb = gr.Checkbox(value=False, label="显示 RANSAC 剔除的外点 (橙色)")

            native_cb = gr.Checkbox(value=False, label="保持输入尺寸（含 SuperPoint 网格版 / ALIKED / DISK，复现实验时勾选）")

        run_btn = gr.Button("🚀 开始提取 / 匹配", variant="primary", size="lg")

        with gr.Row():
            out_img = gr.Image(type="numpy", label="可视化结果（绿色=匹配成功，红色=未匹配特征）")
        out_metrics = gr.Markdown(label="耗时与特征统计")

        extractor_dd.input(
            fn=_on_extractor_change,
            inputs=[extractor_dd],
            outputs=[matcher_dd, algo_info],
        )
        preset_dd.change(
            fn=_apply_preset,
            inputs=[preset_dd],
            outputs=[extractor_dd, matcher_dd, algo_info],
        )
        run_btn.click(
            fn=run_pipeline_ui,
            inputs=[
                img1_in,
                img2_in,
                extractor_dd,
                matcher_dd,
                max_kpts_slider,
                use_ransac_cb,
                ransac_thresh_slider,
                show_unmatched_cb,
                show_lines_cb,
                show_outliers_cb,
                native_cb,
            ],
            outputs=[out_img, out_metrics],
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(**({"theme": gr.themes.Soft()} if _GRADIO_6 else {}))
