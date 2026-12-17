# LuSNAR 月面视觉前端对比

**首次上板建议选 SuperPoint + 双向金字塔 LK。** 在需要新点时用 NPU 做 SuperPoint 检测，在连续帧上用 CPU 跟踪。双目初始化或关键帧重匹配单独评估完整 SuperPoint 描述子和 MNN + Ratio。实验分别测了各组合，尚未测带补点、切换逻辑的整套里程计。

如果先追求主机匹配质量，优先试 ALIKED。它在本次五步跟踪中保留的正确轨迹最多，跨三帧时配合 LightGlue 也得到最多正确匹配。[ALIKED 的实现](https://github.com/cvg/LightGlue/blob/5a650c444718caffc2669dc0094cde908f42dd73/lightglue/aliked.py) 含可变形卷积，需额外验证 ATC 算子和板端时延。已导出的 SuperPoint 静态图仅有 Conv、Relu、MaxPool。详见[部署说明](../deploy/atlas/README.md)。

[交互表格](https://liuyu11-1.github.io/slam-feature-arena/lusnar.html) · [提取统计](results/feature_summary.csv) · [匹配统计](results/match_summary.csv) · [短轨迹统计](results/tracks_summary.csv) · [运行配置](results/config.json)

## 提取质量

Moon_1 至 Moon_9 每个序列选择从 0 计数的 120、350、520、750、900、1020 帧，均取左图为起点。54 张起始图上所有提取器均达到 500 点。下表展示它们的分布和重复性。

| 提取器 | 占用格 / 64 | 至少 3 点的格 | 近处点 | 双目重复率 | 相邻重复率 | 跨三帧重复率 | 单图中位 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| SuperPoint | 52.3 | 48.1 | 394 | 79.3% | 77.8% | 73.1% | 6.46 |
| ALIKED | 48.7 | 43.0 | 443 | 80.2% | 79.5% | 74.3% | 8.01 |
| AKAZE | 46.6 | 39.0 | 410 | 84.9% | 80.2% | 71.7% | 22.52 |
| GFTT | 49.8 | 44.5 | 458 | 69.3% | 68.8% | 61.2% | 3.83 |
| ORB | 33.5 | 26.9 | 394 | 76.2% | 72.4% | 62.8% | 5.68 |
| XFeat | 46.2 | 39.7 | 434 | 44.3% | 36.1% | 34.2% | 6.45 |
| XFeat (Grid) | 51.4 | 50.5 | 427 | 39.7% | 31.3% | 29.9% | 6.71 |

全图含天空划分为 8×8 网格。近处点指左目光轴深度小于 20 m，只用于区分远近。源点经深度重投影后，与目标图中独立提取的点做 3 px 半径内的最大一对一配对。重复率等于配对数之和除以可投影源点数之和。它受点密度和可见性影响，独立于描述子和 LK。网格选点提高了 XFeat 覆盖，但重复率下降。

## 匹配质量

每列 54 对图，表格给出每对平均正确数和可评分匹配的合并精确率。仅用原始匹配结果和独立深度参考，未做 RANSAC 过滤。正确数阈值为 512×512 下欧氏误差 ≤3 px。另存 ≤1 px 结果、正确近处点和正确源点覆盖。所有算法使用同一组图片。LK 从第一张图上跟踪，描述子匹配分别提取两张图。

| 组合 | 双目 | 相邻帧 | 跨三帧 |
|---|---:|---:|---:|
| ORB + LK | 445.4 / 99.1% | 444.6 / 99.5% | 189.4 / 91.3% |
| ALIKED + LK | 433.9 / 99.0% | 416.3 / 99.3% | 199.8 / 92.0% |
| SuperPoint + LK | 394.1 / 98.3% | 365.3 / 98.9% | 182.8 / 93.2% |
| SuperPoint + MNN + Ratio | 357.6 / 96.7% | 308.0 / 96.0% | 189.5 / 92.9% |
| SuperPoint + LightGlue | 359.4 / 97.1% | 314.9 / 96.5% | 224.0 / 91.5% |
| ALIKED + MNN + Ratio | 384.3 / 98.9% | 357.5 / 98.5% | 254.1 / 97.2% |
| ALIKED + LightGlue | 384.6 / 99.0% | 358.5 / 98.7% | 268.2 / 96.6% |
| XFeat + MNN + Ratio | 201.6 / 83.1% | 134.7 / 75.9% | 74.5 / 71.2% |
| AKAZE + MNN + Ratio | 336.8 / 99.0% | 260.2 / 98.9% | 144.8 / 96.2% |
| SIFT + FLANN | 307.1 / 98.8% | 259.1 / 98.7% | 134.0 / 96.9% |
| ORB + BF-Hamming Ratio | 244.3 / 96.0% | 220.6 / 94.7% | 110.7 / 91.3% |

- MNN 表示正向距离比 <0.8 且反向最近邻一致。单向 BF 比率为二进制 0.75、浮点 0.80，FLANN 为 0.78。LK 要求前后向误差 <1.5 px。原始匹配精确率的分母只含可评匹配。描述子单向比率筛选可有多对一。
- ORB + LK 相邻帧正确点多，但仅占 29.4 格，SuperPoint + LK 占 43.7 格。ALIKED + MNN 在相邻帧有 342.8 对达到更严格的 1 px，SuperPoint + MNN 有 193.7 对。亚像素定位需求高时应单独考虑这一差别。
- 跨三帧压力测试中，ALIKED + LightGlue 比 ALIKED + MNN 多 14.0 对正确匹配，主机整对时间中位数从 19.37 ms 增至 26.52 ms。相邻帧和双目差距较小。

## 连续跟踪

同一批起点，各取连续 6 张左图，首帧提取一次，连续 5 步双向 LK，中间不补点。结束后逐步使用上一步跟踪位置做投影，评分不干预跟踪。每一步都能评分且误差 ≤3 px 才计为全程正确。这只测短时跟踪，无法衡量累计漂移或位姿误差。

| 提取器 | 最终幸存 | 全程正确 | 全程正确 / 500 | 正确轨迹末帧占用格 |
|---|---:|---:|---:|---:|
| ALIKED | 293.3 | 282.1 | 56.4% | 43.4 |
| ORB | 271.9 | 257.8 | 51.6% | 26.2 |
| XFeat | 248.1 | 236.3 | 47.3% | 38.3 |
| SuperPoint | 266.2 | 235.3 | 47.1% | 42.8 |
| XFeat (Grid) | 234.2 | 222.7 | 44.5% | 43.6 |
| GFTT | 192.5 | 183.6 | 36.7% | 43.6 |

## 复现

在项目根目录运行。保留原始 `Moon_1.zip` 到 `Moon_9.zip`，不需要整包解压。示例图片与逐点标记仅写入本地输出目录。下载模型需能访问上游仓库。

```bash
python -m pip install -r requirements.txt scipy pytest
python -m benchmarks.evaluate /data/LuSNAR run_local --examples
python -m benchmarks.evaluate_tracks /data/LuSNAR run_local
python -m benchmarks.report run_local
python benchmarks/check_lusnar_depth.py /data/LuSNAR
python -m pytest -q
```

打开 `run_local/LuSNAR.html`。九个序列各保留首个采样帧的双目、相邻帧与跨三帧示例，支持双栏选择算法，显示网格、全部端点和抽样连线。汇总表使用全部采样帧。CSV 时间戳单位为 ns，直接用文本或整数读取以免丢失精度。

## 几何参考和运行环境

- [LuSNAR 参数讨论](https://github.com/zqyu9/LuSNAR-dataset/issues/6) 给出焦距和主点。原图 1024×1024，焦距 610.17784 px，主点 (512,512)，基线 0.31 m。双目用左图深度水平投影，右目遮挡通过左目深度前投影近似估计。
- 依据[数据集讨论](https://github.com/zqyu9/LuSNAR-dataset/issues/1)与图像对齐检查，时序取车体到左相机的安装位置 (1, −0.155, −1.5) m，光轴下俯 20°，取 1 μs 内同步的 gt.txt 位姿。目标深度相差超过 5%、无效深度和越界点排除。时序分数受外参和同步误差影响，跨三帧的 1 px 结果尤其敏感。
- [27 对原图的光度检查](depth_check.csv) 支持 Moon_1–8 的 PFM 为光轴深度，Moon_9 需按沿光线的距离换算。这个约定来自当前压缩包的实测，换数据版本后请复查。按文件中原有行序读取，不做垂直翻转。
- OpenCV 4.13，四线程。PyTorch 2.11 CUDA 在 RTX 5070 Ti 上运行深度模型，OpenCV 在 CPU 上执行。输入使用灰度图，禁用 LightGlue 提取器的默认二次缩放。预热后计时，CUDA 同步，耗时统计取中位数，排除读图、几何评分和绘制。主机默认 CUDA 精度与 CPU FP32 可能有少数边界点差异。
- [XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a) 与 [LightGlue](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73) 使用公开预训练权重。没有在 LuSNAR 上训练。结果仅对应这批采样图，实际 NPU 时延、整机功耗和 SLAM 轨迹精度需另测。

## 可选的 SuperPoint 分区对照

保留默认检测器列表以复现上面的原始结果。需要比较分区策略时，从项目根目录执行以下命令。后端在这两种模式下都关闭自动长边缩放。结果写入新的本地目录。

```bash
python -m benchmarks.evaluate /data/LuSNAR run_local/pairs_grid --detectors SuperPoint "SuperPoint (Grid)" --examples
python -m benchmarks.evaluate_tracks /data/LuSNAR run_local/tracks_grid --detectors SuperPoint "SuperPoint (Grid)"
```

分区版同时降低候选阈值并修改保留顺序，建议同时查看网格覆盖、独立重检率和连续跟踪结果。该选项不改变上述发布表格。

如需评测自适应选点和曝光补救，从同一份压缩包运行下面两组。图对评测的 `--exposure` 保留普通 LK 对照，连续跟踪模式选用补救版 LK。配置写入输出目录。常规命令仍沿用原有的提取器与匹配器列表。

```bash
python -m benchmarks.evaluate /data/LuSNAR run_local/pairs_auto --detectors SuperPoint "SuperPoint (Grid)" "SuperPoint (Adaptive)" --exposure
python -m benchmarks.evaluate_tracks /data/LuSNAR run_local/tracks_auto --detectors "SuperPoint (Adaptive)" --exposure
```

下半幅优先的规则适合前视、下倾且地表在图像下方的相机。对其他安装方向，请以逐序列统计为准。
