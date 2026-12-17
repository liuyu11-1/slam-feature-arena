# Atlas 200I DK A2 上的 SuperPoint 与 XFeat

NPU 执行固定分辨率的卷积网络，CPU 负责灰度预处理、关键点筛选、描述子采样和匹配。默认输入为 512×512，每张最多 500 点。单次推理需要 `run_dense.py`、对应的 OM、图像、NumPy、OpenCV 和板载 MindX SDK。分区模式还需要 `src/grid_selection.py`，序列回放需要 `run_sequence.py`。单独部署时将三份 Python 文件放在同一目录。

已在主机验证 PyTorch 与 ONNX Runtime CPU 的一致性。九个 LuSNAR 序列各取第 120 帧的双目、相邻帧与跨三帧，共 27 对。仅检测版和完整版在这批图对上的源点及 LK 坐标逐项一致。ATC 编译、OM 精度和板端时延待实机验证。这里的 `matches` 是匹配器返回的点对数，尚未做几何验证。

## 1. 在开发机导出静态 ONNX

以下命令在脚本目录执行。仅导出一个模型时，下载对应的上游仓库即可。SuperPoint 首次运行会通过 Torch Hub 获取权重。如需离线运行，提前在 `$TORCH_HOME/hub/checkpoints/` 放入 `superpoint_v1.pth`。请遵守 [SuperPoint 权重与代码许可说明](https://github.com/cvg/LightGlue#license) 和 [XFeat 许可](https://github.com/verlab/accelerated_features/blob/main/LICENSE)，导出产物保留在本地。

```bash
python -m pip install torch torchvision kornia tqdm numpy opencv-python-headless onnx onnxruntime
git clone https://github.com/cvg/LightGlue.git local/LightGlue
git -C local/LightGlue checkout 5a650c444718caffc2669dc0094cde908f42dd73
git clone https://github.com/verlab/accelerated_features.git local/accelerated_features
git -C local/accelerated_features checkout e92685f57f8318b18725c5c8c0bd28c7fe188d9a
python export_dense.py --extractor superpoint --repo local/LightGlue --out local/superpoint.onnx --check left.png right.png
python export_dense.py --extractor superpoint --detector-only --repo local/LightGlue --out local/superpoint_detector.onnx --check left.png right.png
python export_dense.py --extractor xfeat --repo local/accelerated_features --out local/xfeat.onnx --check left.png right.png
python run_dense.py local/superpoint.onnx left.png right.png --extractor superpoint --save local/cpu.npz
```

`--check` 可接一张或多张图。省略时会使用固定随机输入。导出器使用 ONNX Checker 检查结构，再核对稠密输出的逐元素误差、相同像素位置上的关键点重合度和分数。含描述子时会再检查余弦相似度。若更改 `--size W H`，输入两边至少为 32 像素，SuperPoint 宽高都应是 8 的倍数，XFeat 宽高需为 32 的倍数，并在转换和推理时保持一致。

| 模型 | 静态输入 image | 输出通道数（空间大小为 H/8 × W/8） | ONNX 算子 |
| --- | --- | --- | --- |
| SuperPoint | NCHW FP32 灰度值除以 255 | 特征 256、检测 65 | Conv、MaxPool、Relu |
| SuperPoint 仅检测 | 同上 | 检测 65 | Conv、MaxPool、Relu |
| XFeat | 同上，另按图做 InstanceNorm | 特征 64、检测 65、可靠性 1 | Conv、AveragePool、Relu、Add、Resize、Sigmoid、Constant |

SuperPoint 沿用 [LightGlue 的采样约定](https://github.com/cvg/LightGlue/blob/main/lightglue/superpoint.py)，关闭默认长边 1024 的二次缩放。XFeat 将 [原模型](https://github.com/verlab/accelerated_features/blob/main/modules/model.py) 中互不重叠的 8×8 分块和紧随其后的 1×1 投影合并为步幅 8 的卷积。两者均将非极大值抑制、排序和变长输出放在 CPU。

如果仅使用 LK 跟踪，可选 `superpoint_detector`。它删去描述子分支，512×512 输入时，FP32 单帧输出从 5,259,264 字节降至 1,064,960 字节，减少 4 MiB（79.75%）。此数值为张量大小，板端实际传输量和耗时需单独测量。用 LuSNAR Moon_1 第 120 帧（从 0 计）的左右图对照两种 ONNX，CPU 推理得到的检测输出逐元素一致，两图各 500 个点及 392 对 LK 跟踪结果均相同。

## 2. 使用与板端匹配的 Linux CANN Toolkit 转换

先在开发板运行 `npu-smi info -t board -i 0 -c 0` 确认 Chip Name。[华为芯片查询说明](https://www.hiascend.com/doc_center/source/zh/Atlas%20200I%20A2/23.0.RC3/re/npu/npusmi_009.html) 将 310B4 对应到 8T，310B1 对应到 20T。以下按 310B4 举例。安装路径、芯片型号和输入尺寸按实际情况调整，参见 [CANN 模型构建](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/appdevg/acldevg/aclcppdevg_000027.html)。

```bash
. /usr/local/Ascend/ascend-toolkit/set_env.sh
NAME=superpoint
atc --framework=5 --model=local/${NAME}.onnx --output=local/${NAME} --input_format=NCHW --input_shape="image:1,1,512,512" --soc_version=Ascend310B4
```

转换仅检测模型或 XFeat 时将 `NAME` 改为 `superpoint_detector` 或 `xfeat`。保持 FP32 输入接口，按所用 CANN 版本核对算子支持。主机 ONNX 通过检查不能证明 OM 已经可用。

## 3. 板端运行

将所需文件放在板端同一目录。以下采用 [华为 Atlas 200I DK A2 的 MindX Python 示例](https://www.hiascend.com/document/detail/zh/Atlas200IDKA2DeveloperKit/23.0.RC2/Getting%20Started%20with%20Application%20Development/gswmsad/gswmsad_0003.html) 的 Ubuntu 环境。OM 通过 MindX 指定设备执行，缺少 SDK 会直接报错。

```bash
. /usr/local/Ascend/mxVision/set_env.sh
python3 run_dense.py superpoint.om left.png right.png --extractor superpoint --matcher mnn-ratio --repeat 30 --save board.npz
python3 run_dense.py superpoint_detector.om left.png right.png --extractor superpoint --repeat 30
python3 run_dense.py xfeat.om left.png right.png --extractor xfeat --matcher lk --repeat 30
```

- `mnn-ratio` 与仓库的 MNN + Ratio 一致，要求正向 L2 最近距离低于次近距离的 0.8 倍，且反向最近邻一致。`mnn` 仅检查互为最近邻。
- `lk` 仅对首图调用网络，跳过描述子采样。第二张图用双向金字塔 LK 跟踪，要求前后向误差小于 1.5 像素。脚本自动识别仅检测模型并选用 `lk`，显式选择需要描述子的匹配器会报错。完整模型默认选用 `mnn-ratio`。
- `--save` 保存匹配点 `matched0` 和 `matched1`、检测点 `xy0` 等。坐标按缩放后的图像计，顺序为 x、y。建议将板端与主机输出逐帧对照，用同一深度重投影评测统计正确点数。
- 首次输出检查和一次整对预热不计时。之后报告 P50 与 P95，单位为毫秒。`inference_io` 包含模型执行及输入输出转换，`pre_post` 包含归一化和解码，`matching` 对应匹配过程，`pair` 为上述各阶段的总时长。计时范围排除文件解码、初始缩放、模型初始化、保存结果和几何校验。

## 4. 640×360 灰度图与连续跟踪

以下示例使用 SuperPoint 仅检测模型，保留原始 640×360 分辨率。输入采用 NCHW。ATC 示例里的芯片版本按目标板查询结果调整。先在主机核对效果，再用同一组图在板上对照。

```bash
python export_dense.py --extractor superpoint --repo local/LightGlue --size 640 360 --detector-only --out local/sp_det.onnx --check left.png
python run_dense.py local/sp_det.onnx left.png next.png --extractor superpoint --size 640 360 --grid --matcher lk --repeat 30
atc --framework=5 --model=local/sp_det.onnx --output=local/sp_det --input_format=NCHW --input_shape="image:1,1,360,640" --soc_version=Ascend310B4
python3 run_sequence.py local/sp_det.om left_frames --size 640 360 --grid --rebalance --out stats.csv --tracks xy.csv
```

- `--grid` 只改变 CPU 选点规则。SuperPoint 的候选阈值从 0.0005 放宽到 0.00001，仍用半径 4 的非极大值抑制。500 点预算时最多保留 3,072 个候选，每格优先保留 7 个，余量按全图分数补齐。XFeat 使用与应用相同的逐轮分区选择。
- `left_frames` 只放同一相机按时间顺序连续采集的 PNG，按文件名排序，例如 `left_00001.png`。输入尺寸与模型不一致时会缩放，坐标按模型输入尺寸计。离散抽样图不能当连续视频使用。
- 默认最多 500 个活动点。双向 LK 保留通过检查的 ID。少于 250 个存活点、覆盖不足 24 格或距上次提取已有 15 帧时尝试补点。新点与已有点之间排除半径为 5 像素。可通过 `--min-points`、`--min-cells` 与 `--interval` 调整。
- `--rebalance` 在补点时为各小格预留名额，优先保留该格较早建立的轨迹，再按旧轨迹优先顺序分配剩余空间。可减少局部旧点占满预算的情况，也可能缩短部分轨迹的寿命。CSV 中 `survivors` 为补点前的双向跟踪数，`retired` 为主动让出名额的旧点，`points = survivors + added - retired`。`age45` 表示已跨过 45 次帧间更新的点数。
- 仅检测版每张 640×360 图像输出 936,000 字节，含描述子的完整版为 4,622,400 字节，按 FP32 计。主机 ONNX Runtime 已用静态输入验证。OM 精度、内存和板端时延需要在目标环境实测。跟踪存活并不能保证几何正确或完整里程计精度。

## 5. 自适应选点与曝光补救

```bash
python3 run_dense.py local/sp_det.om left.png next.png --extractor superpoint --size 640 360 --auto-grid --matcher lk --exposure
python3 run_sequence.py local/sp_det.om left_frames --size 640 360 --auto-grid --rebalance --exposure --out auto.csv --tracks auto_xy.csv
```

- `--auto-grid` 只用于 SuperPoint，与 `--grid` 互斥。CPU 在同一张网络输出上判断，始终只运行一次检测网络。以 500 点为例，默认结果不足 400 点、下半幅不足 125 点，或有至少 3 点的格子少于 32 个时，改用分区选点。此规则假设相机前视下倾，适用性应按安装角度复查。
- `--exposure` 用于 LK。两幅图缩到 160×90 后计算灰度直方图的 Wasserstein 距离。超过 12 灰度级才对丢失点尝试 31×31 局部对比度归一化。补救点须满足前后向误差小于 1 像素和原图 11×11 小块零均值归一化互相关至少 0.8。保留普通 LK 的成功点。曝光变化时 CPU 耗时会增加。
- 只复制脚本至开发板时，把 `src/grid_selection.py` 和 `src/exposure.py` 一起放在 `run_dense.py` 同目录。使用仓库原有目录结构时无需复制。
