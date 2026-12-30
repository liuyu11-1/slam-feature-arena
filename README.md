# 🧭 CV & SLAM Feature Extraction & Matching Arena

[![Online Demo (GitHub Pages)](https://img.shields.io/badge/🖥️_在线体验-GitHub_Pages_(本地浏览器跑)-0284c7?style=for-the-badge)](https://liuyu11-1.github.io/slam-feature-arena/)
[![Online Demo (ModelScope)](https://img.shields.io/badge/☁️_在线体验-魔搭创空间_(全量深度学习模型)-6366f1?style=for-the-badge)](https://modelscope.cn/studios/guokeliu/slam-feature-arena)

一个完全开源的**计算机视觉与 SLAM/VIO 图像特征提取与特征匹配在线对比平台**。
上传 **1 张图片** 即可在线提取特征并统计耗时；上传 **2 张图片** 即可自由组合任意兼容的特征提取与匹配算法（如 `GFTT + LK`、`ORB + BF-Hamming`、`SuperPoint + LightGlue`、`ALIKED + LightGlue`、`XFeat + BF-L2`、`LoFTR`、`LSD + Line-Band` 等），直观查看：

- ⏱️ **特征提取耗时**（图1 / 图2 / 总提取耗时）
- ⏱️ **特征匹配耗时** & **RANSAC 几何验证耗时**
- ⏱️ **总耗时**（提取 + 匹配）
- 🔢 **提取特征数** & **匹配成功特征数（内点/原始匹配/匹配率）**
- 🎨 **清晰的可视化区分**：**绿色** = 匹配成功特征，**红色** = 未匹配特征，**橙色（可选）** = RANSAC 剔除的外点

---

## 📦 已集成的开源算法

### 月面仿真与 Atlas 200I DK A2

[查看 LuSNAR 实测表](https://liuyu11-1.github.io/slam-feature-arena/lusnar.html) · [复现实验与生成逐点图](https://github.com/liuyu11-1/slam-feature-arena/tree/main/benchmarks) · [静态 ONNX 导出及 OM 推理](https://github.com/liuyu11-1/slam-feature-arena/tree/main/deploy/atlas)

对比 9 个序列的 162 对图像和 54 段短轨迹。建议先上板验证 **SuperPoint + 双向 LK**，关键帧单独测试 **SuperPoint + MNN + Ratio**。精度参照为 ALIKED。当前验证覆盖主机 PyTorch 与 ONNX Runtime，板端 ATC、MindX 与耗时待测。

- 单图和双图均显示 8×8 网格中至少有 1 点和至少有 3 点的格数。LK 的图 2 是跟踪结果，只有首帧为独立提取。
- Python / 魔搭新增 **SuperPoint (Grid)**，保留通过较低阈值的候选点，按 8×8 网格分配名额。可搭配双向 LK、MNN + Ratio 和 LightGlue。低分点可能更难重检，建议同时观察几何一致点和空间分布。
- **SuperPoint (Adaptive)** 按点数、下半幅点数和小格覆盖决定是否分区，适用于下倾的前视相机。新增的 **LK + Exposure** 保留已成功跟踪的点，仅在亮度变化较大时尝试找回丢失点。两项均可单独选择。
- Atlas 示例支持 640×360 的 SuperPoint。使用 `--grid` 固定分区或 `--auto-grid` 按点数和分布自动切换，`--exposure` 可在明显亮度变化时对丢失点重试双向 LK。
- Python / 魔搭新增 **XFeat (Grid)**，从最多 4 倍候选点中轮流选取各网格高分点。复现时输入 512×512 灰度图、500 点，并勾选「保持输入尺寸」。
- 新增 **MNN + Ratio**，先以 0.8 筛选正向最近邻与次近邻的距离比，再验证反向最近邻。网页本地版支持二进制描述子，Python 版还支持浮点描述子。旧版 BF-L2 仅做单向比率检验，原 Python 名称仍能使用。
- GitHub Pages 选择云端模式后会打开 Gradio 页面。请在新页面重新选图和算法。

### 特征提取器 (Extractors)
| 类别 | 算法 | 典型应用场景 |
| :--- | :--- | :--- |
| 传统点特征 | **ORB** | ORB-SLAM / ORB-SLAM3 |
| 传统点特征 | **SIFT** | 通用 CV / SfM / LightGlue |
| 传统点特征 | **AKAZE** | 通用 CV（非线性尺度空间） |
| 传统点特征 | **BRISK** | OKVIS / OKVIS2 |
| 传统角点 | **GFTT (Shi-Tomasi)** | VINS-Mono / OpenVINS / Kimera-VIO |
| 传统角点 | **FAST** | Basalt / OpenVINS |
| 传统线特征 | **LSD (Line)** | PL-SLAM / 室内弱纹理结构 |
| 深度学习 | **SuperPoint / SuperPoint (Grid) / SuperPoint (Adaptive)** | 常规、分区和自适应选点，可保留 LightGlue 张量 |
| 深度学习 | **ALIKED** | 高重复率轻量深度特征 + LightGlue |
| 深度学习 | **DISK** | 强化学习局部特征 + LightGlue |
| 深度学习 | **XFeat** | CVPR 2024 端侧极速深度特征 |
| 深度学习 | **RaCo** | ETH CVG 轻量级可排序关键点 + ALIKED 描述子（支持 LightGlue / LK） |

### 特征匹配器 (Matchers)
| 类别 | 算法 | 兼容特征 |
| :--- | :--- | :--- |
| 光流追踪 | **LK Optical Flow (KLT) / LK + Exposure** | 任意点特征（如 `GFTT+LK`, `FAST+LK`） |
| 传统匹配 | **BF-Hamming (Ratio Test)** | ORB / AKAZE / BRISK |
| 传统匹配 | **BF-L2 (Ratio Test)** | SIFT / SuperPoint / ALIKED / DISK / XFeat |
| 传统匹配 | **MNN + Ratio** | ORB / AKAZE / BRISK / SIFT / SuperPoint / ALIKED / DISK / XFeat / XFeat (Grid) |
| 传统匹配 | **FLANN (KD-Tree / LSH)** | 二进制与浮点描述子自动适配 |
| 线特征匹配 | **Line-Band Matcher** | LSD 线特征 |
| 深度学习 | **LightGlue** | SuperPoint / ALIKED / DISK / SIFT |
| 深度学习 | **LighterGlue (XFeat)** | XFeat（官方轻量级上下文匹配器） |
| 端到端匹配 | **LoFTR (End-to-End)** | 无检测器 Transformer 半稠密匹配 |

### 🔗 常见特征提取 × 特征匹配经典搭配对照表

| 特征提取算法 | 推荐搭配的特征匹配算法 | 支持运行环境 | 典型系统 / 适用场景 |
| :--- | :--- | :--- | :--- |
| **ORB** | `BF-Hamming (Ratio Test / CrossCheck)`、`FLANN (LSH)`、`LK 光流` | 🖥️ 网页本地 & ☁️ 魔搭云端 *(FLANN 需云端)* | ORB-SLAM3 / 实时 V-SLAM |
| **AKAZE** | `BF-Hamming (CrossCheck / Ratio Test)`、`FLANN (LSH)` | 🖥️ 网页本地 & ☁️ 魔搭云端 *(FLANN 需云端)* | 边缘保持较好的传统图像匹配 |
| **BRISK** | `BF-Hamming (Ratio Test / CrossCheck)`、`FLANN (LSH)` | 🖥️ 网页本地 & ☁️ 魔搭云端 *(FLANN 需云端)* | OKVIS / OKVIS2 视觉惯性 SLAM |
| **GFTT (Shi-Tomasi)** | `LK Optical Flow (KLT)` | 🖥️ 网页本地 & ☁️ 魔搭云端 | VINS-Mono / OpenVINS / Kimera-VIO |
| **FAST** | `LK Optical Flow (KLT)` | 🖥️ 网页本地 & ☁️ 魔搭云端 | Basalt / OpenVINS 高帧率光流追踪 |
| **SIFT** | `FLANN (KD-Tree)`、`BF-L2 (Ratio Test)`、`LightGlue` | ☁️ 魔搭云端 / 本地 Python | 通用 CV / SfM 三维重建 |
| **LSD (Line)** | `Line-Band Matcher` | ☁️ 魔搭云端 / 本地 Python | PL-SLAM / 室内走廊等弱纹理结构 |
| **SuperPoint / SuperPoint (Grid) / SuperPoint (Adaptive)** | `LightGlue`、`双向 LK / LK + Exposure`、`BF-L2 / MNN + Ratio`、`FLANN (KD-Tree)` | ☁️ 魔搭云端 / 本地 Python | AirSLAM / LF²SLAM / 剧烈光照与弱纹理 |
| **ALIKED / DISK** | `LightGlue`、`BF-L2 / MNN + Ratio`、`FLANN (KD-Tree)` | ☁️ 魔搭云端 / 本地 Python | 大视角变化 / 高精度深度学习匹配 |
| **XFeat / XFeat (Grid)** | `BF-L2 / MNN + Ratio`、`LK 光流`、`FLANN (KD-Tree)` | ☁️ 魔搭云端 / 本地 Python | CVPR 2024 端侧极速轻量级深度特征 |
| **无检测器（端到端）** | `LoFTR (End-to-End)` | ☁️ 魔搭云端 / 本地 Python | 极弱纹理 / 重复纹理 / 大基线 |

---

## 🚀 本地一键运行

```bash
pip install -r requirements.txt
python app.py
```

启动后在浏览器打开终端显示的本地地址（如 `http://127.0.0.1:7860`）即可使用。

---

## 🌐 在线体验方式（无需安装环境）

1. **🖥️ GitHub Pages 双模式在线版（推荐，零算力限制）**：
   - 直接打开：**https://liuyu11-1.github.io/slam-feature-arena/**
   - 默认在**本地浏览器（OpenCV.js / WASM）**运行，支持 ORB、AKAZE、BRISK、GFTT+LK、FAST+LK 等传统 CV/SLAM 算法，零延迟、不休眠。
   - 页面顶部可一键切换为 **☁️ 云端后端模式**，直达全量 PyTorch 深度学习版。
2. **☁️ 魔搭创空间云端版（全量深度学习模型）**：
   - 直接打开：**https://modelscope.cn/studios/guokeliu/slam-feature-arena**
   - 运行完整 Python + PyTorch 后端，支持 **SuperPoint、ALIKED、DISK、XFeat、LightGlue、LoFTR、SIFT、LSD** 等全部算法。

---

## 💡 使用说明与注意事项

- **单图 / 双图自动识别**：仅上传「图像 1」自动执行单图特征提取；同时上传「图像 1 + 图像 2」自动执行双图特征提取与匹配。
- **可视化颜色图例**：
  - 🟢 **绿色**：匹配成功 / 通过 RANSAC 几何验证的内点（Inliers）
  - 🔴 **红色**：未匹配上的特征点
  - 🟠 **橙色（可选开关）**：被 RANSAC 剔除的误匹配外点（Outliers）
- **关于 RANSAC 几何验证**：
  - **前后两帧（单目运动）**与**左右两帧（双目立体）**均适用，且**无需相机内参或 IMU 等先验信息**。
  - 内点表示和拟合模型一致，只有带深度与标定的独立评测才能按这里的重投影口径统计正确数。
  - **☁️ 魔搭云端版**采用严格的对极几何 **基础矩阵 $F$ RANSAC（`USAC_MAGSAC`）**，适用于任意三维起伏场景与大视角变化。
  - **🖥️ 本地浏览器版（OpenCV.js）**受 WASM 导出接口限制，回退采用 **单应性矩阵 $H$ RANSAC**，在前后两帧视差较小或地面/墙面占主导的场景下表现优秀；若两帧存在大视角变化且前景/背景深度差极大，建议切换至云端版以获得更精准的几何验证。

---

## 🛠️ 如何 Fork 本项目并部署你自己的在线版

1. **开启 GitHub Pages（免费本地浏览器版）**：
   - Fork 本仓库 → 进入 `Settings -> Pages` → Branch 选择 `main`，文件夹选择 `/docs` → 点击 `Save` 即可上线。
2. **部署到魔搭创空间（免费云端全量深度版）**：
   - 在 [魔搭社区](https://modelscope.cn/) 创建 Gradio 类型的 Studio，将本仓库代码推送到魔搭 `master` 分支并选择 `app.py` 启动即可。
   - 使用平台预装的 Gradio 主版本，避免在构建时降级导致界面一直停在加载页。项目兼容 Gradio 5 和 6，主题参数随主版本切换。部署后用浏览器确认预设列表并实际运行一组上传图片。
