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
| 深度学习 | **SuperPoint** | AirSLAM / LF²SLAM / LightGlue |
| 深度学习 | **ALIKED** | 高重复率轻量深度特征 + LightGlue |
| 深度学习 | **DISK** | 强化学习局部特征 + LightGlue |
| 深度学习 | **XFeat** | CVPR 2024 端侧极速深度特征 |

### 特征匹配器 (Matchers)
| 类别 | 算法 | 兼容特征 |
| :--- | :--- | :--- |
| 光流追踪 | **LK Optical Flow (KLT)** | 任意点特征（如 `GFTT+LK`, `FAST+LK`） |
| 传统匹配 | **BF-Hamming (Ratio Test)** | ORB / AKAZE / BRISK |
| 传统匹配 | **BF-L2 / MNN (Ratio Test)** | SIFT / SuperPoint / ALIKED / DISK / XFeat |
| 传统匹配 | **FLANN (KD-Tree / LSH)** | 二进制与浮点描述子自动适配 |
| 线特征匹配 | **Line-Band Matcher** | LSD 线特征 |
| 深度学习 | **LightGlue** | SuperPoint / ALIKED / DISK / SIFT |
| 端到端匹配 | **LoFTR (End-to-End)** | 无检测器 Transformer 半稠密匹配 |

---

## 🚀 本地一键运行

```bash
pip install -r requirements.txt
python app.py
```

启动后在浏览器打开终端显示的本地地址（如 `http://127.0.0.1:7860`）即可使用。

---

## 🌐 如何部署到 GitHub 并免费在线运行（Hugging Face Spaces）

1. **注册账号**：分别注册 [GitHub](https://github.com) 和 [Hugging Face](https://huggingface.co) 账号。
2. **推送代码到 GitHub**：在 GitHub 新建一个公开仓库，将本项目代码 `git push` 到 `main` 分支。
3. **创建 Hugging Face Space**：
   - 登录 Hugging Face → 点击右上角 `+ New Space`。
   - 选择 **SDK: Gradio**，硬件选免费的 **CPU basic**（或按需选配 GPU）。
4. **配置自动同步（一次配置，永久自动更新）**：
   - 在 Hugging Face `Settings -> Access Tokens` 创建一个有 **Write** 权限的 Token。
   - 在你的 GitHub 仓库 `Settings -> Secrets and variables -> Actions` 中新增 3 个 Repository Secrets：
     - `HF_TOKEN`：刚才创建的 Hugging Face Write Token
     - `HF_USERNAME`：你的 Hugging Face 用户名
     - `HF_SPACE_NAME`：你创建的 Space 名称
   - 以后每次 `git push` 到 GitHub `main` 分支，`.github/workflows/sync-hf-spaces.yml` 会自动把代码同步到 Hugging Face Spaces 并上线！
