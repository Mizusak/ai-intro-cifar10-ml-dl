# 《人工智能导论》课程大作业：CIFAR-10 机器学习与深度学习双路线对比实践

本项目为《人工智能导论》课程综合实践大作业，围绕公开彩色图像数据集 **CIFAR-10**（60,000 张 `32×32` RGB 图像，10 类均衡）完成了**路线 A（传统机器学习）**与**路线 B（深度学习 PyTorch CNN）**两套完整、可复现的建模、评估、可视化与报告生成流程。

## 核心实验结果一览

在严格统一的分层划分（训练集 **45,000** / 验证集 **5,000** / 冻结测试集 **10,000**，`seed=42`）下，两类范式的代表性结果如下：

| 排名 | 技术路线 | 模型名称 | 关键配置 | 验证集 Acc | 测试集 Acc | Macro-F1 | 训练耗时 |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | 深度学习 CNN | **MiniResNet** | 696,618 参数, 50 ep, 数据增强 | **92.62%** | **91.61%** | **91.60%** | 983.4s |
| 2 | 深度学习 CNN | **ImprovedCNN** | 1,148,874 参数, 40 ep, BN+Drop+增强 | 91.28% | 90.79% | 90.75% | 754.6s |
| 3 | 深度学习 CNN | **BaselineCNN** | 620,362 参数, 30 ep, 无增强/BN/Drop | 76.42% | 75.84% | 75.74% | 263.5s |
| 4 | 传统 ML | **RBF-SVC (10k)** | `HOG+Scale`, `C=3.0`, `gamma=scale` | 57.10% | 56.68% | 56.56% | 8.2s |
| 5 | 传统 ML | RBF-SVC (10k) | `HOG+PCA`, `C=3.0`, `gamma=scale` | 56.90% | 56.34% | 56.22% | 4.3s |
| 6 | 传统 ML | LinearSVC | `HOG+Scale`, `C=0.01` | 50.34% | 51.25% | 50.36% | 43.4s |
| 7 | 传统 ML | RandomForest | `HOG+PCA`, `n=200`, `depth=24` | 49.62% | 49.65% | 49.01% | 16.2s |
| 8 | 传统 ML | KNN | `HOG+PCA`, `k=11`, distance | 50.70% | 49.54% | 48.85% | <0.1s |
| 9 | 传统 ML | GaussianNB | `HOG+PCA`, 默认参数 | 49.18% | 49.08% | 48.98% | <0.1s |

> **关键发现**：
> - **范式差距**：最优 CNN（MiniResNet，**91.61%**）较最优传统机器学习模型（RBF-SVC，**56.68%**）实现 **+34.93 个百分点** 的绝对提升，且参数量较 ImprovedCNN 减少约 **39.4%**。
> - **特征工程价值**：在传统 ML 中引入 HOG 方向梯度直方图后，所有模型均显著跃升（如 `GaussianNB`：`32.39% → 49.08%`，`LinearSVC`：`39.72% → 51.25%`）。
> - **消融结论**（ImprovedCNN，25 epochs）：BatchNorm 是最关键稳定组件（去除后 `-3.88%`）；数据增强有效抑制过拟合（去除后 `-0.63%`）；在 25 轮预算下 SGD+Cosine 优于 Adam（`+0.84%`），而去除 Dropout 达 `90.29%`（表明 BN+增强+Weight Decay+GAP 已提供充足正则化）。
> - **误差洞察**：最高频混淆对为 `狗→猫`（79 例）与 `猫→狗`（74 例）；且高置信度误判首位样本经人工复核实为 CIFAR-10 官方测试集中的标注噪声（视觉为青蛙，标注为猫）。

![全模型综合性能对比](outputs/figures/fig08_all_models_comparison.png)

## 项目目录结构

```text
├── README.md                          # 项目说明与实验总览
├── requirements.txt                   # 锁定依赖版本清单
├── .gitignore                         # 忽略 .venv / data / checkpoints / zip
├── src/
│   ├── config.py                      # 全局路径、种子、类别与超参数
│   ├── utils.py                       # 种子固定、设备检测、计时与 IO 工具
│   ├── data.py                        # CIFAR-10 加载、分层划分、HOG 与 PCA
│   ├── models/
│   │   ├── traditional.py             # 路线 A：6 类经典传统机器学习模型
│   │   └── cnn.py                     # 路线 B：BaselineCNN / ImprovedCNN / MiniResNet
│   ├── train_ml.py                    # 路线 A 训练、特征与标准化对比、超参数扫描
│   ├── train_dl.py                    # 路线 B 训练、5 组消融实验与最佳权重保存
│   ├── evaluate.py                    # 跨路线汇总、混淆矩阵、逐类指标与误分类提取
│   ├── visualize.py                   # 生成 12 张 300 DPI 中文实验图表
│   └── generate_report.py             # 动态生成规范 Word 课程报告（.docx）
├── scripts/
│   ├── run_all.py                     # 一键复现完整实验与报告流水线
│   └── package_submission.py          # 打包本地提交用源代码压缩包（不入 Git）
├── outputs/
│   ├── metrics/                       # 实验指标 JSON / CSV 与预测结果（已入库）
│   └── figures/                       # 图 1 ~ 图 12 高分辨率 PNG 图表（已入库）
└── reports/
    ├── 人工智能导论课程大作业报告_CIFAR10分类实践.docx
    └── 人工智能导论课程大作业报告_CIFAR10分类实践.pdf
```

## 环境配置与一键复现

### 1. 安装依赖（Python 3.11+）

推荐使用 `uv` 创建虚拟环境并安装（GPU 环境安装 CUDA 12.8 版 PyTorch）：

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
```

### 2. 一键运行全部实验、绘图与报告生成

```powershell
.venv\Scripts\python.exe scripts/run_all.py
```

> 首次运行时，CIFAR-10 数据集（约 170 MB）将自动下载至 `data/` 目录（已在 `.gitignore` 中排除）。

### 3. 单独运行各模块

```powershell
.venv\Scripts\python.exe -m src.train_ml          # 仅运行传统机器学习实验
.venv\Scripts\python.exe -m src.train_dl          # 仅运行 PyTorch CNN 主实验与消融
.venv\Scripts\python.exe -m src.evaluate          # 汇总跨路线指标与误分类样本
.venv\Scripts\python.exe -m src.visualize         # 重新生成 12 张高清图表
.venv\Scripts\python.exe -m src.generate_report   # 重新生成 Word 课程报告
.venv\Scripts\python.exe scripts/package_submission.py  # 打包本地提交压缩包
```

## 实验可视化图例预览

| 混淆矩阵对比 | 典型误分类分析与标注噪声 |
| :---: | :---: |
| ![混淆矩阵](outputs/figures/fig09_confusion_matrices.png) | ![误差分析](outputs/figures/fig11_error_analysis.png) |

## 参考文献与数据来源

- Krizhevsky, A., & Hinton, G. (2009). *Learning multiple layers of features from tiny images*. University of Toronto.
- Dalal, N., & Triggs, B. (2005). *Histograms of oriented gradients for human detection*. IEEE CVPR.
- He, K., et al. (2016). *Deep residual learning for image recognition*. IEEE CVPR.
- Simonyan, K., & Zisserman, A. (2015). *Very deep convolutional networks for large-scale image recognition*. ICLR.
- Ioffe, S., & Szegedy, C. (2015). *Batch normalization*. ICML.
- Srivastava, N., et al. (2014). *Dropout: A simple way to prevent neural networks from overfitting*. JMLR.
