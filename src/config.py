"""项目全局配置：路径、随机种子、类别标签与默认超参数。"""

from pathlib import Path

# 项目根目录与子目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUT_DIR / "metrics"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"

for _d in (DATA_DIR, METRICS_DIR, FIGURES_DIR, CHECKPOINTS_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# 固定随机种子，确保实验可复现
SEED = 42

# 数据集划分规模（官方训练集 50,000 分层划分为 45,000 训练 + 5,000 验证；官方测试集 10,000）
NUM_CLASSES = 10
TRAIN_VAL_RATIO = 0.1  # 验证集占官方训练集比例

# CIFAR-10 类别英文名与中文名
CLASS_NAMES_EN = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

CLASS_NAMES_ZH = [
    "飞机",
    "汽车",
    "鸟类",
    "猫",
    "鹿",
    "狗",
    "青蛙",
    "马",
    "轮船",
    "卡车",
]

CLASS_LABELS = [f"{zh} ({en})" for zh, en in zip(CLASS_NAMES_ZH, CLASS_NAMES_EN)]

# 传统机器学习配置
ML_CONFIG = {
    "pca_raw_components": 128,
    "pca_hog_components": 128,
    "svm_rbf_subset_size": 10000,  # RBF 核 SVM 分层子集规模，兼顾准确率与 O(n^2) 时间复杂度
    "knn_k_values": [1, 3, 5, 7, 11, 15],
    "dt_max_depths": [8, 12, 16, 20, None],
    "svm_c_values": [0.5, 1.0, 3.0, 10.0],
    "hog": {
        "orientations": 9,
        "pixels_per_cell": (8, 8),
        "cells_per_block": (2, 2),
        "block_norm": "L2-Hys",
    },
}

# 深度学习训练配置
DL_CONFIG = {
    "batch_size": 128,
    "eval_batch_size": 256,
    "num_workers": 2,
    "baseline_epochs": 30,
    "improved_epochs": 40,
    "resnet_epochs": 50,
    "ablation_epochs": 25,
    "sgd_lr": 0.05,
    "sgd_momentum": 0.9,
    "sgd_weight_decay": 5e-4,
    "adam_lr": 1e-3,
    "adam_weight_decay": 1e-4,
}
