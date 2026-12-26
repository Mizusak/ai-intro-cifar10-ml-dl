"""生成报告与 README 所需的 12 张高分辨率（300 DPI）中文实验图表。"""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".cache" / "matplotlib"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from skimage.feature import hog

from src.config import (
    CHECKPOINTS_DIR,
    CLASS_NAMES_EN,
    CLASS_NAMES_ZH,
    FIGURES_DIR,
    METRICS_DIR,
    ML_CONFIG,
    SEED,
)
from src.data import compute_channel_stats, get_raw_cifar10, get_stratified_split
from src.models.cnn import MiniResNet, build_cnn_model, count_parameters
from src.utils import get_device, load_json

# 全局美观中文与学术配色配置
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "#FAFAFC"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.9
plt.rcParams["grid.color"] = "#E2E8F0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.8

PALETTE = {
    "blue": "#2563EB",
    "indigo": "#4F46E5",
    "teal": "#0D9488",
    "amber": "#D97706",
    "rose": "#E11D48",
    "slate": "#475569",
    "green": "#16A34A",
    "purple": "#7C3AED",
    "sky": "#0284C7",
}


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [图表已生成] {path.name}")
    return path


def plot_fig01_dataset_samples() -> None:
    """图 1：CIFAR-10 各类别样本展示网格（每类 6 张）。"""
    train_full, _ = get_raw_cifar10(download=False)
    targets = np.array(train_full.targets)
    rng = np.random.default_rng(SEED)

    n_cols = 6
    fig, axes = plt.subplots(10, n_cols, figsize=(9.6, 12.2))
    fig.subplots_adjust(wspace=0.06, hspace=0.12, left=0.15, right=0.98, top=0.94, bottom=0.02)

    for c in range(10):
        idxs = np.where(targets == c)[0]
        chosen = rng.choice(idxs, size=n_cols, replace=False)
        for j, idx in enumerate(chosen):
            ax = axes[c, j]
            ax.imshow(train_full.data[idx], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(0.6)
            if j == 0:
                ax.set_ylabel(
                    f"{CLASS_NAMES_ZH[c]}\n({CLASS_NAMES_EN[c]})",
                    rotation=0,
                    labelpad=42,
                    va="center",
                    ha="center",
                    fontsize=9.5,
                    fontweight="bold",
                    color="#1E293B",
                )

    fig.suptitle("CIFAR-10 数据集 10 类随机样本展示（32×32 RGB 彩色图像）", fontsize=13.5, fontweight="bold", y=0.975, color="#0F172A")
    _save_fig(fig, "fig01_dataset_samples.png")


def plot_fig02_class_distribution_rgb() -> None:
    """图 2：数据集分层划分样本分布与训练集 RGB 像素分布。"""
    ds = load_json(METRICS_DIR / "dataset_summary.json")
    train_full, _ = get_raw_cifar10(download=False)
    split = get_stratified_split(np.array(train_full.targets))
    train_imgs = train_full.data[split.train_idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))

    x = np.arange(10)
    w = 0.27
    ax1.bar(x - w, ds["train_class_counts"], width=w, color=PALETTE["blue"], label="训练集 (45,000)")
    ax1.bar(x, ds["val_class_counts"], width=w, color=PALETTE["amber"], label="验证集 (5,000)")
    ax1.bar(x + w, ds["test_class_counts"], width=w, color=PALETTE["teal"], label="测试集 (10,000)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_NAMES_ZH, fontsize=9)
    ax1.set_ylabel("样本数量（张）", fontsize=10)
    ax1.set_title("（a）分层划分后各类别样本数量分布", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.3, loc="upper center", ncol=3)
    ax1.set_ylim(0, 5600)

    # 抽样计算 RGB 通道像素直方图加速渲染
    sample_imgs = train_imgs[:10000].astype(np.float32) / 255.0
    bins = np.linspace(0, 1, 51)
    colors = ["#EF4444", "#22C55E", "#3B82F6"]
    labels = ["R 通道", "G 通道", "B 通道"]
    means, stds = ds["train_channel_mean"], ds["train_channel_std"]
    for ch in range(3):
        vals = sample_imgs[:, :, :, ch].ravel()
        ax2.hist(
            vals,
            bins=bins,
            density=True,
            alpha=0.25,
            color=colors[ch],
            edgecolor="none",
        )
        hist, edges = np.histogram(vals, bins=bins, density=True)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax2.plot(
            centers,
            hist,
            color=colors[ch],
            linewidth=2.0,
            label=f"{labels[ch]} (μ={means[ch]:.3f}, σ={stds[ch]:.3f})",
        )
    ax2.set_xlabel("归一化像素强度 [0, 1]", fontsize=10)
    ax2.set_ylabel("概率密度", fontsize=10)
    ax2.set_title("（b）训练集 RGB 三通道像素分布直方图", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    fig.suptitle("CIFAR-10 数据分布与通道统计特征", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
    _save_fig(fig, "fig02_class_distribution_rgb.png")


def plot_fig03_hog_visualization() -> None:
    """图 3：原始彩色图像、灰度图与 HOG 方向梯度直方图可视化对比。"""
    train_full, _ = get_raw_cifar10(download=False)
    targets = np.array(train_full.targets)
    cfg = ML_CONFIG["hog"]

    chosen_classes = [0, 1, 3, 6, 7, 8]  # 飞机、汽车、猫、青蛙、马、轮船
    fig, axes = plt.subplots(3, len(chosen_classes), figsize=(11.6, 5.9))
    row_titles = ["原始 RGB 图像", "BT.601 灰度图", "HOG 梯度方向特征"]

    for col, cls_id in enumerate(chosen_classes):
        idx = int(np.where(targets == cls_id)[0][1])
        img = train_full.data[idx]
        gray = (0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]).astype(np.float32) / 255.0
        _, hog_img = hog(
            gray,
            orientations=cfg["orientations"],
            pixels_per_cell=cfg["pixels_per_cell"],
            cells_per_block=cfg["cells_per_block"],
            block_norm=cfg["block_norm"],
            visualize=True,
        )

        axes[0, col].imshow(img, interpolation="nearest")
        axes[0, col].set_title(f"{CLASS_NAMES_ZH[cls_id]} ({CLASS_NAMES_EN[cls_id]})", fontsize=10, fontweight="bold")
        axes[1, col].imshow(gray, cmap="gray", interpolation="nearest")
        axes[2, col].imshow(hog_img, cmap="inferno", interpolation="nearest")

        for row in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(row_titles[row], fontsize=10, fontweight="bold", color="#1E293B")

    fig.suptitle("传统机器学习特征工程：原始图像与 HOG 边缘方向梯度特征对比", fontsize=13, fontweight="bold", y=0.99, color="#0F172A")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, "fig03_hog_visualization.png")


def plot_fig04_ml_comparison() -> None:
    """图 4：路线 A 传统 ML 特征对比、KNN k 值曲线与 RBF-SVM C 扫描。"""
    ml = load_json(METRICS_DIR / "ml_results.json")
    results = ml["results"]
    sweeps = ml["sweeps"]

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9))

    # (a) 各模型 Raw+PCA vs HOG+PCA 测试准确率对比
    models = ["GaussianNB", "DecisionTree", "KNN", "RandomForest", "LinearSVC", "RBF-SVC (10k)"]
    short_names = ["朴素贝叶斯", "决策树", "K 近邻", "随机森林", "LinearSVC", "RBF-SVC\n(10k 子集)"]
    raw_scores, hog_scores = [], []
    for m in models:
        r_raw = [x["test_acc"] * 100 for x in results if x["model"] == m and x["feature"] == "Raw+PCA"]
        r_hog = [x["test_acc"] * 100 for x in results if x["model"] == m and x["feature"] in ("HOG+PCA", "HOG+Scale")]
        raw_scores.append(r_raw[0] if r_raw else 0.0)
        hog_scores.append(max(r_hog) if r_hog else 0.0)

    x = np.arange(len(models))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, raw_scores, width=w, color="#94A3B8", label="Raw+PCA 特征")
    b2 = axes[0].bar(x + w / 2, hog_scores, width=w, color=PALETTE["blue"], label="HOG 特征（最优）")
    for bar in b1:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, color="#475569")
    for bar in b2:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8, f"{bar.get_height():.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=PALETTE["blue"])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_names, fontsize=8.5)
    axes[0].set_ylabel("测试集准确率（%）", fontsize=10)
    axes[0].set_ylim(0, 65)
    axes[0].set_title("（a）传统 ML 模型特征工程对比", fontsize=11, fontweight="bold", pad=10)
    axes[0].grid(axis="y")
    axes[0].set_axisbelow(True)
    axes[0].legend(frameon=True, facecolor="white", fontsize=8.5)

    # (b) KNN k 值曲线
    ks = [d["k"] for d in sweeps["knn_hog_pca"]]
    acc_raw = [d["test_acc"] * 100 for d in sweeps["knn_raw_pca"]]
    acc_hog = [d["test_acc"] * 100 for d in sweeps["knn_hog_pca"]]
    axes[1].plot(ks, acc_hog, marker="o", linewidth=2.2, color=PALETTE["teal"], label="HOG+PCA (128维)")
    axes[1].plot(ks, acc_raw, marker="s", linewidth=2.2, color="#64748B", linestyle="--", label="Raw+PCA (128维)")
    axes[1].set_xticks(ks)
    axes[1].set_xlabel("近邻数量 k", fontsize=10)
    axes[1].set_ylabel("测试集准确率（%）", fontsize=10)
    axes[1].set_title("（b）KNN 超参数 k 敏感性分析", fontsize=11, fontweight="bold", pad=10)
    axes[1].grid(True)
    axes[1].legend(frameon=True, facecolor="white", fontsize=8.5)

    # (c) RBF-SVC 正则化参数 C 与决策树深度曲线
    c_vals = [str(d["C"]) for d in sweeps["svm_rbf_hog_pca_c"]]
    c_val_acc = [d["val_acc"] * 100 for d in sweeps["svm_rbf_hog_pca_c"]]
    c_test_acc = [d["test_acc"] * 100 for d in sweeps["svm_rbf_hog_pca_c"]]
    xc = np.arange(len(c_vals))
    axes[2].plot(xc, c_val_acc, marker="o", linewidth=2.2, color=PALETTE["amber"], label="验证集准确率")
    axes[2].plot(xc, c_test_acc, marker="^", linewidth=2.2, color=PALETTE["rose"], linestyle="--", label="测试集准确率")
    for xi, yi in zip(xc, c_test_acc):
        axes[2].text(xi, yi - 0.55, f"{yi:.1f}%", ha="center", va="top", fontsize=8.2, color=PALETTE["rose"], fontweight="bold")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([f"C={c}" for c in c_vals], fontsize=9)
    axes[2].set_xlabel("惩罚参数 C", fontsize=10)
    axes[2].set_ylabel("准确率（%）", fontsize=10)
    axes[2].set_ylim(min(c_val_acc + c_test_acc) - 2.5, max(c_val_acc + c_test_acc) + 2.5)
    axes[2].set_title("（c）RBF-SVC (HOG+PCA, 10k) 参数 C 扫描", fontsize=11, fontweight="bold", pad=10)
    axes[2].grid(True)
    axes[2].legend(frameon=True, facecolor="white", fontsize=8.5)

    fig.suptitle("路线 A（传统机器学习）：特征表示与关键超参数实验结果", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
    fig.tight_layout()
    _save_fig(fig, "fig04_ml_comparison.png")


def plot_fig05_cnn_architecture() -> None:
    """图 5：三种 PyTorch CNN 网络结构与参数量对比示意图。"""
    p_base = count_parameters(build_cnn_model("baseline"))
    p_imp = count_parameters(build_cnn_model("improved"))
    p_res = count_parameters(build_cnn_model("miniresnet"))

    fig, ax = plt.subplots(figsize=(13.6, 6.2))
    ax.set_xlim(0, 14.9)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    def draw_row(y_center, title, subtitle, blocks, color_hex):
        ax.text(0.25, y_center + 0.16, title, fontsize=11.5, fontweight="bold", color="#0F172A", va="center")
        ax.text(0.25, y_center - 0.24, subtitle, fontsize=8.6, color="#475569", va="center")

        x = 2.95
        for idx, (label, w_box, fill) in enumerate(blocks):
            rect = mpatches.FancyBboxPatch(
                (x, y_center - 0.58),
                w_box,
                1.16,
                boxstyle="round,pad=0.06,rounding_size=0.14",
                facecolor=fill,
                edgecolor=color_hex,
                linewidth=1.35,
            )
            ax.add_patch(rect)
            ax.text(x + w_box / 2, y_center, label, ha="center", va="center", fontsize=8.2, color="#0F172A", fontweight="normal")
            if idx < len(blocks) - 1:
                ax.annotate(
                    "",
                    xy=(x + w_box + 0.30, y_center),
                    xytext=(x + w_box + 0.05, y_center),
                    arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.3),
                )
            x += w_box + 0.35

    draw_row(
        5.55,
        "1. BaselineCNN",
        f"参数量: {p_base/1e3:.1f}K\n无 BN / 无 Dropout",
        [
            ("输入图像\n3×32×32", 1.25, "#F1F5F9"),
            ("Conv 32 + ReLU\nMaxPool → 16×16", 1.75, "#DBEAFE"),
            ("Conv 64 + ReLU\nMaxPool → 8×8", 1.75, "#BFDBFE"),
            ("Conv 128 + ReLU\nMaxPool → 4×4", 1.75, "#93C5FD"),
            ("FC(2048→256)\nReLU + FC(10)", 1.75, "#FEF3C7"),
            ("10 类输出", 1.05, "#E2E8F0"),
        ],
        PALETTE["blue"],
    )

    draw_row(
        3.45,
        "2. ImprovedCNN",
        f"参数量: {p_imp/1e6:.2f}M\nBN + Dropout2d + GAP",
        [
            ("输入图像\n3×32×32", 1.25, "#F1F5F9"),
            ("2×[Conv64+BN+ReLU]\nPool + Drop(0.1)", 1.9, "#CCFBF1"),
            ("2×[Conv128+BN+ReLU]\nPool + Drop(0.2)", 1.9, "#99F6E4"),
            ("2×[Conv256+BN+ReLU]\nPool + Drop(0.3)", 1.9, "#5EEAD4"),
            ("GAP + Drop(0.4)\nFC(256→10)", 1.45, "#FEF3C7"),
            ("10 类输出", 1.05, "#E2E8F0"),
        ],
        PALETTE["teal"],
    )

    draw_row(
        1.35,
        "3. MiniResNet",
        f"参数量: {p_res/1e3:.1f}K\n残差捷径 + GAP",
        [
            ("输入图像\n3×32×32", 1.25, "#F1F5F9"),
            ("Stem Conv3×3\n32×32×32 + BN", 1.55, "#EDE9FE"),
            ("Stage1: 2×ResBlock\n32ch, 32×32 (+skip)", 1.85, "#DDD6FE"),
            ("Stage2: 2×ResBlock\n64ch, 16×16 (+skip)", 1.85, "#C4B5FD"),
            ("Stage3: 2×ResBlock\n128ch, 8×8 (+skip)", 1.85, "#A78BFA"),
            ("GAP + FC(128→10)", 1.45, "#FEF3C7"),
        ],
        PALETTE["purple"],
    )

    # 顶部注记与分隔线
    for y_sep in (4.5, 2.4):
        ax.plot([0.25, 14.6], [y_sep, y_sep], color="#E2E8F0", linestyle="--", linewidth=1.0)

    ax.text(
        7.45,
        6.72,
        "路线 B：三种递进式卷积神经网络（CNN）架构对比示意图",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        7.45,
        0.35,
        "注：MiniResNet 通过残差跳跃连接 (F(x)+x) 与全局平均池化 (GAP) 将参数量控制在约 ImprovedCNN 的 60%，同时显著增强特征复用与梯度传导能力。",
        ha="center",
        va="center",
        fontsize=8.8,
        color="#475569",
    )
    _save_fig(fig, "fig05_cnn_architecture.png")


def plot_fig06_dl_training_curves() -> None:
    """图 6：三种 CNN 模型的训练/验证 Loss、Accuracy 曲线与学习率退火曲线。"""
    dl = load_json(METRICS_DIR / "dl_results.json")
    mains = dl["main_results"]
    color_map = {
        "BaselineCNN": PALETTE["amber"],
        "ImprovedCNN": PALETTE["teal"],
        "MiniResNet": PALETTE["blue"],
    }

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7))

    for r in mains:
        name = r["model"]
        c = color_map.get(name, PALETTE["slate"])
        ep = np.arange(1, len(r["history"]["train_loss"]) + 1)

        axes[0].plot(ep, r["history"]["train_loss"], color=c, linestyle="--", linewidth=1.5, alpha=0.75, label=f"{name} 训练")
        axes[0].plot(ep, r["history"]["val_loss"], color=c, linestyle="-", linewidth=2.1, label=f"{name} 验证")

        axes[1].plot(ep, np.array(r["history"]["train_acc"]) * 100, color=c, linestyle="--", linewidth=1.5, alpha=0.75)
        axes[1].plot(ep, np.array(r["history"]["val_acc"]) * 100, color=c, linestyle="-", linewidth=2.2, label=f"{name} (Best {r['val_acc']*100:.2f}%)")

        axes[2].plot(ep, r["history"]["lr"], color=c, linewidth=2.0, label=f"{name}")

    axes[0].set_title("（a）训练与验证损失曲线（Loss）", fontsize=11, fontweight="bold", pad=10)
    axes[0].set_xlabel("训练轮次（Epoch）", fontsize=10)
    axes[0].set_ylabel("交叉熵损失（Cross-Entropy）", fontsize=10)
    axes[0].grid(True)
    axes[0].legend(fontsize=7.6, frameon=True, facecolor="white", ncol=1)

    axes[1].set_title("（b）训练与验证准确率曲线（Accuracy）", fontsize=11, fontweight="bold", pad=10)
    axes[1].set_xlabel("训练轮次（Epoch）", fontsize=10)
    axes[1].set_ylabel("准确率（%）", fontsize=10)
    axes[1].set_ylim(30, 102)
    axes[1].grid(True)
    axes[1].legend(fontsize=8.2, frameon=True, facecolor="white", loc="lower right")
    axes[1].text(0.03, 0.94, "实线：验证集  虚线：训练集", transform=axes[1].transAxes, fontsize=8, color="#475569", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1"))

    axes[2].set_title("（c）学习率调度变化（LR Schedule）", fontsize=11, fontweight="bold", pad=10)
    axes[2].set_xlabel("训练轮次（Epoch）", fontsize=10)
    axes[2].set_ylabel("学习率（Learning Rate）", fontsize=10)
    axes[2].grid(True)
    axes[2].legend(fontsize=8.5, frameon=True, facecolor="white")

    fig.suptitle("路线 B（深度学习 CNN）：训练收敛过程与过拟合抑制效果", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
    fig.tight_layout()
    _save_fig(fig, "fig06_dl_training_curves.png")


def plot_fig07_ablation_study() -> None:
    """图 7：ImprovedCNN 关键组件消融实验对比（25 Epochs）。"""
    dl = load_json(METRICS_DIR / "dl_results.json")
    abl = dl["ablation_results"]

    label_map = {
        "Ablation_Full": "完整配置\n(Aug+BN+Drop)",
        "Ablation_NoAug": "去除数据增强\n(w/o Aug)",
        "Ablation_NoBN": "去除批归一化\n(w/o BN)",
        "Ablation_NoDropout": "去除随机失活\n(w/o Dropout)",
        "Ablation_Adam": "更换优化器\n(Adam)",
    }

    names = [label_map.get(r["exp_name"], r["exp_name"]) for r in abl]
    test_accs = [r["test_acc"] * 100 for r in abl]
    val_accs = [r["val_acc"] * 100 for r in abl]
    base_score = test_accs[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))

    x = np.arange(len(abl))
    colors = [PALETTE["teal"], PALETTE["rose"], PALETTE["amber"], PALETTE["sky"], PALETTE["purple"]]
    bars = ax1.bar(x, test_accs, width=0.56, color=colors, edgecolor="#334155", linewidth=0.6)
    ax1.axhline(base_score, color=PALETTE["slate"], linestyle="--", linewidth=1.1, alpha=0.75, zorder=1)

    for b, v in zip(bars, test_accs):
        delta = v - base_score
        delta_txt = "基准" if abs(delta) < 1e-6 else f"{delta:+.2f}%"
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 0.45,
            f"{v:.2f}%\n({delta_txt})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88),
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.4)
    ax1.set_ylabel("测试集准确率（%）", fontsize=10)
    ax1.set_ylim(min(test_accs) - 6, max(test_accs) + 6)
    ax1.set_title("（a）测试集准确率与相对基准变化", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)

    # (b) 验证集准确率收敛过程对比
    short_curve = {
        "Ablation_Full": "完整配置 (SGD)",
        "Ablation_NoAug": "去除数据增强",
        "Ablation_NoBN": "去除 BatchNorm",
        "Ablation_NoDropout": "去除 Dropout",
        "Ablation_Adam": "Adam 优化器",
    }
    for r, c in zip(abl, colors):
        ep = np.arange(1, len(r["history"]["val_acc"]) + 1)
        ax2.plot(ep, np.array(r["history"]["val_acc"]) * 100, color=c, linewidth=2.0, label=short_curve.get(r["exp_name"], r["exp_name"]))
    ax2.set_xlabel("训练轮次（Epoch）", fontsize=10)
    ax2.set_ylabel("验证集准确率（%）", fontsize=10)
    ax2.set_title("（b）各消融实验验证集收敛曲线对比", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True)
    ax2.legend(fontsize=8.5, frameon=True, facecolor="white", loc="lower right")

    fig.suptitle("ImprovedCNN 关键组件消融实验（统一训练 25 轮）", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
    fig.tight_layout()
    _save_fig(fig, "fig07_ablation_study.png")


def plot_fig08_all_models_comparison() -> None:
    """图 8：路线 A 与路线 B 全模型综合性能（准确率 + Macro-F1）与训练耗时对比。"""
    ev = load_json(METRICS_DIR / "evaluation_summary.json")
    rows = ev["all_models_ranked"]

    # 筛选更具代表性的主模型列表（避免同模型多重复变体拥挤）
    selected = []
    seen = set()
    for r in rows:
        key = r["model"]
        if key not in seen:
            seen.add(key)
            selected.append(r)
    selected = selected[:12]  # 前 12 名
    selected = list(reversed(selected))  # 柱状图从低到高排列

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]})

    y = np.arange(len(selected))
    names = [r["model"] for r in selected]
    accs = [r["test_acc"] * 100 for r in selected]
    f1s = [r["macro_f1"] * 100 for r in selected]
    bar_colors = [PALETTE["blue"] if "深度学习" in r["route"] else PALETTE["teal"] for r in selected]

    bars = ax1.barh(y, accs, height=0.62, color=bar_colors, edgecolor="#334155", linewidth=0.5)
    for b, a, f in zip(bars, accs, f1s):
        ax1.text(a + 0.8, b.get_y() + b.get_height() / 2, f"{a:.2f}% (F1: {f:.2f}%)", va="center", fontsize=8.3, color="#0F172A", fontweight="normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=8.8)
    ax1.set_xlabel("测试集准确率（%）", fontsize=10)
    ax1.set_xlim(0, 112)
    ax1.set_title("（a）全模型测试集准确率与 Macro-F1 排名", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    legend_handles = [
        mpatches.Patch(color=PALETTE["blue"], label="路线 B：深度学习 CNN"),
        mpatches.Patch(color=PALETTE["teal"], label="路线 A：传统机器学习"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white", fontsize=8.6)

    # (b) 准确率 vs 训练耗时散点图（对数横轴）
    for r in rows:
        is_dl = "深度学习" in r["route"]
        t = max(r["train_time_s"], 0.05)
        ax2.scatter(
            t,
            r["test_acc"] * 100,
            s=110 if is_dl else 68,
            color=PALETTE["blue"] if is_dl else PALETTE["teal"],
            marker="^" if is_dl else "o",
            edgecolors="white",
            linewidth=0.8,
            alpha=0.9,
        )
        if r["model"] == "MiniResNet":
            ax2.annotate("MiniResNet\n(91.61%)", (t, r["test_acc"] * 100), xytext=(-58, 8), textcoords="offset points", fontsize=7.6, color="#1E293B", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))
        elif r["model"] == "ImprovedCNN":
            ax2.annotate("ImprovedCNN\n(90.79%)", (t, r["test_acc"] * 100), xytext=(-68, -24), textcoords="offset points", fontsize=7.6, color="#1E293B", arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))
        elif r["model"] == "BaselineCNN":
            ax2.annotate("BaselineCNN", (t, r["test_acc"] * 100), xytext=(-56, -15), textcoords="offset points", fontsize=7.6, color="#1E293B")
        elif r["model"] in ("RBF-SVC (10k) (HOG+Scale)", "LinearSVC (HOG+Scale)", "GaussianNB (Raw+PCA)"):
            short = r["model"].replace(" (HOG+Scale)", "\n(HOG)").replace(" (Raw+PCA)", "\n(Raw)")
            ax2.annotate(short, (t, r["test_acc"] * 100), xytext=(6, -4), textcoords="offset points", fontsize=7.5, color="#1E293B")

    ax2.set_xscale("log")
    ax2.set_xlim(0.02, 2800)
    ax2.set_ylim(25, 102)
    ax2.set_xlabel("训练耗时（秒，对数坐标）", fontsize=10)
    ax2.set_ylabel("测试集准确率（%）", fontsize=10)
    ax2.set_title("（b）模型准确率与训练时间权衡", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(True, which="both", alpha=0.5)

    fig.suptitle("传统机器学习与深度学习全模型综合性能对比", fontsize=13, fontweight="bold", y=1.01, color="#0F172A")
    fig.tight_layout()
    _save_fig(fig, "fig08_all_models_comparison.png")


def plot_fig09_confusion_matrices() -> None:
    """图 9：最优传统 ML 与最优 CNN 的归一化混淆矩阵并排对比。"""
    ev = load_json(METRICS_DIR / "evaluation_summary.json")
    ml_cm = np.array(ev["ml_confusion_matrix"], dtype=np.float32)
    dl_cm = np.array(ev["dl_confusion_matrix"], dtype=np.float32)

    ml_norm = ml_cm / ml_cm.sum(axis=1, keepdims=True) * 100
    dl_norm = dl_cm / dl_cm.sum(axis=1, keepdims=True) * 100

    best_ml = ev["best_ml_model"]
    best_dl = ev["best_dl_model"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7))
    for ax, mat, title in [
        (ax1, ml_norm, f"（a）最优传统 ML：{best_ml['model']} ({best_ml['feature']})\n测试准确率 {best_ml['test_acc']*100:.2f}%"),
        (ax2, dl_norm, f"（b）最优深度学习：{best_dl['model']}\n测试准确率 {best_dl['test_acc']*100:.2f}%"),
    ]:
        sns.heatmap(
            mat,
            annot=True,
            fmt=".1f",
            cmap="Blues",
            vmin=0,
            vmax=100,
            xticklabels=CLASS_NAMES_ZH,
            yticklabels=CLASS_NAMES_ZH,
            cbar_kws={"label": "行归一化比例（%）", "shrink": 0.85},
            annot_kws={"size": 7.5},
            ax=ax,
        )
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.set_xlabel("预测类别", fontsize=10)
        ax.set_ylabel("真实类别", fontsize=10)
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)

    fig.suptitle("最优传统机器学习与最优卷积神经网络混淆矩阵对比（行归一化 %）", fontsize=13, fontweight="bold", y=1.01, color="#0F172A")
    fig.tight_layout()
    _save_fig(fig, "fig09_confusion_matrices.png")


def plot_fig10_per_class_f1() -> None:
    """图 10：逐类 F1 对比与 MiniResNet 精确率/召回率/F1 热力图。"""
    ev = load_json(METRICS_DIR / "evaluation_summary.json")
    ml_pc = ev["ml_per_class"]
    dl_pc = ev["dl_per_class"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    x = np.arange(10)
    w = 0.36
    ml_f1 = [r["f1"] * 100 for r in ml_pc]
    dl_f1 = [r["f1"] * 100 for r in dl_pc]

    b1 = ax1.bar(x - w / 2, ml_f1, width=w, color=PALETTE["teal"], label=f"最优传统 ML ({ev['best_ml_model']['model']})")
    b2 = ax1.bar(x + w / 2, dl_f1, width=w, color=PALETTE["blue"], label=f"最优 CNN ({ev['best_dl_model']['model']})")
    for b in b2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b.get_height():.1f}", ha="center", fontsize=7.5, color=PALETTE["blue"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(CLASS_NAMES_ZH, fontsize=9.2)
    ax1.set_ylabel("F1-Score（%）", fontsize=10)
    ax1.set_ylim(0, 108)
    ax1.set_title("（a）10 个类别的 F1-Score 逐类对比", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=True, facecolor="white", fontsize=8.6, loc="lower right")

    # (b) MiniResNet P/R/F1 热力图
    mat = np.array([[r["precision"] * 100, r["recall"] * 100, r["f1"] * 100] for r in dl_pc])
    sns.heatmap(
        mat,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=70,
        vmax=100,
        xticklabels=["精确率 P", "召回率 R", "F1-Score"],
        yticklabels=CLASS_NAMES_ZH,
        annot_kws={"size": 8.6},
        cbar_kws={"label": "指标值（%）"},
        ax=ax2,
    )
    ax2.set_title(f"（b）{ev['best_dl_model']['model']} 逐类评估指标矩阵", fontsize=11, fontweight="bold", pad=10)
    ax2.tick_params(axis="y", rotation=0, labelsize=9.2)

    fig.suptitle("测试集逐类分类性能深度对比分析", fontsize=13, fontweight="bold", y=1.02, color="#0F172A")
    fig.tight_layout()
    _save_fig(fig, "fig10_per_class_f1.png")


def plot_fig11_error_analysis() -> None:
    """图 11：MiniResNet 高混淆类别对统计与高置信度典型误分类样本展示。"""
    ev = load_json(METRICS_DIR / "evaluation_summary.json")
    _, test_set = get_raw_cifar10(download=False)
    errors = ev["dl_high_conf_errors"][:8]
    pairs = ev["dl_top_confused_pairs"][:8]

    fig = plt.figure(figsize=(13.6, 6.2))
    gs = fig.add_gridspec(2, 5, width_ratios=[1.55, 1, 1, 1, 1], wspace=0.18, hspace=0.45)

    # 左侧跨两行：Top 混淆类别对条形图
    ax_bar = fig.add_subplot(gs[:, 0])
    pair_labels = [f"{p['true_zh']} → {p['pred_zh']}" for p in reversed(pairs)]
    pair_counts = [p["count"] for p in reversed(pairs)]
    bars = ax_bar.barh(np.arange(len(pairs)), pair_counts, color=PALETTE["rose"], alpha=0.88, height=0.6)
    for b, cnt in zip(bars, pair_counts):
        ax_bar.text(cnt + 0.8, b.get_y() + b.get_height() / 2, f"{cnt} 例", va="center", fontsize=8.5, color="#0F172A")
    ax_bar.set_yticks(np.arange(len(pairs)))
    ax_bar.set_yticklabels(pair_labels, fontsize=9.2)
    ax_bar.set_xlabel("误分类样本数（总测试集 10,000 张）", fontsize=9.5)
    ax_bar.set_xlim(0, max(pair_counts) * 1.25)
    ax_bar.set_title("（a）最高频混淆类别对 Top-8", fontsize=11, fontweight="bold", pad=10)
    ax_bar.grid(axis="x")
    ax_bar.set_axisbelow(True)

    # 右侧 2x4 展示高置信度误分类样本
    for i, err in enumerate(errors):
        r, c = divmod(i, 4)
        ax = fig.add_subplot(gs[r, c + 1])
        img = test_set.data[err["test_index"]]
        ax.imshow(img, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(PALETTE["rose"])
            sp.set_linewidth(1.4)
        ax.set_title(
            f"真: {err['true_label']}  误: {err['pred_label']}\n误判置信度: {err['pred_conf']*100:.1f}%",
            fontsize=8.5,
            color="#9F1239",
            pad=5,
        )

    fig.suptitle(f"误差分析：{ev['best_dl_model']['model']} 高混淆类别与典型高置信度误分类样本", fontsize=13, fontweight="bold", y=0.99, color="#0F172A")
    _save_fig(fig, "fig11_error_analysis.png")


def plot_fig12_feature_maps() -> None:
    """图 12：MiniResNet 第一层 3×3 卷积核与典型样本浅层激活特征图可视化。"""
    ckpt_path = CHECKPOINTS_DIR / "MiniResNet.pt"
    if not ckpt_path.exists():
        print("  [跳过] 未找到 MiniResNet.pt 权重文件，跳过图 12")
        return

    device = get_device()
    model = MiniResNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 提取第一层卷积核 (32, 3, 3, 3)
    conv_w = model.stem[0].weight.detach().cpu().numpy()

    # 选取一张清晰测试样本（汽车）并标准化
    raw_train, test_set = get_raw_cifar10(download=False)
    split = get_stratified_split(np.array(raw_train.targets))
    mean, std = compute_channel_stats(raw_train.data[split.train_idx])
    targets = np.array(test_set.targets)
    sample_idx = int(np.where(targets == 1)[0][0])  # automobile
    img_np = test_set.data[sample_idx]
    x = (img_np.astype(np.float32) / 255.0 - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
    x_tensor = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(device)

    with torch.no_grad():
        fmap = model.stem(x_tensor).squeeze(0).cpu().numpy()  # (32, 32, 32)

    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.7, 1.15, 1.15], wspace=0.22)

    # 左：原图
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(img_np, interpolation="nearest")
    ax0.set_title("（a）输入样本：汽车\n(32×32 RGB)", fontsize=10.5, fontweight="bold", pad=10)
    ax0.set_xticks([])
    ax0.set_yticks([])

    # 中：32 个 3×3 卷积核拼接（4×8）
    gs_k = gs[1].subgridspec(4, 8, wspace=0.1, hspace=0.1)
    for k in range(32):
        ax = fig.add_subplot(gs_k[k // 8, k % 8])
        w_rgb = conv_w[k].transpose(1, 2, 0)
        w_norm = (w_rgb - w_rgb.min()) / (w_rgb.max() - w_rgb.min() + 1e-8)
        ax.imshow(w_norm, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    ax_k_title = fig.add_subplot(gs[1], frameon=False)
    ax_k_title.set_xticks([])
    ax_k_title.set_yticks([])
    ax_k_title.set_title("（b）第一层 32 个 3×3 卷积核（归一化）", fontsize=10.5, fontweight="bold", pad=10)

    # 右：16 个激活特征图（4×4）
    gs_f = gs[2].subgridspec(4, 4, wspace=0.08, hspace=0.08)
    for k in range(16):
        ax = fig.add_subplot(gs_f[k // 4, k % 4])
        fm = fmap[k]
        ax.imshow(fm, cmap="viridis", interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
    ax_f_title = fig.add_subplot(gs[2], frameon=False)
    ax_f_title.set_xticks([])
    ax_f_title.set_yticks([])
    ax_f_title.set_title("（c）浅层激活特征图（前 16 通道）", fontsize=10.5, fontweight="bold", pad=10)

    fig.suptitle("深度学习可解释性：MiniResNet 浅层卷积核与特征响应可视化", fontsize=13, fontweight="bold", y=1.01, color="#0F172A")
    _save_fig(fig, "fig12_feature_maps.png")


def generate_all_figures() -> None:
    """按顺序生成全部 12 张实验图表。"""
    print("=" * 72)
    print("开始生成 12 张高分辨率（300 DPI）中文实验图表")
    print("=" * 72)
    plot_fig01_dataset_samples()
    plot_fig02_class_distribution_rgb()
    plot_fig03_hog_visualization()
    plot_fig04_ml_comparison()
    plot_fig05_cnn_architecture()
    plot_fig06_dl_training_curves()
    plot_fig07_ablation_study()
    plot_fig08_all_models_comparison()
    plot_fig09_confusion_matrices()
    plot_fig10_per_class_f1()
    plot_fig11_error_analysis()
    plot_fig12_feature_maps()
    print(f">>> 图表生成完毕！输出目录: {FIGURES_DIR.name}")


if __name__ == "__main__":
    generate_all_figures()
