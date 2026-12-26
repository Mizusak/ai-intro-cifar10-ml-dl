"""CIFAR-10 数据加载、分层划分、无泄漏预处理与 HOG 特征提取模块。"""

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from src.config import DATA_DIR, DL_CONFIG, ML_CONFIG, SEED, TRAIN_VAL_RATIO


@dataclass
class SplitIndices:
    """数据集分层划分索引。"""

    train_idx: np.ndarray
    val_idx: np.ndarray


def get_raw_cifar10(download: bool = True) -> Tuple[datasets.CIFAR10, datasets.CIFAR10]:
    """加载原始 CIFAR-10 数据集（未做 Tensor 变换，便于统计与特征提取）。"""
    train_full = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=download)
    test_set = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=download)
    return train_full, test_set


def get_stratified_split(targets: np.ndarray, val_ratio: float = TRAIN_VAL_RATIO, seed: int = SEED) -> SplitIndices:
    """按类别分层将官方训练集划分为训练集与验证集（45,000 / 5,000）。"""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))
    return SplitIndices(train_idx=train_idx, val_idx=val_idx)


def compute_channel_stats(images: np.ndarray) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """仅基于训练集图像 (N, H, W, C) 计算各通道均值与标准差（归一化至 [0, 1]）。"""
    imgs = images.astype(np.float32) / 255.0
    mean = tuple(float(x) for x in imgs.mean(axis=(0, 1, 2)))
    std = tuple(float(x) for x in imgs.std(axis=(0, 1, 2)))
    return mean, std


def get_dataset_summary() -> Dict:
    """汇总 CIFAR-10 数据集规模、分层划分及通道统计信息。"""
    train_full, test_set = get_raw_cifar10(download=True)
    y_full = np.array(train_full.targets)
    y_test = np.array(test_set.targets)
    split = get_stratified_split(y_full)

    train_images = train_full.data[split.train_idx]
    mean, std = compute_channel_stats(train_images)

    return {
        "dataset_name": "CIFAR-10",
        "source": "Canadian Institute For Advanced Research (Krizhevsky, 2009)",
        "image_shape": [32, 32, 3],
        "num_classes": 10,
        "total_samples": int(len(train_full) + len(test_set)),
        "train_samples": int(len(split.train_idx)),
        "val_samples": int(len(split.val_idx)),
        "test_samples": int(len(test_set)),
        "split_ratio": "Train 45,000 / Val 5,000 / Test 10,000 (Stratified, seed=42)",
        "train_channel_mean": [round(m, 6) for m in mean],
        "train_channel_std": [round(s, 6) for s in std],
        "train_class_counts": [int(c) for c in np.bincount(y_full[split.train_idx], minlength=10)],
        "val_class_counts": [int(c) for c in np.bincount(y_full[split.val_idx], minlength=10)],
        "test_class_counts": [int(c) for c in np.bincount(y_test, minlength=10)],
    }


def extract_hog_features(images: np.ndarray) -> np.ndarray:
    """提取彩色图像的方向梯度直方图 (HOG) 特征（转灰度计算以兼顾维度与表征）。"""
    cfg = ML_CONFIG["hog"]
    # 使用 ITU-R BT.601 标准加权灰度转换，抑制色彩噪声、突出结构边缘
    gray_images = (
        0.299 * images[:, :, :, 0]
        + 0.587 * images[:, :, :, 1]
        + 0.114 * images[:, :, :, 2]
    ).astype(np.float32) / 255.0

    feats = [
        hog(
            img,
            orientations=cfg["orientations"],
            pixels_per_cell=cfg["pixels_per_cell"],
            cells_per_block=cfg["cells_per_block"],
            block_norm=cfg["block_norm"],
            feature_vector=True,
        )
        for img in gray_images
    ]
    return np.asarray(feats, dtype=np.float32)


def prepare_ml_features(
    pca_raw_dim: int = ML_CONFIG["pca_raw_components"],
    pca_hog_dim: int = ML_CONFIG["pca_hog_components"],
) -> Dict:
    """为传统机器学习准备严格无数据泄漏的多套特征（Raw / Scaled / PCA / HOG）。"""
    train_full, test_set = get_raw_cifar10(download=True)
    y_full = np.array(train_full.targets, dtype=np.int64)
    y_test = np.array(test_set.targets, dtype=np.int64)
    split = get_stratified_split(y_full)

    x_train_img = train_full.data[split.train_idx]
    x_val_img = train_full.data[split.val_idx]
    x_test_img = test_set.data

    y_train = y_full[split.train_idx]
    y_val = y_full[split.val_idx]

    # 1. 原始展平像素特征 (3072 维, 归一化至 [0, 1])
    x_train_raw = x_train_img.reshape(len(x_train_img), -1).astype(np.float32) / 255.0
    x_val_raw = x_val_img.reshape(len(x_val_img), -1).astype(np.float32) / 255.0
    x_test_raw = x_test_img.reshape(len(x_test_img), -1).astype(np.float32) / 255.0

    # 标准化仅在训练集拟合，避免数据泄漏
    raw_scaler = StandardScaler()
    x_train_raw_scaled = raw_scaler.fit_transform(x_train_raw)
    x_val_raw_scaled = raw_scaler.transform(x_val_raw)
    x_test_raw_scaled = raw_scaler.transform(x_test_raw)

    # PCA 降维（仅在训练集拟合）
    raw_pca = PCA(n_components=pca_raw_dim, random_state=SEED)
    x_train_raw_pca = raw_pca.fit_transform(x_train_raw_scaled)
    x_val_raw_pca = raw_pca.transform(x_val_raw_scaled)
    x_test_raw_pca = raw_pca.transform(x_test_raw_scaled)

    # 2. HOG 特征（提取局部边缘方向梯度信息）
    x_train_hog = extract_hog_features(x_train_img)
    x_val_hog = extract_hog_features(x_val_img)
    x_test_hog = extract_hog_features(x_test_img)

    hog_scaler = StandardScaler()
    x_train_hog_scaled = hog_scaler.fit_transform(x_train_hog)
    x_val_hog_scaled = hog_scaler.transform(x_val_hog)
    x_test_hog_scaled = hog_scaler.transform(x_test_hog)

    hog_pca = PCA(n_components=min(pca_hog_dim, x_train_hog.shape[1]), random_state=SEED)
    x_train_hog_pca = hog_pca.fit_transform(x_train_hog_scaled)
    x_val_hog_pca = hog_pca.transform(x_val_hog_scaled)
    x_test_hog_pca = hog_pca.transform(x_test_hog_scaled)

    # 3. 为 RBF-SVM 构建分层子集索引 (10,000 样本，兼顾核矩阵复杂度 O(n^2) 与代表性)
    subset_size = ML_CONFIG["svm_rbf_subset_size"]
    sub_splitter = StratifiedShuffleSplit(n_splits=1, train_size=subset_size, random_state=SEED)
    svm_sub_idx, _ = next(sub_splitter.split(np.zeros(len(y_train)), y_train))

    meta = {
        "raw_dim": int(x_train_raw.shape[1]),
        "raw_pca_dim": int(x_train_raw_pca.shape[1]),
        "raw_pca_explained_var": round(float(raw_pca.explained_variance_ratio_.sum()), 4),
        "hog_dim": int(x_train_hog.shape[1]),
        "hog_pca_dim": int(x_train_hog_pca.shape[1]),
        "hog_pca_explained_var": round(float(hog_pca.explained_variance_ratio_.sum()), 4),
        "svm_subset_size": int(subset_size),
    }

    return {
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "svm_sub_idx": svm_sub_idx,
        "raw": (x_train_raw, x_val_raw, x_test_raw),
        "raw_scaled": (x_train_raw_scaled, x_val_raw_scaled, x_test_raw_scaled),
        "raw_pca": (x_train_raw_pca, x_val_raw_pca, x_test_raw_pca),
        "hog": (x_train_hog, x_val_hog, x_test_hog),
        "hog_scaled": (x_train_hog_scaled, x_val_hog_scaled, x_test_hog_scaled),
        "hog_pca": (x_train_hog_pca, x_val_hog_pca, x_test_hog_pca),
        "meta": meta,
    }


def get_cifar10_dataloaders(
    augment: bool = True,
    batch_size: int = DL_CONFIG["batch_size"],
    eval_batch_size: int = DL_CONFIG["eval_batch_size"],
    num_workers: int = 0,
    seed: int = SEED,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict]:
    """构建 PyTorch DataLoader，严格使用训练集统计均值/标准差进行标准化。"""
    raw_train, _ = get_raw_cifar10(download=True)
    y_full = np.array(raw_train.targets)
    split = get_stratified_split(y_full, seed=seed)
    mean, std = compute_channel_stats(raw_train.data[split.train_idx])

    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    else:
        train_transform = eval_transform

    train_full_aug = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=train_transform)
    train_full_eval = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=eval_transform)
    test_dataset = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=eval_transform)

    train_subset = Subset(train_full_aug, split.train_idx.tolist())
    val_subset = Subset(train_full_eval, split.val_idx.tolist())

    generator = torch.Generator()
    generator.manual_seed(seed)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    stats = {"mean": list(mean), "std": list(std), "augment": augment}
    return train_loader, val_loader, test_loader, stats
