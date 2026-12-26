"""通用工具函数：随机种子固定、设备检测、JSON/CSV 保存与加载、计时。"""

import csv
import json
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """固定 Python、NumPy 与 PyTorch 随机种子以保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """自动选择最优计算设备（优先 CUDA GPU）。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_environment_info() -> Dict[str, Any]:
    """收集当前运行环境的软硬件信息，便于报告记录。"""
    import platform
    import sys

    info: Dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cpu_count": os.cpu_count(),
    }
    return info


def save_json(data: Any, path: Path) -> None:
    """以 UTF-8 编码保存格式化 JSON 文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    """读取 UTF-8 编码 JSON 文件。"""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    """将字典列表保存为 UTF-8-SIG 编码 CSV 文件（兼容 Excel 打开）。"""
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def timer():
    """简单上下文计时器，返回包含 elapsed 秒数的字典。"""
    state = {"elapsed": 0.0}
    start = time.perf_counter()
    try:
        yield state
    finally:
        state["elapsed"] = time.perf_counter() - start
