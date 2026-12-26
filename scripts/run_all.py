"""一键复现完整实验流水线：数据统计 -> 路线 A -> 路线 B -> 综合评估 -> 可视化 -> 课程报告。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 避免在受限环境下 Matplotlib 默认缓存目录写入失败
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

from src.config import METRICS_DIR
from src.data import get_dataset_summary
from src.evaluate import run_evaluation
from src.generate_report import generate_course_report
from src.train_dl import run_dl_experiments
from src.train_ml import run_ml_experiments
from src.utils import get_environment_info, save_json
from src.visualize import generate_all_figures


def main() -> None:
    print(">>> 收集运行环境与数据集统计信息...")
    env_info = get_environment_info()
    ds_summary = get_dataset_summary()
    save_json(env_info, METRICS_DIR / "environment_info.json")
    save_json(ds_summary, METRICS_DIR / "dataset_summary.json")
    print(f"环境: Python {env_info['python_version']} | PyTorch {env_info['torch_version']} | 设备: {env_info['device_name']}")
    print(f"数据: {ds_summary['split_ratio']} | 训练集均值={ds_summary['train_channel_mean']} | 标准差={ds_summary['train_channel_std']}")

    run_ml_experiments()
    run_dl_experiments()
    run_evaluation()
    generate_all_figures()
    generate_course_report()
    print("\n全部流程执行完毕！请查看 outputs/ 与 reports/ 目录。")


if __name__ == "__main__":
    main()
