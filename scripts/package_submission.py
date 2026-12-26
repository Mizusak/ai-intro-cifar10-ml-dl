"""打包符合任务书提交材料清单的本地提交压缩包（不推送至 GitHub）。"""

import shutil
import zipfile
from pathlib import Path

from src.config import PROJECT_ROOT

PACKAGE_ROOT = PROJECT_ROOT / "submission_package"
STAGE_DIR = PACKAGE_ROOT / "源代码与实验结果"
ZIP_PATH = PACKAGE_ROOT / "人工智能导论课程大作业_源代码与实验结果.zip"


def build_submission_package() -> Path:
    """收集源代码、配置、指标、图表、文档及依赖说明并打包为干净的 zip。"""
    if PACKAGE_ROOT.exists():
        shutil.rmtree(PACKAGE_ROOT)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 复制核心文件与目录
    files_to_copy = ["README.md", "requirements.txt", ".gitignore"]
    for fname in files_to_copy:
        src = PROJECT_ROOT / fname
        if src.exists():
            shutil.copy2(src, STAGE_DIR / fname)

    dirs_to_copy = [
        ("src", {"__pycache__"}),
        ("scripts", {"__pycache__"}),
        ("outputs/metrics", set()),
        ("outputs/figures", set()),
    ]
    for rel_dir, ignore_names in dirs_to_copy:
        src_dir = PROJECT_ROOT / rel_dir
        dst_dir = STAGE_DIR / rel_dir
        if src_dir.exists():
            shutil.copytree(
                src_dir,
                dst_dir,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )

    # 创建 zip 压缩包（不含 data/、.venv/、checkpoints/）
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(STAGE_DIR.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(PACKAGE_ROOT)
                zf.write(file_path, arcname)

    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f">>> 提交压缩包已生成: {ZIP_PATH.name} ({size_mb:.2f} MB)")
    return ZIP_PATH


if __name__ == "__main__":
    build_submission_package()
