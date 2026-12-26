"""路线 B：基于 PyTorch 的卷积神经网络训练、验证、消融实验与评估脚本。"""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import CHECKPOINTS_DIR, DL_CONFIG, METRICS_DIR, SEED
from src.data import get_cifar10_dataloaders
from src.models.cnn import build_cnn_model, count_parameters
from src.utils import get_device, save_csv, save_json, set_seed, timer


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, criterion: nn.Module, device: torch.device) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """在验证集或测试集上评估模型，返回 loss、acc、真实标签、预测标签与预测概率。"""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, targets)

        bs = targets.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        probs = torch.softmax(outputs, dim=1)
        preds = outputs.argmax(dim=1)

        all_targets.append(targets.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_prob = np.concatenate(all_probs)
    avg_loss = total_loss / total_samples
    acc = float(accuracy_score(y_true, y_pred))
    return avg_loss, acc, y_true, y_pred, y_prob


def train_single_dl_experiment(
    exp_name: str,
    model_name: str,
    epochs: int,
    augment: bool = True,
    optimizer_name: str = "sgd",
    use_scheduler: bool = True,
    model_kwargs: Dict = None,
    save_checkpoint: bool = True,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray]:
    """执行单个 PyTorch 深度学习实验，返回结果字典与测试集预测详情。"""
    set_seed(SEED)
    device = get_device()
    model_kwargs = model_kwargs or {}

    train_loader, val_loader, test_loader, stats = get_cifar10_dataloaders(
        augment=augment,
        batch_size=DL_CONFIG["batch_size"],
        eval_batch_size=DL_CONFIG["eval_batch_size"],
        num_workers=0,
        seed=SEED,
    )

    model = build_cnn_model(model_name, **model_kwargs).to(device)
    num_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss()

    if optimizer_name.lower() == "sgd":
        optimizer = optim.SGD(
            model.parameters(),
            lr=DL_CONFIG["sgd_lr"],
            momentum=DL_CONFIG["sgd_momentum"],
            weight_decay=DL_CONFIG["sgd_weight_decay"],
        )
        opt_desc = f"SGD(lr={DL_CONFIG['sgd_lr']}, m={DL_CONFIG['sgd_momentum']}, wd={DL_CONFIG['sgd_weight_decay']})"
    elif optimizer_name.lower() == "adam":
        optimizer = optim.Adam(
            model.parameters(),
            lr=DL_CONFIG["adam_lr"],
            weight_decay=DL_CONFIG["adam_weight_decay"],
        )
        opt_desc = f"Adam(lr={DL_CONFIG['adam_lr']}, wd={DL_CONFIG['adam_weight_decay']})"
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if use_scheduler else None

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }
    best_val_acc = -1.0
    best_epoch = 0
    best_state = None

    print("-" * 72)
    print(f"[DL] 开始实验: {exp_name} | 架构: {model_name} | 参数量: {num_params:,} | 增强: {augment} | 优化器: {opt_desc} | 设备: {device}")

    with timer() as t_train:
        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for images, targets in train_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                bs = targets.size(0)
                running_loss += loss.item() * bs
                correct += (outputs.argmax(dim=1) == targets).sum().item()
                total += bs

            train_loss = running_loss / total
            train_acc = correct / total
            current_lr = optimizer.param_groups[0]["lr"]

            val_loss, val_acc, _, _, _ = evaluate_loader(model, val_loader, criterion, device)

            if scheduler is not None:
                scheduler.step()

            history["train_loss"].append(round(train_loss, 4))
            history["train_acc"].append(round(train_acc, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["val_acc"].append(round(val_acc, 4))
            history["lr"].append(round(float(current_lr), 6))

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                print(
                    f"  Epoch {epoch:02d}/{epochs:02d} | lr={current_lr:.5f} | "
                    f"Train Loss={train_loss:.4f} Acc={train_acc*100:5.2f}% | "
                    f"Val Loss={val_loss:.4f} Acc={val_acc*100:5.2f}%"
                )

    # 加载验证集最佳权重在测试集上评估一次
    model.load_state_dict(best_state)
    ckpt_path = CHECKPOINTS_DIR / f"{exp_name}.pt"
    if save_checkpoint:
        torch.save(best_state, ckpt_path)

    with timer() as t_pred:
        test_loss, test_acc, y_true, y_pred, y_prob = evaluate_loader(model, test_loader, criterion, device)

    macro_p = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    record = {
        "exp_name": exp_name,
        "route": "深度学习 (CNN)",
        "model": exp_name,
        "arch": model_name,
        "params_count": int(num_params),
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "augment": bool(augment),
        "optimizer": opt_desc,
        "scheduler": "CosineAnnealingLR" if use_scheduler else "None",
        "val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "train_time_s": round(t_train["elapsed"], 2),
        "infer_time_s": round(t_pred["elapsed"], 2),
        "norm_mean": [round(m, 4) for m in stats["mean"]],
        "norm_std": [round(s, 4) for s in stats["std"]],
        "history": history,
    }
    print(
        f"[DL] 完成 {exp_name} | 最佳轮次: {best_epoch} | Val: {best_val_acc*100:.2f}% | "
        f"Test: {test_acc*100:.2f}% | Macro-F1: {macro_f1*100:.2f}% | 耗时: {t_train['elapsed']:.1f}s"
    )
    return record, y_true, y_pred, y_prob


def run_dl_experiments() -> Dict:
    """运行路线 B 全部主实验与消融实验。"""
    print("=" * 72)
    print("开始执行路线 B：PyTorch 卷积神经网络训练与消融实验")
    print("=" * 72)

    main_specs = [
        dict(
            exp_name="BaselineCNN",
            model_name="baseline",
            epochs=DL_CONFIG["baseline_epochs"],
            augment=False,
            optimizer_name="adam",
            use_scheduler=False,
            model_kwargs={},
        ),
        dict(
            exp_name="ImprovedCNN",
            model_name="improved",
            epochs=DL_CONFIG["improved_epochs"],
            augment=True,
            optimizer_name="sgd",
            use_scheduler=True,
            model_kwargs={"use_bn": True, "use_dropout": True},
        ),
        dict(
            exp_name="MiniResNet",
            model_name="miniresnet",
            epochs=DL_CONFIG["resnet_epochs"],
            augment=True,
            optimizer_name="sgd",
            use_scheduler=True,
            model_kwargs={},
        ),
    ]

    ablation_specs = [
        dict(
            exp_name="Ablation_Full",
            model_name="improved",
            epochs=DL_CONFIG["ablation_epochs"],
            augment=True,
            optimizer_name="sgd",
            use_scheduler=True,
            model_kwargs={"use_bn": True, "use_dropout": True},
            save_checkpoint=False,
        ),
        dict(
            exp_name="Ablation_NoAug",
            model_name="improved",
            epochs=DL_CONFIG["ablation_epochs"],
            augment=False,
            optimizer_name="sgd",
            use_scheduler=True,
            model_kwargs={"use_bn": True, "use_dropout": True},
            save_checkpoint=False,
        ),
        dict(
            exp_name="Ablation_NoBN",
            model_name="improved",
            epochs=DL_CONFIG["ablation_epochs"],
            augment=True,
            optimizer_name="sgd",
            use_scheduler=True,
            model_kwargs={"use_bn": False, "use_dropout": True},
            save_checkpoint=False,
        ),
        dict(
            exp_name="Ablation_NoDropout",
            model_name="improved",
            epochs=DL_CONFIG["ablation_epochs"],
            augment=True,
            optimizer_name="sgd",
            use_scheduler=True,
            model_kwargs={"use_bn": True, "use_dropout": False},
            save_checkpoint=False,
        ),
        dict(
            exp_name="Ablation_Adam",
            model_name="improved",
            epochs=DL_CONFIG["ablation_epochs"],
            augment=True,
            optimizer_name="adam",
            use_scheduler=True,
            model_kwargs={"use_bn": True, "use_dropout": True},
            save_checkpoint=False,
        ),
    ]

    main_results = []
    best_record = None
    best_pack = None

    for spec in main_specs:
        rec, y_true, y_pred, y_prob = train_single_dl_experiment(**spec)
        main_results.append(rec)
        if best_record is None or rec["val_acc"] > best_record["val_acc"]:
            best_record = rec
            best_pack = (y_true, y_pred, y_prob)

    ablation_results = []
    for spec in ablation_specs:
        rec, _, _, _ = train_single_dl_experiment(**spec)
        ablation_results.append(rec)

    payload = {
        "main_results": main_results,
        "ablation_results": ablation_results,
        "best_model": {k: v for k, v in best_record.items() if k != "history"},
    }
    save_json(payload, METRICS_DIR / "dl_results.json")

    summary_rows = [
        {k: v for k, v in r.items() if k not in ("history", "norm_mean", "norm_std")}
        for r in main_results
    ]
    save_csv(summary_rows, METRICS_DIR / "dl_summary.csv")

    ablation_rows = [
        {k: v for k, v in r.items() if k not in ("history", "norm_mean", "norm_std")}
        for r in ablation_results
    ]
    save_csv(ablation_rows, METRICS_DIR / "dl_ablation.csv")

    np.savez_compressed(
        METRICS_DIR / "dl_best_preds.npz",
        y_true=best_pack[0],
        y_pred=best_pack[1],
        y_prob=best_pack[2],
    )

    print(
        f"\n>>> 路线 B 最优模型: {best_record['model']} | "
        f"验证集: {best_record['val_acc']*100:.2f}% | 测试集: {best_record['test_acc']*100:.2f}%"
    )
    return payload


if __name__ == "__main__":
    run_dl_experiments()
