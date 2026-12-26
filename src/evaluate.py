"""跨路线综合评估、混淆矩阵、逐类指标与典型误分类样本分析脚本。"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

from src.config import CLASS_NAMES_EN, CLASS_NAMES_ZH, METRICS_DIR
from src.utils import load_json, save_csv, save_json


def _per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> List[Dict]:
    """计算 10 个类别各自的 Precision、Recall、F1 与支持样本数。"""
    rep = classification_report(y_true, y_pred, target_names=CLASS_NAMES_EN, output_dict=True, zero_division=0)
    rows = []
    for idx, (en, zh) in enumerate(zip(CLASS_NAMES_EN, CLASS_NAMES_ZH)):
        m = rep[en]
        rows.append(
            {
                "class_id": idx,
                "class_en": en,
                "class_zh": zh,
                "precision": round(float(m["precision"]), 4),
                "recall": round(float(m["recall"]), 4),
                "f1": round(float(m["f1-score"]), 4),
                "support": int(m["support"]),
            }
        )
    return rows


def _top_confused_pairs(cm: np.ndarray, top_k: int = 8) -> List[Dict]:
    """统计混淆矩阵中错分样本最多的前 K 对 (真实类别 -> 预测类别)。"""
    pairs = []
    n = cm.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                pairs.append(
                    {
                        "true_id": i,
                        "true_zh": CLASS_NAMES_ZH[i],
                        "true_en": CLASS_NAMES_EN[i],
                        "pred_id": j,
                        "pred_zh": CLASS_NAMES_ZH[j],
                        "pred_en": CLASS_NAMES_EN[j],
                        "count": int(cm[i, j]),
                        "rate_pct": round(float(cm[i, j] / cm[i].sum() * 100), 2),
                    }
                )
    pairs.sort(key=lambda x: x["count"], reverse=True)
    return pairs[:top_k]


def run_evaluation() -> Dict:
    """读取 ML 与 DL 实验结果并生成统一汇总表、混淆矩阵和误差分析数据。"""
    ml_data = load_json(METRICS_DIR / "ml_results.json")
    dl_data = load_json(METRICS_DIR / "dl_results.json")

    ml_preds = np.load(METRICS_DIR / "ml_best_preds.npz")
    dl_preds = np.load(METRICS_DIR / "dl_best_preds.npz")

    ml_y_true, ml_y_pred = ml_preds["y_true"], ml_preds["y_pred"]
    dl_y_true, dl_y_pred, dl_y_prob = dl_preds["y_true"], dl_preds["y_pred"], dl_preds["y_prob"]

    # 统一模型对比表
    all_rows = []
    for r in ml_data["results"]:
        all_rows.append(
            {
                "route": "传统 ML",
                "model": f"{r['model']} ({r['feature']})",
                "config": r["params"],
                "val_acc": r["val_acc"],
                "test_acc": r["test_acc"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_f1": r["macro_f1"],
                "train_time_s": r["train_time_s"],
                "infer_time_s": r["infer_time_s"],
            }
        )
    for r in dl_data["main_results"]:
        all_rows.append(
            {
                "route": "深度学习 CNN",
                "model": r["model"],
                "config": f"params={r['params_count']:,}, ep={r['epochs']}, aug={r['augment']}",
                "val_acc": r["val_acc"],
                "test_acc": r["test_acc"],
                "macro_precision": r["macro_precision"],
                "macro_recall": r["macro_recall"],
                "macro_f1": r["macro_f1"],
                "train_time_s": r["train_time_s"],
                "infer_time_s": r["infer_time_s"],
            }
        )

    all_rows.sort(key=lambda x: x["test_acc"], reverse=True)
    save_csv(all_rows, METRICS_DIR / "all_models_summary.csv")

    # 混淆矩阵与逐类指标
    ml_cm = confusion_matrix(ml_y_true, ml_y_pred)
    dl_cm = confusion_matrix(dl_y_true, dl_y_pred)

    ml_per_class = _per_class_metrics(ml_y_true, ml_y_pred)
    dl_per_class = _per_class_metrics(dl_y_true, dl_y_pred)

    # 典型误分类样本统计
    wrong_mask = dl_y_true != dl_y_pred
    wrong_indices = np.where(wrong_mask)[0]
    wrong_conf = dl_y_prob[wrong_indices, dl_y_pred[wrong_indices]]
    top_high_conf_order = np.argsort(-wrong_conf)[:12]
    high_conf_errors = []
    for pos in top_high_conf_order:
        idx = int(wrong_indices[pos])
        high_conf_errors.append(
            {
                "test_index": idx,
                "true_label": CLASS_NAMES_ZH[int(dl_y_true[idx])],
                "pred_label": CLASS_NAMES_ZH[int(dl_y_pred[idx])],
                "pred_conf": round(float(dl_y_prob[idx, dl_y_pred[idx]]), 4),
                "true_conf": round(float(dl_y_prob[idx, dl_y_true[idx]]), 4),
            }
        )

    eval_payload = {
        "all_models_ranked": all_rows,
        "best_ml_model": ml_data["best_model"],
        "best_dl_model": dl_data["best_model"],
        "ml_vs_dl_gain_pct": round(
            (dl_data["best_model"]["test_acc"] - ml_data["best_model"]["test_acc"]) * 100, 2
        ),
        "ml_confusion_matrix": ml_cm.tolist(),
        "dl_confusion_matrix": dl_cm.tolist(),
        "ml_per_class": ml_per_class,
        "dl_per_class": dl_per_class,
        "ml_top_confused_pairs": _top_confused_pairs(ml_cm, top_k=8),
        "dl_top_confused_pairs": _top_confused_pairs(dl_cm, top_k=8),
        "dl_error_count": int(wrong_mask.sum()),
        "dl_total_test": int(len(dl_y_true)),
        "dl_high_conf_errors": high_conf_errors,
    }
    save_json(eval_payload, METRICS_DIR / "evaluation_summary.json")

    print("=" * 72)
    print(f"综合评估完成！最优传统 ML: {ml_data['best_model']['test_acc']*100:.2f}% | "
          f"最优 CNN: {dl_data['best_model']['test_acc']*100:.2f}% | "
          f"绝对提升: +{eval_payload['ml_vs_dl_gain_pct']:.2f}%")
    print(f"MiniResNet 误分类样本数: {eval_payload['dl_error_count']} / {eval_payload['dl_total_test']}")
    print("=" * 72)
    return eval_payload


if __name__ == "__main__":
    run_evaluation()
