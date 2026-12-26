"""路线 A：传统机器学习完整训练、特征对比与超参数扫描脚本。"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.config import METRICS_DIR, ML_CONFIG, SEED
from src.data import prepare_ml_features
from src.models.traditional import (
    build_decision_tree,
    build_gaussian_nb,
    build_knn,
    build_linear_svm,
    build_random_forest,
    build_rbf_svm,
)
from src.utils import save_csv, save_json, set_seed, timer


def _eval_classifier(model, x_train, y_train, x_val, y_val, x_test, y_test, label: str, feature_set: str, params: str):
    """统一训练并评估分类器，返回指标字典与测试集预测结果。"""
    with timer() as t_train:
        model.fit(x_train, y_train)

    with timer() as t_pred:
        y_val_pred = model.predict(x_val)
        y_test_pred = model.predict(x_test)

    val_acc = float(accuracy_score(y_val, y_val_pred))
    test_acc = float(accuracy_score(y_test, y_test_pred))
    macro_p = float(precision_score(y_test, y_test_pred, average="macro", zero_division=0))
    macro_r = float(recall_score(y_test, y_test_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))

    record = {
        "route": "传统机器学习",
        "model": label,
        "feature": feature_set,
        "params": params,
        "train_samples": int(len(y_train)),
        "val_acc": round(val_acc, 4),
        "test_acc": round(test_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "train_time_s": round(t_train["elapsed"], 2),
        "infer_time_s": round(t_pred["elapsed"], 2),
    }
    print(
        f"[ML] {label:<22} | 特征: {feature_set:<10} | Val: {val_acc*100:5.2f}% | "
        f"Test: {test_acc*100:5.2f}% | F1: {macro_f1*100:5.2f}% | 训练: {t_train['elapsed']:.2f}s"
    )
    return record, y_test_pred


def run_ml_experiments() -> Dict:
    """运行路线 A 全套传统机器学习实验并保存指标与最佳预测结果。"""
    set_seed(SEED)
    print("=" * 72)
    print("开始执行路线 A：传统机器学习特征工程与模型对比实验")
    print("=" * 72)

    data = prepare_ml_features()
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]
    sub_idx = data["svm_sub_idx"]

    x_tr_raw, x_va_raw, x_te_raw = data["raw"]
    x_tr_raw_sc, x_va_raw_sc, x_te_raw_sc = data["raw_scaled"]
    x_tr_raw_pca, x_va_raw_pca, x_te_raw_pca = data["raw_pca"]
    x_tr_hog, x_va_hog, x_te_hog = data["hog"]
    x_tr_hog_sc, x_va_hog_sc, x_te_hog_sc = data["hog_scaled"]
    x_tr_hog_pca, x_va_hog_pca, x_te_hog_pca = data["hog_pca"]

    print(f"特征维度信息: {data['meta']}")

    results: List[Dict] = []
    sweeps: Dict[str, List[Dict]] = {
        "knn_raw_pca": [],
        "knn_hog_pca": [],
        "dt_hog_pca": [],
        "svm_rbf_hog_pca_c": [],
        "scaler_ablation": [],
    }
    best_record = None
    best_preds = None

    def _track(rec, preds):
        nonlocal best_record, best_preds
        results.append(rec)
        if best_record is None or rec["val_acc"] > best_record["val_acc"]:
            best_record = rec
            best_preds = preds

    # 1. 高斯朴素贝叶斯 (Raw+PCA vs HOG+PCA)
    rec, preds = _eval_classifier(
        build_gaussian_nb(),
        x_tr_raw_pca, y_train, x_va_raw_pca, y_val, x_te_raw_pca, y_test,
        label="GaussianNB", feature_set="Raw+PCA", params="默认参数",
    )
    _track(rec, preds)

    rec, preds = _eval_classifier(
        build_gaussian_nb(),
        x_tr_hog_pca, y_train, x_va_hog_pca, y_val, x_te_hog_pca, y_test,
        label="GaussianNB", feature_set="HOG+PCA", params="默认参数",
    )
    _track(rec, preds)

    # 2. 决策树超参数扫描 (max_depth)
    best_dt = None
    best_dt_preds = None
    for depth in ML_CONFIG["dt_max_depths"]:
        depth_label = "None" if depth is None else str(depth)
        rec, preds = _eval_classifier(
            build_decision_tree(max_depth=depth),
            x_tr_hog_pca, y_train, x_va_hog_pca, y_val, x_te_hog_pca, y_test,
            label="DecisionTree", feature_set="HOG+PCA", params=f"max_depth={depth_label}",
        )
        sweeps["dt_hog_pca"].append({"max_depth": depth_label, "val_acc": rec["val_acc"], "test_acc": rec["test_acc"]})
        if best_dt is None or rec["val_acc"] > best_dt["val_acc"]:
            best_dt = rec
            best_dt_preds = preds
    _track(best_dt, best_dt_preds)

    # Raw+PCA 最优代表深度对照
    rec, preds = _eval_classifier(
        build_decision_tree(max_depth=12),
        x_tr_raw_pca, y_train, x_va_raw_pca, y_val, x_te_raw_pca, y_test,
        label="DecisionTree", feature_set="Raw+PCA", params="max_depth=12",
    )
    _track(rec, preds)

    # 3. KNN 超参数扫描 (Raw+PCA vs HOG+PCA)
    best_knn_raw, best_knn_raw_preds = None, None
    best_knn_hog, best_knn_hog_preds = None, None
    for k in ML_CONFIG["knn_k_values"]:
        rec_r, preds_r = _eval_classifier(
            build_knn(n_neighbors=k),
            x_tr_raw_pca, y_train, x_va_raw_pca, y_val, x_te_raw_pca, y_test,
            label="KNN", feature_set="Raw+PCA", params=f"k={k}, distance",
        )
        sweeps["knn_raw_pca"].append({"k": k, "val_acc": rec_r["val_acc"], "test_acc": rec_r["test_acc"]})
        if best_knn_raw is None or rec_r["val_acc"] > best_knn_raw["val_acc"]:
            best_knn_raw, best_knn_raw_preds = rec_r, preds_r

        rec_h, preds_h = _eval_classifier(
            build_knn(n_neighbors=k),
            x_tr_hog_pca, y_train, x_va_hog_pca, y_val, x_te_hog_pca, y_test,
            label="KNN", feature_set="HOG+PCA", params=f"k={k}, distance",
        )
        sweeps["knn_hog_pca"].append({"k": k, "val_acc": rec_h["val_acc"], "test_acc": rec_h["test_acc"]})
        if best_knn_hog is None or rec_h["val_acc"] > best_knn_hog["val_acc"]:
            best_knn_hog, best_knn_hog_preds = rec_h, preds_h

    _track(best_knn_raw, best_knn_raw_preds)
    _track(best_knn_hog, best_knn_hog_preds)

    # 4. 随机森林 (Raw+PCA vs HOG+PCA)
    rec, preds = _eval_classifier(
        build_random_forest(n_estimators=200, max_depth=24),
        x_tr_raw_pca, y_train, x_va_raw_pca, y_val, x_te_raw_pca, y_test,
        label="RandomForest", feature_set="Raw+PCA", params="n=200, depth=24",
    )
    _track(rec, preds)

    rec, preds = _eval_classifier(
        build_random_forest(n_estimators=200, max_depth=24),
        x_tr_hog_pca, y_train, x_va_hog_pca, y_val, x_te_hog_pca, y_test,
        label="RandomForest", feature_set="HOG+PCA", params="n=200, depth=24",
    )
    _track(rec, preds)

    # 5. LinearSVC（全量 45,000 样本，对比 Raw / Raw_Scaled / HOG / HOG_Scaled）
    rec_raw_unscaled, _ = _eval_classifier(
        build_linear_svm(C=0.01),
        x_tr_raw_pca, y_train, x_va_raw_pca, y_val, x_te_raw_pca, y_test,
        label="LinearSVC", feature_set="Raw+PCA", params="C=0.01",
    )
    _track(rec_raw_unscaled, _)

    rec_hog_unscaled, _ = _eval_classifier(
        build_linear_svm(C=0.01),
        x_tr_hog, y_train, x_va_hog, y_val, x_te_hog, y_test,
        label="LinearSVC", feature_set="HOG", params="C=0.01 (无标准化)",
    )
    sweeps["scaler_ablation"].append(
        {"model": "LinearSVC (HOG)", "scaling": "无 StandardScaler", "val_acc": rec_hog_unscaled["val_acc"], "test_acc": rec_hog_unscaled["test_acc"]}
    )

    rec_hog_scaled, preds_hog_scaled = _eval_classifier(
        build_linear_svm(C=0.01),
        x_tr_hog_sc, y_train, x_va_hog_sc, y_val, x_te_hog_sc, y_test,
        label="LinearSVC", feature_set="HOG+Scale", params="C=0.01 (含标准化)",
    )
    sweeps["scaler_ablation"].append(
        {"model": "LinearSVC (HOG)", "scaling": "含 StandardScaler", "val_acc": rec_hog_scaled["val_acc"], "test_acc": rec_hog_scaled["test_acc"]}
    )
    _track(rec_hog_scaled, preds_hog_scaled)

    # 6. RBF-SVC（分层子集 10,000 样本：核矩阵复杂度 O(n^2) 权衡）
    rec_rbf_raw, preds_rbf_raw = _eval_classifier(
        build_rbf_svm(C=3.0),
        x_tr_raw_pca[sub_idx], y_train[sub_idx], x_va_raw_pca, y_val, x_te_raw_pca, y_test,
        label="RBF-SVC (10k)", feature_set="Raw+PCA", params="C=3.0, gamma=scale",
    )
    _track(rec_rbf_raw, preds_rbf_raw)

    # C 超参数扫描 (HOG+PCA, 10k)
    best_rbf_hog, best_rbf_hog_preds = None, None
    for c_val in ML_CONFIG["svm_c_values"]:
        rec_c, preds_c = _eval_classifier(
            build_rbf_svm(C=c_val),
            x_tr_hog_pca[sub_idx], y_train[sub_idx], x_va_hog_pca, y_val, x_te_hog_pca, y_test,
            label="RBF-SVC (10k)", feature_set="HOG+PCA", params=f"C={c_val}, gamma=scale",
        )
        sweeps["svm_rbf_hog_pca_c"].append({"C": c_val, "val_acc": rec_c["val_acc"], "test_acc": rec_c["test_acc"]})
        if best_rbf_hog is None or rec_c["val_acc"] > best_rbf_hog["val_acc"]:
            best_rbf_hog, best_rbf_hog_preds = rec_c, preds_c
    _track(best_rbf_hog, best_rbf_hog_preds)

    # 额外记录：HOG+Scale (未降维) 上的 RBF-SVC (10k) 对比 PCA 信息损失
    rec_rbf_hog_full, preds_rbf_hog_full = _eval_classifier(
        build_rbf_svm(C=3.0),
        x_tr_hog_sc[sub_idx], y_train[sub_idx], x_va_hog_sc, y_val, x_te_hog_sc, y_test,
        label="RBF-SVC (10k)", feature_set="HOG+Scale", params="C=3.0, gamma=scale",
    )
    _track(rec_rbf_hog_full, preds_rbf_hog_full)

    # 额外记录：StandardScaler 对 Raw 像素 LinearSVC 的影响（子集 10k 对比）
    rec_sc_no, _ = _eval_classifier(
        build_linear_svm(C=0.01),
        x_tr_raw[sub_idx], y_train[sub_idx], x_va_raw, y_val, x_te_raw, y_test,
        label="LinearSVC (10k Raw)", feature_set="Raw", params="C=0.01 (无标准化)",
    )
    rec_sc_yes, _ = _eval_classifier(
        build_linear_svm(C=0.01),
        x_tr_raw_sc[sub_idx], y_train[sub_idx], x_va_raw_sc, y_val, x_te_raw_sc, y_test,
        label="LinearSVC (10k Raw)", feature_set="Raw+Scale", params="C=0.01 (含标准化)",
    )
    sweeps["scaler_ablation"].append(
        {"model": "LinearSVC (10k Raw)", "scaling": "无 StandardScaler", "val_acc": rec_sc_no["val_acc"], "test_acc": rec_sc_no["test_acc"]}
    )
    sweeps["scaler_ablation"].append(
        {"model": "LinearSVC (10k Raw)", "scaling": "含 StandardScaler", "val_acc": rec_sc_yes["val_acc"], "test_acc": rec_sc_yes["test_acc"]}
    )

    payload = {
        "feature_meta": data["meta"],
        "results": results,
        "sweeps": sweeps,
        "best_model": best_record,
    }
    save_json(payload, METRICS_DIR / "ml_results.json")
    save_csv(results, METRICS_DIR / "ml_summary.csv")
    np.savez_compressed(
        METRICS_DIR / "ml_best_preds.npz",
        y_true=y_test,
        y_pred=best_preds,
    )

    print(
        f"\n>>> 路线 A 最优模型: {best_record['model']} ({best_record['feature']}, {best_record['params']}) "
        f"| 测试集准确率: {best_record['test_acc']*100:.2f}%"
    )
    return payload


if __name__ == "__main__":
    run_ml_experiments()
