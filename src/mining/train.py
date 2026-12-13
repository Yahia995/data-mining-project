"""Model training and model selection pipeline (DT-35, DT-44, DT-46, DT-47, DT-48).

Trains:
- EXP-001: MajorityBaseline (DT-35)
- EXP-002: LogisticRegression on TF-IDF (DT-44)
- EXP-003: MultinomialNB on TF-IDF with alpha tuning (DT-46)
- EXP-004: LinearSVC (calibrated) on TF-IDF with C tuning (DT-47)
- EXP-005: RandomForestClassifier on Combined [TF-IDF | ArSEL | Stylistic] (DT-48)
- EXP-006: LogisticRegression on Combined [TF-IDF | ArSEL | Stylistic] (ablation check)
- EXP-007: StackingEnsemble (Calibrated LR_comb + MNB_tfidf + Calibrated LinearSVC_tfidf)
- EXP-008: OvR_Best (OneVsRestClassifier + GridSearchCV on Combined)
- EXP-009: OvO_Best (OneVsOneClassifier + GridSearchCV on Combined)
- EXP-010: LogisticRegression_balanced (C=5.0, class_weight='balanced' on Combined)

Tunes hyperparameters on validation set / CV, evaluates all models on test set,
logs results to docs/experiments/experiment_log.csv, and saves models to models/.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import pickle
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import load_npz
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.evaluation.evaluate import compute_metrics
from src.mining.baseline import MajorityBaseline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# MajorityBaseline imported from src.mining.baseline for pickle portability


def _save_model(model: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def _extract_lr_top_features(
    model: LogisticRegression,
    feature_names: List[str],
    top_k: int = 10,
) -> Dict[str, List[Tuple[str, float]]]:
    """Extract top-k positive coefficient features per emotion class."""
    top_features: Dict[str, List[Tuple[str, float]]] = {}
    for idx, cls in enumerate(model.classes_):
        coefs = model.coef_[idx]
        top_idx = np.argsort(coefs)[::-1][:top_k]
        top_features[str(cls)] = [
            (feature_names[i], round(float(coefs[i]), 4)) for i in top_idx
        ]
    return top_features


def train_and_select_models(
    features_dir: str = "data/processed/features",
    models_dir: str = "models",
    exp_log_path: str = "docs/experiments/experiment_log.csv",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train all candidate models, tune on validation set, evaluate on test set, and select winner."""
    X_train_tfidf = load_npz(os.path.join(features_dir, "X_train_tfidf.npz"))
    X_val_tfidf = load_npz(os.path.join(features_dir, "X_val_tfidf.npz"))
    X_test_tfidf = load_npz(os.path.join(features_dir, "X_test_tfidf.npz"))

    X_train_comb = load_npz(os.path.join(features_dir, "X_train_combined.npz"))
    X_val_comb = load_npz(os.path.join(features_dir, "X_val_combined.npz"))
    X_test_comb = load_npz(os.path.join(features_dir, "X_test_combined.npz"))

    y_train = np.load(os.path.join(features_dir, "y_train.npy"), allow_pickle=True)
    y_val = np.load(os.path.join(features_dir, "y_val.npy"), allow_pickle=True)
    y_test = np.load(os.path.join(features_dir, "y_test.npy"), allow_pickle=True)

    with open(os.path.join(features_dir, "feature_metadata.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    all_feature_names = meta["feature_names"]
    tfidf_feature_names = all_feature_names[: meta["tfidf_dim"]]
    labels = sorted(np.unique(y_train).tolist())

    os.makedirs(models_dir, exist_ok=True)
    experiments: List[Dict[str, Any]] = []
    test_results: Dict[str, Dict[str, Any]] = {}
    trained_models: Dict[str, Tuple[Any, str]] = {}

    # ── EXP-001: Majority Baseline (DT-35) ───────────────────────────────────
    baseline = MajorityBaseline().fit(X_train_tfidf, y_train)
    _save_model(baseline, os.path.join(models_dir, "majority_baseline.pkl"))
    val_m = compute_metrics(y_val, baseline.predict(X_val_tfidf), labels)
    test_m = compute_metrics(y_test, baseline.predict(X_test_tfidf), labels)
    test_results["MajorityBaseline"] = test_m
    trained_models["MajorityBaseline"] = (baseline, "tfidf")
    experiments.append({
        "exp_id": "EXP-001",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "none",
        "model": "MajorityBaseline",
        "hyperparameters": "default",
        "val_macro_f1": round(val_m["macro_f1"], 4),
        "accuracy": round(test_m["accuracy"], 4),
        "macro_f1": round(test_m["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": f"Always predicts '{baseline.majority_class_}'",
    })
    logger.info("EXP-001 MajorityBaseline | Test Acc=%.4f | Macro F1=%.4f", test_m["accuracy"], test_m["macro_f1"])

    # ── EXP-002: Logistic Regression (DT-44) ─────────────────────────────────
    best_lr, best_lr_c, best_lr_val = None, 1.0, -1.0
    for c_val in (0.1, 1.0, 5.0, 10.0):
        lr = LogisticRegression(C=c_val, solver="lbfgs", max_iter=1000, random_state=random_state)
        lr.fit(X_train_tfidf, y_train)
        m = compute_metrics(y_val, lr.predict(X_val_tfidf), labels)
        if m["macro_f1"] > best_lr_val:
            best_lr_val = m["macro_f1"]
            best_lr_c = c_val
            best_lr = lr
    _save_model(best_lr, os.path.join(models_dir, "logistic_regression.pkl"))
    test_m = compute_metrics(y_test, best_lr.predict(X_test_tfidf), labels)
    test_results["LogisticRegression"] = test_m
    trained_models["LogisticRegression"] = (best_lr, "tfidf")
    lr_top10 = _extract_lr_top_features(best_lr, tfidf_feature_names, top_k=10)
    experiments.append({
        "exp_id": "EXP-002",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf_10000_1_2gram",
        "model": "LogisticRegression",
        "hyperparameters": f"C={best_lr_c}, solver=lbfgs, max_iter=1000",
        "val_macro_f1": round(best_lr_val, 4),
        "accuracy": round(test_m["accuracy"], 4),
        "macro_f1": round(test_m["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": "Tuned C on val set; top-10 features extracted",
    })
    logger.info("EXP-002 LogisticRegression (C=%s) | Test Acc=%.4f | Macro F1=%.4f", best_lr_c, test_m["accuracy"], test_m["macro_f1"])

    # ── EXP-003: Multinomial Naive Bayes (DT-46) ─────────────────────────────
    best_nb, best_nb_alpha, best_nb_val = None, 1.0, -1.0
    for alpha in (0.1, 0.5, 1.0):
        nb = MultinomialNB(alpha=alpha)
        nb.fit(X_train_tfidf, y_train)
        m = compute_metrics(y_val, nb.predict(X_val_tfidf), labels)
        if m["macro_f1"] > best_nb_val:
            best_nb_val = m["macro_f1"]
            best_nb_alpha = alpha
            best_nb = nb
    _save_model(best_nb, os.path.join(models_dir, "naive_bayes.pkl"))
    test_m = compute_metrics(y_test, best_nb.predict(X_test_tfidf), labels)
    test_results["MultinomialNB"] = test_m
    trained_models["MultinomialNB"] = (best_nb, "tfidf")
    experiments.append({
        "exp_id": "EXP-003",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf_10000_1_2gram",
        "model": "MultinomialNB",
        "hyperparameters": f"alpha={best_nb_alpha}",
        "val_macro_f1": round(best_nb_val, 4),
        "accuracy": round(test_m["accuracy"], 4),
        "macro_f1": round(test_m["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": "TF-IDF only (non-negative requirement); tuned alpha",
    })
    logger.info("EXP-003 MultinomialNB (alpha=%s) | Test Acc=%.4f | Macro F1=%.4f", best_nb_alpha, test_m["accuracy"], test_m["macro_f1"])

    # ── EXP-004: SVM Linear (DT-47) ──────────────────────────────────────────
    best_svm_raw, best_svm_c, best_svm_val = None, 1.0, -1.0
    for c_val in (0.01, 0.1, 1.0, 10.0):
        svm = LinearSVC(C=c_val, max_iter=10000, random_state=random_state)
        svm.fit(X_train_tfidf, y_train)
        m = compute_metrics(y_val, svm.predict(X_val_tfidf), labels)
        if m["macro_f1"] > best_svm_val:
            best_svm_val = m["macro_f1"]
            best_svm_c = c_val
            best_svm_raw = svm
    calibrated_svm = CalibratedClassifierCV(
        LinearSVC(C=best_svm_c, max_iter=10000, random_state=random_state), cv=5
    )
    calibrated_svm.fit(X_train_tfidf, y_train)
    _save_model(calibrated_svm, os.path.join(models_dir, "svm_linear.pkl"))
    test_m = compute_metrics(y_test, calibrated_svm.predict(X_test_tfidf), labels)
    test_results["LinearSVM"] = test_m
    trained_models["LinearSVM"] = (calibrated_svm, "tfidf")
    experiments.append({
        "exp_id": "EXP-004",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf_10000_1_2gram",
        "model": "LinearSVC_Calibrated",
        "hyperparameters": f"C={best_svm_c}, max_iter=10000, cv=5",
        "val_macro_f1": round(best_svm_val, 4),
        "accuracy": round(test_m["accuracy"], 4),
        "macro_f1": round(test_m["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": "Tuned C on val set; CalibratedClassifierCV for probabilities",
    })
    logger.info("EXP-004 LinearSVM (C=%s) | Test Acc=%.4f | Macro F1=%.4f", best_svm_c, test_m["accuracy"], test_m["macro_f1"])

    # ── EXP-005: Random Forest on Combined Features (DT-48) ──────────────────
    rf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1)
    rf.fit(X_train_comb, y_train)
    _save_model(rf, os.path.join(models_dir, "random_forest.pkl"))
    val_m = compute_metrics(y_val, rf.predict(X_val_comb), labels)
    test_m = compute_metrics(y_test, rf.predict(X_test_comb), labels)
    test_results["RandomForest"] = test_m
    trained_models["RandomForest"] = (rf, "combined")
    rf_top_idx = np.argsort(rf.feature_importances_)[::-1][:20]
    rf_top20 = [(all_feature_names[i], round(float(rf.feature_importances_[i]), 5)) for i in rf_top_idx]
    experiments.append({
        "exp_id": "EXP-005",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf+arsel+stylistic",
        "model": "RandomForestClassifier",
        "hyperparameters": "n_estimators=200",
        "val_macro_f1": round(val_m["macro_f1"], 4),
        "accuracy": round(test_m["accuracy"], 4),
        "macro_f1": round(test_m["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": "Combined features; Gini importance extracted",
    })
    logger.info("EXP-005 RandomForest | Test Acc=%.4f | Macro F1=%.4f", test_m["accuracy"], test_m["macro_f1"])

    # ── EXP-006: Logistic Regression on Combined Features (Feature Ablation) ─
    lr_comb = LogisticRegression(C=best_lr_c, solver="lbfgs", max_iter=1000, random_state=random_state)
    lr_comb.fit(X_train_comb, y_train)
    _save_model(lr_comb, os.path.join(models_dir, "logistic_regression_combined.pkl"))
    val_m_comb = compute_metrics(y_val, lr_comb.predict(X_val_comb), labels)
    test_m_comb = compute_metrics(y_test, lr_comb.predict(X_test_comb), labels)
    test_results["LogisticRegression_Combined"] = test_m_comb
    trained_models["LogisticRegression_Combined"] = (lr_comb, "combined")
    experiments.append({
        "exp_id": "EXP-006",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf+arsel+stylistic",
        "model": "LogisticRegression_Combined",
        "hyperparameters": f"C={best_lr_c}, solver=lbfgs, max_iter=1000",
        "val_macro_f1": round(val_m_comb["macro_f1"], 4),
        "accuracy": round(test_m_comb["accuracy"], 4),
        "macro_f1": round(test_m_comb["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m_comb["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": "Feature ablation: TF-IDF vs TF-IDF+ArSEL+stylistic",
    })
    logger.info("EXP-006 LogisticRegression_Combined | Test Acc=%.4f | Macro F1=%.4f", test_m_comb["accuracy"], test_m_comb["macro_f1"])

    # ── EXP-007: Stacking Ensemble (Phase 1) ─────────────────────────────────
    tfidf_dim = meta["tfidf_dim"]
    stacking_clf = StackingClassifier(
        estimators=[
            (
                "lr_combined",
                CalibratedClassifierCV(
                    LogisticRegression(C=5.0, max_iter=2000, random_state=random_state),
                    cv=3,
                ),
            ),
            (
                "nb_tfidf",
                Pipeline([
                    (
                        "tfidf_slice",
                        ColumnTransformer(
                            [("tfidf", "passthrough", slice(0, tfidf_dim))],
                            remainder="drop",
                        ),
                    ),
                    ("nb", MultinomialNB(alpha=0.5)),
                ]),
            ),
            (
                "svc_tfidf",
                Pipeline([
                    (
                        "tfidf_slice",
                        ColumnTransformer(
                            [("tfidf", "passthrough", slice(0, tfidf_dim))],
                            remainder="drop",
                        ),
                    ),
                    (
                        "svc",
                        CalibratedClassifierCV(
                            LinearSVC(C=1.0, max_iter=3000, random_state=random_state),
                            cv=3,
                        ),
                    ),
                ]),
            ),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=random_state),
        stack_method="predict_proba",
        cv=5,
        n_jobs=-1,
    )
    stacking_clf.fit(X_train_comb, y_train)
    _save_model(stacking_clf, os.path.join(models_dir, "stacking_ensemble.pkl"))
    val_m_stack = compute_metrics(y_val, stacking_clf.predict(X_val_comb), labels)
    test_m_stack = compute_metrics(y_test, stacking_clf.predict(X_test_comb), labels)
    test_results["StackingEnsemble"] = test_m_stack
    trained_models["StackingEnsemble"] = (stacking_clf, "combined")
    experiments.append({
        "exp_id": "EXP-007",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf+arsel+stylistic",
        "model": "StackingEnsemble",
        "hyperparameters": "base=[CalibratedLR(C=5.0,cv=3), MNB(alpha=0.5), CalibratedLinearSVC(C=1.0,cv=3)], meta=LR(C=1.0), cv=5",
        "val_macro_f1": round(val_m_stack["macro_f1"], 4),
        "accuracy": round(test_m_stack["accuracy"], 4),
        "macro_f1": round(test_m_stack["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m_stack["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": "Phase 1 StackingClassifier (predict_proba, cv=5) combining LR_comb + MNB_tfidf + LinearSVC_tfidf",
    })
    logger.info(
        "EXP-007 StackingEnsemble | Val Macro F1=%.4f | Test Acc=%.4f | Macro F1=%.4f",
        val_m_stack["macro_f1"],
        test_m_stack["accuracy"],
        test_m_stack["macro_f1"],
    )

    # ── EXP-008 & EXP-009: OvR vs OvO Ablation with GridSearchCV (Phase 2) ───
    ovr_ovo_param_grid = {
        "estimator__C": [0.1, 1.0, 5.0, 10.0],
        "estimator__class_weight": [None, "balanced"],
    }

    ovr_gs = GridSearchCV(
        OneVsRestClassifier(LogisticRegression(max_iter=2000, random_state=random_state)),
        param_grid=ovr_ovo_param_grid,
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
    )
    ovr_gs.fit(X_train_comb, y_train)
    ovr_best = ovr_gs.best_estimator_
    _save_model(ovr_best, os.path.join(models_dir, "ovr_best.pkl"))
    val_m_ovr = compute_metrics(y_val, ovr_best.predict(X_val_comb), labels)
    test_m_ovr = compute_metrics(y_test, ovr_best.predict(X_test_comb), labels)
    ovr_delta = test_m_ovr["macro_f1"] - test_m_comb["macro_f1"]
    test_results["OvR_Best"] = test_m_ovr
    trained_models["OvR_Best"] = (ovr_best, "combined")
    experiments.append({
        "exp_id": "EXP-008",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf+arsel+stylistic",
        "model": "OvR_Best",
        "hyperparameters": f"C={ovr_gs.best_params_['estimator__C']}, class_weight={ovr_gs.best_params_['estimator__class_weight']}, cv=5 (cv_f1={ovr_gs.best_score_:.4f})",
        "val_macro_f1": round(val_m_ovr["macro_f1"], 4),
        "accuracy": round(test_m_ovr["accuracy"], 4),
        "macro_f1": round(test_m_ovr["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m_ovr["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": f"Phase 2 GridSearchCV OneVsRest ablation; delta vs EXP-006 Macro F1 = {ovr_delta:+.4f}",
    })
    logger.info(
        "EXP-008 OvR_Best (%s) | CV F1=%.4f | Val F1=%.4f | Test Acc=%.4f | Macro F1=%.4f (delta vs EXP-006: %+.4f)",
        ovr_gs.best_params_,
        ovr_gs.best_score_,
        val_m_ovr["macro_f1"],
        test_m_ovr["accuracy"],
        test_m_ovr["macro_f1"],
        ovr_delta,
    )

    ovo_gs = GridSearchCV(
        OneVsOneClassifier(LogisticRegression(max_iter=2000, random_state=random_state)),
        param_grid=ovr_ovo_param_grid,
        scoring="f1_macro",
        cv=5,
        n_jobs=-1,
    )
    ovo_gs.fit(X_train_comb, y_train)
    ovo_best = ovo_gs.best_estimator_
    _save_model(ovo_best, os.path.join(models_dir, "ovo_best.pkl"))
    val_m_ovo = compute_metrics(y_val, ovo_best.predict(X_val_comb), labels)
    test_m_ovo = compute_metrics(y_test, ovo_best.predict(X_test_comb), labels)
    ovo_delta = test_m_ovo["macro_f1"] - test_m_comb["macro_f1"]
    test_results["OvO_Best"] = test_m_ovo
    trained_models["OvO_Best"] = (ovo_best, "combined")
    experiments.append({
        "exp_id": "EXP-009",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf+arsel+stylistic",
        "model": "OvO_Best",
        "hyperparameters": f"C={ovo_gs.best_params_['estimator__C']}, class_weight={ovo_gs.best_params_['estimator__class_weight']}, cv=5 (cv_f1={ovo_gs.best_score_:.4f})",
        "val_macro_f1": round(val_m_ovo["macro_f1"], 4),
        "accuracy": round(test_m_ovo["accuracy"], 4),
        "macro_f1": round(test_m_ovo["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m_ovo["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": f"Phase 2 GridSearchCV OneVsOne ablation; delta vs EXP-006 Macro F1 = {ovo_delta:+.4f}",
    })
    logger.info(
        "EXP-009 OvO_Best (%s) | CV F1=%.4f | Val F1=%.4f | Test Acc=%.4f | Macro F1=%.4f (delta vs EXP-006: %+.4f)",
        ovo_gs.best_params_,
        ovo_gs.best_score_,
        val_m_ovo["macro_f1"],
        test_m_ovo["accuracy"],
        test_m_ovo["macro_f1"],
        ovo_delta,
    )

    # ── EXP-010: Class Weight Balanced Baseline (Phase 3) ────────────────────
    lr_bal = LogisticRegression(
        C=5.0,
        solver="lbfgs",
        max_iter=2000,
        class_weight="balanced",
        random_state=random_state,
    )
    lr_bal.fit(X_train_comb, y_train)
    _save_model(lr_bal, os.path.join(models_dir, "logistic_regression_balanced.pkl"))
    val_m_bal = compute_metrics(y_val, lr_bal.predict(X_val_comb), labels)
    test_m_bal = compute_metrics(y_test, lr_bal.predict(X_test_comb), labels)
    per_class_deltas = {
        lbl: round(test_m_bal["per_class_f1"][lbl] - test_m_comb["per_class_f1"][lbl], 4)
        for lbl in labels
    }
    test_results["LogisticRegression_balanced"] = test_m_bal
    trained_models["LogisticRegression_balanced"] = (lr_bal, "combined")
    experiments.append({
        "exp_id": "EXP-010",
        "dataset_version": "dz_emotion_v1_clean_2800",
        "features": "tfidf+arsel+stylistic",
        "model": "LogisticRegression_balanced",
        "hyperparameters": "C=5.0, solver=lbfgs, max_iter=2000, class_weight=balanced",
        "val_macro_f1": round(val_m_bal["macro_f1"], 4),
        "accuracy": round(test_m_bal["accuracy"], 4),
        "macro_f1": round(test_m_bal["macro_f1"], 4),
        "per_class_f1": json.dumps({k: round(v, 4) for k, v in test_m_bal["per_class_f1"].items()}),
        "random_seed": random_state,
        "notes": (
            f"Phase 3 class_weight='balanced' sanity check; per-class F1 delta vs EXP-006: "
            f"anger={per_class_deltas['anger']:+.4f}, disgust={per_class_deltas['disgust']:+.4f}, "
            f"fear={per_class_deltas['fear']:+.4f}"
        ),
    })
    logger.info(
        "EXP-010 LogisticRegression_balanced | Val F1=%.4f | Test Acc=%.4f | Macro F1=%.4f | "
        "Deltas vs EXP-006: %s",
        val_m_bal["macro_f1"],
        test_m_bal["accuracy"],
        test_m_bal["macro_f1"],
        per_class_deltas,
    )

    # ── Model Selection (Select best by validation Macro F1) ─────────────────
    best_exp = max(experiments, key=lambda e: e["val_macro_f1"])
    winner_name = best_exp["model"].replace("LinearSVC_Calibrated", "LinearSVM").replace("RandomForestClassifier", "RandomForest")
    winner_model, winner_feat_type = trained_models[winner_name]
    _save_model(winner_model, os.path.join(models_dir, "best_model.pkl"))

    # Write experiment log CSV (preserve any additional experiments like EXP-007+)
    os.makedirs(os.path.dirname(exp_log_path), exist_ok=True)
    fieldnames = list(experiments[0].keys())
    classical_ids = {exp["exp_id"] for exp in experiments}
    extra_rows: List[Dict[str, Any]] = []
    if os.path.exists(exp_log_path):
        with open(exp_log_path, "r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("exp_id") not in classical_ids:
                    extra_rows.append(row)

    with open(exp_log_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(experiments + extra_rows)

    summary = {
        "winner_exp_id": best_exp["exp_id"],
        "winner_model": winner_name,
        "winner_feature_set": winner_feat_type,
        "winner_val_macro_f1": best_exp["val_macro_f1"],
        "winner_test_macro_f1": best_exp["macro_f1"],
        "winner_test_accuracy": best_exp["accuracy"],
        "lr_top10_features_per_class": lr_top10,
        "rf_top20_features": rf_top20,
        "ablation_ovr_ovo": {
            "baseline_lr_combined_test_macro_f1": round(test_m_comb["macro_f1"], 4),
            "ovr_best_params": ovr_gs.best_params_,
            "ovr_cv_macro_f1": round(float(ovr_gs.best_score_), 4),
            "ovr_test_macro_f1": round(test_m_ovr["macro_f1"], 4),
            "ovr_delta_vs_baseline": round(ovr_delta, 4),
            "ovo_best_params": ovo_gs.best_params_,
            "ovo_cv_macro_f1": round(float(ovo_gs.best_score_), 4),
            "ovo_test_macro_f1": round(test_m_ovo["macro_f1"], 4),
            "ovo_delta_vs_baseline": round(ovo_delta, 4),
        },
        "class_weight_comparison": {
            "unweighted_per_class_f1": {k: round(v, 4) for k, v in test_m_comb["per_class_f1"].items()},
            "balanced_per_class_f1": {k: round(v, 4) for k, v in test_m_bal["per_class_f1"].items()},
            "per_class_f1_delta": per_class_deltas,
        },
        "experiments": experiments,
        "test_results": test_results,
    }
    with open(os.path.join(models_dir, "model_selection_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(
        "Model Selection Winner: %s (%s) | Val Macro F1=%.4f | Test Macro F1=%.4f",
        winner_name,
        best_exp["exp_id"],
        best_exp["val_macro_f1"],
        best_exp["macro_f1"],
    )
    return summary


if __name__ == "__main__":
    train_and_select_models()
