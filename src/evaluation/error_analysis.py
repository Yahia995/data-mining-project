"""Model explainability and systematic error analysis (DT-55).

Provides global and local feature explanations for linear/tree models
and categorizes misclassified test samples by failure mode.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

_LATIN_RE = re.compile(r"[A-Za-z]")


def explain_prediction(
    model: Any,
    x_row: Any,
    feature_names: Sequence[str],
    predicted_class: str,
    top_k: int = 5,
) -> List[Tuple[str, float]]:
    """Return top-k features driving a linear model's prediction for a single sample."""
    if not hasattr(model, "coef_") or not hasattr(model, "classes_"):
        return []

    classes = list(model.classes_)
    if predicted_class not in classes:
        return []

    cls_idx = classes.index(predicted_class)
    if model.coef_.shape[0] == 1 and len(classes) == 2:
        coefs = model.coef_[0] if cls_idx == 1 else -model.coef_[0]
    else:
        coefs = model.coef_[cls_idx]

    row_arr = x_row.toarray().ravel() if hasattr(x_row, "toarray") else np.asarray(x_row).ravel()
    nz_idx = np.nonzero(row_arr)[0]
    if len(nz_idx) == 0:
        return []

    contribs = [(feature_names[i], float(row_arr[i] * coefs[i])) for i in nz_idx]
    contribs.sort(key=lambda pair: abs(pair[1]), reverse=True)
    return [(name, round(score, 4)) for name, score in contribs[:top_k]]


def get_global_explanations(
    model: Any,
    feature_names: Sequence[str],
    top_k: int = 10,
) -> Dict[str, List[Tuple[str, float]]]:
    """Extract global top-k positive features per class (or Gini importances for RF)."""
    if hasattr(model, "coef_") and hasattr(model, "classes_"):
        out: Dict[str, List[Tuple[str, float]]] = {}
        for idx, cls in enumerate(model.classes_):
            if model.coef_.shape[0] == 1 and len(model.classes_) == 2:
                coefs = model.coef_[0] if idx == 1 else -model.coef_[0]
            else:
                coefs = model.coef_[idx]
            top_idx = np.argsort(coefs)[::-1][:top_k]
            out[str(cls)] = [(feature_names[i], round(float(coefs[i]), 4)) for i in top_idx]
        return out

    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        top_idx = np.argsort(imp)[::-1][:top_k]
        return {"global_gini": [(feature_names[i], round(float(imp[i]), 5)) for i in top_idx]}

    return {}


def categorize_error(
    text_raw: str,
    text_clean: str,
    active_tfidf_count: int,
    prob_margin: float,
) -> str:
    """Assign a primary failure category to a misclassified sample."""
    if len(str(text_clean)) < 25:
        return "short_text"
    if _LATIN_RE.search(str(text_raw)):
        return "dialect_or_arabizi_mixing"
    if active_tfidf_count <= 2:
        return "dialect_oov_sparse"
    if prob_margin < 0.12:
        return "emotion_ambiguity"
    return "model_limitation"


def analyze_errors(
    test_df: pd.DataFrame,
    X_test: Any,
    y_true: Sequence[str],
    model: Any,
    feature_names: Sequence[str],
    tfidf_dim: int,
    save_csv_path: str = "docs/reports/error_analysis_samples.csv",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Run systematic error analysis on all misclassified test samples."""
    y_pred = model.predict(X_test)
    probs = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

    records: List[Dict[str, Any]] = []
    for idx in range(len(y_true)):
        true_lbl = str(y_true[idx])
        pred_lbl = str(y_pred[idx])
        if true_lbl == pred_lbl:
            continue

        row_meta = test_df.iloc[idx]
        text_raw = str(row_meta.get("text_raw", ""))
        text_clean = str(row_meta.get("text_clean", ""))

        x_row = X_test[idx]
        row_arr = x_row.toarray().ravel() if hasattr(x_row, "toarray") else np.asarray(x_row).ravel()
        active_tfidf = int(np.count_nonzero(row_arr[:tfidf_dim]))

        if probs is not None:
            sorted_p = np.sort(probs[idx])[::-1]
            margin = float(sorted_p[0] - sorted_p[1]) if len(sorted_p) > 1 else 1.0
            conf = float(sorted_p[0])
        else:
            margin = 1.0
            conf = 1.0

        category = categorize_error(text_raw, text_clean, active_tfidf, margin)
        top_drivers = explain_prediction(model, x_row, feature_names, pred_lbl, top_k=3)

        records.append({
            "index": idx,
            "true_emotion": true_lbl,
            "pred_emotion": pred_lbl,
            "confidence": round(conf, 4),
            "prob_margin": round(margin, 4),
            "text_length": len(text_clean),
            "active_tfidf_tokens": active_tfidf,
            "error_category": category,
            "top_drivers": "; ".join(f"{f}({s:+.3f})" for f, s in top_drivers),
            "text_raw": text_raw,
            "text_clean": text_clean,
        })

    errors_df = pd.DataFrame(records)
    cat_pct = (
        (errors_df["error_category"].value_counts(normalize=True) * 100.0).round(2).to_dict()
        if not errors_df.empty
        else {}
    )

    if save_csv_path and not errors_df.empty:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
        errors_df.to_csv(save_csv_path, index=False, encoding="utf-8")

    return errors_df, cat_pct
