"""Unit tests for mining models and evaluation module (DT-35, DT-51)."""

import os
import numpy as np

from src.evaluation.error_analysis import (
    categorize_error,
    explain_prediction,
    get_global_explanations,
)
from src.evaluation.evaluate import (
    compare_models,
    compute_metrics,
    generate_classification_report,
    plot_confusion_matrix,
)
from src.mining.baseline import MajorityBaseline


def test_majority_baseline():
    X = np.zeros((5, 3))
    y = np.array(["joy", "joy", "anger", "sadness", "joy"])
    clf = MajorityBaseline().fit(X, y)
    preds = clf.predict(X)
    assert len(preds) == 5
    assert all(p == "joy" for p in preds)


def test_compute_metrics_and_report():
    y_true = ["joy", "anger", "fear", "joy"]
    y_pred = ["joy", "anger", "joy", "joy"]
    m = compute_metrics(y_true, y_pred, labels=["anger", "fear", "joy"])
    assert np.isclose(m["accuracy"], 0.75)
    assert m["per_class_f1"]["anger"] == 1.0
    assert m["per_class_f1"]["fear"] == 0.0
    rep = generate_classification_report(y_true, y_pred, labels=["anger", "fear", "joy"])
    assert "anger" in rep and "joy" in rep


def test_plots_created(tmp_path):
    y_true = ["joy", "anger", "fear", "joy"]
    y_pred = ["joy", "anger", "joy", "joy"]
    cm_path = os.path.join(tmp_path, "cm.png")
    cm = plot_confusion_matrix(y_true, y_pred, labels=["anger", "fear", "joy"], save_path=cm_path)
    assert os.path.exists(cm_path)
    assert cm.shape == (3, 3)

    cmp_path = os.path.join(tmp_path, "cmp.png")
    compare_models(
        {
            "Baseline": {"accuracy": 0.17, "macro_f1": 0.05},
            "ModelA": {"accuracy": 0.55, "macro_f1": 0.54},
        },
        save_path=cmp_path,
    )
    assert os.path.exists(cmp_path)


def test_explainability_and_error_categorization():
    from sklearn.linear_model import LogisticRegression

    X = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    y = np.array(["happy", "happy", "anger", "anger"])
    clf = LogisticRegression().fit(X, y)

    global_exp = get_global_explanations(clf, ["f_joy", "f_anger"], top_k=2)
    assert "happy" in global_exp and "anger" in global_exp

    local_exp = explain_prediction(clf, X[0], ["f_joy", "f_anger"], "happy", top_k=2)
    assert len(local_exp) >= 1
    assert local_exp[0][0] == "f_joy"

    assert categorize_error("hi", "hi", 1, 0.5) == "short_text"
    assert categorize_error("wallah c'est grave", "wallah cest grave this is long enough", 5, 0.5) == "dialect_or_arabizi_mixing"
    long_ar = "هذا نص عربي طويل جدا يحتوي على كلمات كثيرة ومختلفة"
    assert categorize_error(long_ar, long_ar, 1, 0.5) == "dialect_oov_sparse"
    assert categorize_error(long_ar, long_ar, 5, 0.05) == "emotion_ambiguity"

