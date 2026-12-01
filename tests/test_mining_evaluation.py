"""Unit tests for mining models and evaluation module (DT-35, DT-51)."""

import os
import numpy as np

from src.evaluation.evaluate import (
    compare_models,
    compute_metrics,
    generate_classification_report,
    plot_confusion_matrix,
)
from src.mining.train import MajorityBaseline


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
