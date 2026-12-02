"""Reusable model evaluation and visualization module (DT-51).

Provides standardized metrics computation, classification reports,
normalized/raw confusion matrix heatmaps, and multi-model comparison charts.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute accuracy, macro precision/recall/F1, and per-class F1 scores."""
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)))

    per_class = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_class_f1 = {lbl: float(score) for lbl, score in zip(labels, per_class)}

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "per_class_f1": per_class_f1,
    }


def generate_classification_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[List[str]] = None,
) -> str:
    """Return a formatted sklearn classification report string."""
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)))
    return classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0)


def plot_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    normalize: bool = True,
    title: str = "Normalized Confusion Matrix",
) -> np.ndarray:
    """Plot and optionally save a confusion matrix heatmap."""
    if labels is None:
        labels = sorted(list(set(y_true) | set(y_pred)))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_plot = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )
        fmt = ".2f"
    else:
        cm_plot = cm
        fmt = "d"

    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Predicted Emotion")
    ax.set_ylabel("True Emotion")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm_plot


def compare_models(
    results_dict: Dict[str, Dict[str, Any]],
    save_path: Optional[str] = None,
    title: str = "Model Comparison — Accuracy vs Macro F1",
) -> None:
    """Generate a grouped bar chart comparing models on Accuracy and Macro F1."""
    if len(results_dict) < 2:
        raise ValueError("compare_models requires at least 2 models.")

    models = list(results_dict.keys())
    accuracies = [results_dict[m]["accuracy"] for m in models]
    macro_f1s = [results_dict[m]["macro_f1"] for m in models]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#3478F6")
    b2 = ax.bar(x + width / 2, macro_f1s, width, label="Macro F1", color="#10B981")

    ax.set_title(title)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2.0, h),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close(fig)
