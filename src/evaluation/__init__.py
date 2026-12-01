"""Evaluation and error analysis modules for Arabic Emotion Detection."""

from src.evaluation.evaluate import (
    compare_models,
    compute_metrics,
    generate_classification_report,
    plot_confusion_matrix,
)

__all__ = [
    "compare_models",
    "compute_metrics",
    "generate_classification_report",
    "plot_confusion_matrix",
]
