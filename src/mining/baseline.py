"""Majority-class baseline classifier (DT-35)."""

from __future__ import annotations

from collections import Counter
from typing import Any, Optional

import numpy as np


class MajorityBaseline:
    """Majority-class baseline that always predicts the most frequent class."""

    def __init__(self) -> None:
        self.majority_class_: Optional[str] = None
        self.classes_: np.ndarray = np.array([])

    def fit(self, X: Any, y: np.ndarray) -> "MajorityBaseline":
        counts = Counter(y)
        self.majority_class_ = counts.most_common(1)[0][0]
        self.classes_ = np.array(sorted(counts.keys()))
        return self

    def predict(self, X: Any) -> np.ndarray:
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        return np.full(n, self.majority_class_, dtype=object)
