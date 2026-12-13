"""Unified prediction serving layer for Arabic Emotion Detection."""

from __future__ import annotations

import os
import pickle
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    DZIRIBERT_BEST_DIR,
    MARBERTV2_BEST_DIR,
    ARABERTV2_BEST_DIR,
    TRANSFORMER_STACKING_META_PATH,
)

EMOTION_LABELS: List[str] = ["anger", "disgust", "fear", "happy", "sadness", "surprise"]
