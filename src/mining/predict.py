"""Reusable emotion prediction pipeline (DT-8).

Loads the best trained model and preprocessing/feature artifacts to provide
clean single-text, probability, explanation, and batch inference.
"""

from __future__ import annotations

import json
import os
import pickle
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix, hstack

from src.evaluation.error_analysis import explain_prediction
from src.features.lexicon_features import LEXICON_EMOTIONS, compute_lexicon_features, load_lexicon
from src.preprocessing.arabic_cleaner import normalize_arabic_text

_PUNCT_RE = re.compile(r"[!?.،؛؟…\-:;\"'()]")
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000027BF"
    "]",
    flags=re.UNICODE,
)


CONFIDENCE_THRESHOLD: float = 0.5


class EmotionPredictor:
    """End-to-end inference wrapper for Arabic Darija emotion detection."""

    def __init__(
        self,
        model_path: str = "models/best_model.pkl",
        vectorizer_path: str = "models/tfidf_vectorizer.pkl",
        scaler_path: str = "models/stylistic_scaler.pkl",
        lexicon_path: str = "data/external/arsel_lexicon.tsv",
        metadata_path: str = "data/processed/features/feature_metadata.json",
    ) -> None:
        with open(model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(vectorizer_path, "rb") as f:
            self.vectorizer = pickle.load(f)
        with open(scaler_path, "rb") as f:
            self.scaler = pickle.load(f)

        self.lexicon: Dict[str, np.ndarray] = (
            load_lexicon(lexicon_path) if os.path.exists(lexicon_path) else {}
        )

        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.feature_names: List[str] = json.load(f).get("feature_names", [])
        else:
            self.feature_names = (
                self.vectorizer.get_feature_names_out().tolist()
                + [f"lex_{e}" for e in LEXICON_EMOTIONS]
                + ["sty_text_length", "sty_word_count", "sty_punctuation_count", "sty_emoji_count"]
            )

        self.classes_: List[str] = (
            [str(c) for c in self.model.classes_]
            if hasattr(self.model, "classes_")
            else []
        )

    def preprocess(self, text: str) -> str:
        """Apply Arabic text normalization and social noise cleaning."""
        if not text or not str(text).strip():
            return ""
        return normalize_arabic_text(str(text))

    def _compute_stylistic_row(self, raw_text: str, clean_text: str) -> np.ndarray:
        raw_str = str(raw_text) if raw_text is not None else ""
        clean_str = str(clean_text) if clean_text is not None else ""
        arr = np.array(
            [[
                float(len(clean_str)),
                float(len(clean_str.split())),
                float(len(_PUNCT_RE.findall(raw_str))),
                float(len(_EMOJI_RE.findall(raw_str))),
            ]],
            dtype=np.float32,
        )
        return self.scaler.transform(arr)

    def extract_features(self, text: str) -> csr_matrix:
        """Compute combined [TF-IDF | ArSEL | Stylistic] feature vector."""
        clean = self.preprocess(text)
        X_tfidf = self.vectorizer.transform([clean])
        lex_vec, _ = compute_lexicon_features(clean, self.lexicon)
        X_lex = csr_matrix(lex_vec.reshape(1, -1))
        X_sty = csr_matrix(self._compute_stylistic_row(text, clean))
        return hstack([X_tfidf, X_lex, X_sty], format="csr")

    def predict(self, text: str) -> str:
        """Predict emotion label for a single text input."""
        X = self.extract_features(text)
        return str(self.model.predict(X)[0])

    def predict_proba(self, text: str) -> Dict[str, float]:
        """Return probability distribution over emotion classes."""
        X = self.extract_features(text)
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X)[0]
            return {cls: round(float(p), 4) for cls, p in zip(self.classes_, probs)}
        pred = str(self.model.predict(X)[0])
        return {cls: (1.0 if cls == pred else 0.0) for cls in self.classes_}

    def predict_with_details(self, text: str, top_k: int = 5) -> Dict[str, Any]:
        """Return emotion, confidence, uncertainty flag, probabilities, and top feature explanations."""
        X = self.extract_features(text)
        pred = str(self.model.predict(X)[0])
        if hasattr(self.model, "predict_proba"):
            probs_arr = self.model.predict_proba(X)[0]
            probs = {cls: round(float(p), 4) for cls, p in zip(self.classes_, probs_arr)}
            confidence = round(float(np.max(probs_arr)), 4)
        else:
            probs = {cls: (1.0 if cls == pred else 0.0) for cls in self.classes_}
            confidence = 1.0

        uncertain = confidence < CONFIDENCE_THRESHOLD
        drivers = explain_prediction(self.model, X, self.feature_names, pred, top_k=top_k)
        return {
            "text": text,
            "emotion": pred,
            "confidence": confidence,
            "uncertain": uncertain,
            "probabilities": probs,
            "top_features": [{"feature": f, "contribution": c} for f, c in drivers],
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        """Run batch prediction with confidence scores and probabilities."""
        return [self.predict_with_details(t) for t in texts]
