"""Unified prediction serving layer for Arabic Emotion Detection (Phase 7).

Provides an abstract BasePredictor and three implementations:
- SklearnPredictor: loads the existing sklearn pickle (LogisticRegression, etc.)
- TransformerPredictor: loads a fine-tuned HF transformer checkpoint
- EnsemblePredictor: loads three transformer predictors + stacking meta-learner

A factory function load_predictor() reads the PREDICTOR_TYPE env var
(default "transformer", fallback to "sklearn" if transformer checkpoint missing).
"""

from __future__ import annotations

import json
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

from src.preprocessing.arabic_cleaner import normalize_arabic_text

from src.features.lexicon_features import (
    LEXICON_EMOTIONS,
    compute_lexicon_features,
    load_lexicon,
)

EMOTION_LABELS: List[str] = ["anger", "disgust", "fear", "happy", "sadness", "surprise"]


class BasePredictor(ABC):
    """Abstract base class for emotion predictors."""

    @abstractmethod
    def predict(self, text: str) -> str:
        ...

    @abstractmethod
    def predict_proba(self, text: str) -> Dict[str, float]:
        ...

    @abstractmethod
    def predict_with_details(self, text: str) -> Dict[str, Any]:
        ...

    @abstractmethod
    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        ...

    @property
    @abstractmethod
    def classes_(self) -> List[str]:
        ...

    @property
    @abstractmethod
    def model_type(self) -> str:
        ...

    @property
    @abstractmethod
    def available(self) -> bool:
        ...


class SklearnPredictor(BasePredictor):
    """Loads an existing sklearn pickle (LogisticRegression, Stacking, etc.)."""

    def __init__(
        self,
        model_path: str = "models/best_model.pkl",
        vectorizer_path: str = "models/tfidf_vectorizer.pkl",
        scaler_path: str = "models/stylistic_scaler.pkl",
        lexicon_path: str = "data/external/arsel_lexicon.tsv",
        metadata_path: str = "data/processed/features/feature_metadata.json",
        model_type: str = "sklearn",
    ) -> None:
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.scaler_path = scaler_path
        self.lexicon_path = lexicon_path
        self.metadata_path = metadata_path
        self._model_type = model_type
        self._model: Optional[Any] = None
        self._vectorizer: Optional[Any] = None
        self._scaler: Optional[Any] = None
        self._lexicon: Dict[str, np.ndarray] = {}
        self._feature_names: List[str] = []
        self._classes: List[str] = []
        self._load()

    def _load(self) -> None:
        import re

        from scipy.sparse import csr_matrix, hstack

        from src.preprocessing.arabic_cleaner import normalize_arabic_text

        self._PUNCT_RE = re.compile(r"[!?.،؛؟…\-:;\"'()]")
        self._EMOJI_RE = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F900-\U0001F9FF"
            "\U00002600-\U000027BF"
            "]",
            flags=re.UNICODE,
        )

        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(self.vectorizer_path, "rb") as f:
            self._vectorizer = pickle.load(f)
        with open(self.scaler_path, "rb") as f:
            self._scaler = pickle.load(f)

        self._lexicon = load_lexicon(self.lexicon_path) if os.path.exists(self.lexicon_path) else {}
        if os.path.exists(self.metadata_path):
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                self._feature_names = json.load(f).get("feature_names", [])
        else:
            vf = self._vectorizer.get_feature_names_out().tolist()
            self._feature_names = (
                vf
                + [f"lex_{e}" for e in LEXICON_EMOTIONS]
                + ["sty_text_length", "sty_word_count", "sty_punctuation_count", "sty_emoji_count"]
            )
        self._classes = [str(c) for c in self._model.classes_]

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def classes_(self) -> List[str]:
        return self._classes

    @property
    def model_type(self) -> str:
        return self._model_type

    def _extract_features(self, text: str) -> Any:
        from scipy.sparse import csr_matrix, hstack

        clean = normalize_arabic_text(text)
        raw_str = text if text else ""
        clean_str = clean if clean else ""
        X_tfidf = self._vectorizer.transform([clean])
        lex_vec, _ = compute_lexicon_features(clean_str, self._lexicon)
        X_lex = csr_matrix(lex_vec.reshape(1, -1))
        arr = np.array(
            [[
                float(len(clean_str)),
                float(len(clean_str.split())),
                float(len(self._PUNCT_RE.findall(raw_str))),
                float(len(self._EMOJI_RE.findall(raw_str))),
            ]],
            dtype=np.float32,
        )
        X_sty = csr_matrix(self._scaler.transform(arr))
        return hstack([X_tfidf, X_lex, X_sty], format="csr")

    def predict(self, text: str) -> str:
        X = self._extract_features(text)
        return str(self._model.predict(X)[0])

    def predict_proba(self, text: str) -> Dict[str, float]:
        X = self._extract_features(text)
        probs = self._model.predict_proba(X)[0]
        return {cls: round(float(p), 4) for cls, p in zip(self._classes, probs)}

    def predict_with_details(self, text: str) -> Dict[str, Any]:
        X = self._extract_features(text)
        pred = str(self._model.predict(X)[0])
        probs_arr = self._model.predict_proba(X)[0]
        probs = {cls: round(float(p), 4) for cls, p in zip(self._classes, probs_arr)}
        confidence = round(float(np.max(probs_arr)), 4)
        uncertain = confidence < 0.5
        return {
            "text": text,
            "emotion": pred,
            "confidence": confidence,
            "uncertain": uncertain,
            "probabilities": probs,
            "top_features": [],
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict_with_details(t) for t in texts]


class ClassicalWordCharPredictor(BasePredictor):
    """Upgraded CPU-fast classical predictor using Word (1,2) + Char_wb (2,5) TF-IDF + ComplementNB."""

    def __init__(
        self,
        model_path: str = "models/complement_nb_wordchar.pkl",
        vectorizer_path: str = "models/tfidf_wordchar_vectorizer.pkl",
    ) -> None:
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self._model: Optional[Any] = None
        self._vectorizer: Optional[Any] = None
        self._classes: List[str] = []
        self._load()

    def _load(self) -> None:
        if not (os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path)):
            return
        with open(self.model_path, "rb") as f:
            self._model = pickle.load(f)
        with open(self.vectorizer_path, "rb") as f:
            self._vectorizer = pickle.load(f)
        self._classes = [str(c) for c in self._model.classes_]

    @property
    def available(self) -> bool:
        return self._model is not None and self._vectorizer is not None and len(self._classes) > 0

    @property
    def classes_(self) -> List[str]:
        return self._classes

    @property
    def model_type(self) -> str:
        return "classical_v2"

    def predict(self, text: str) -> str:
        clean = normalize_arabic_text(str(text)) if text else ""
        X = self._vectorizer.transform([clean])
        return str(self._model.predict(X)[0])

    def predict_proba(self, text: str) -> Dict[str, float]:
        clean = normalize_arabic_text(str(text)) if text else ""
        X = self._vectorizer.transform([clean])
        probs = self._model.predict_proba(X)[0]
        return {cls: round(float(p), 4) for cls, p in zip(self._classes, probs)}

    def predict_with_details(self, text: str) -> Dict[str, Any]:
        clean = normalize_arabic_text(str(text)) if text else ""
        X = self._vectorizer.transform([clean])
        pred = str(self._model.predict(X)[0])
        probs_arr = self._model.predict_proba(X)[0]
        probs = {cls: round(float(p), 4) for cls, p in zip(self._classes, probs_arr)}
        confidence = round(float(np.max(probs_arr)), 4)
        return {
            "text": text,
            "emotion": pred,
            "confidence": confidence,
            "uncertain": confidence < 0.5,
            "probabilities": probs,
            "top_features": [],
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict_with_details(t) for t in texts]

class TransformerPredictor(BasePredictor):
    """Loads a fine-tuned HF transformer checkpoint (DziriBERT / MARBERTv2 / AraBERTv2)."""

    def __init__(self, model_dir: str = DZIRIBERT_BEST_DIR, max_length: int = 128) -> None:
        self.model_dir = model_dir
        self.max_length = max_length
        self._model: Optional[Any] = None
        self._tokenizer: Optional[Any] = None
        self._classes: List[str] = []
        self._load()

    def _load(self) -> None:
        if not os.path.isdir(self.model_dir):
            return
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self._model.eval()
            id2label = self._model.config.id2label or {}
            self._classes = [str(id2label[i]) for i in range(len(id2label))]
        except Exception:  # pragma: no cover - checkpoint may be missing
            self._model = None
            self._tokenizer = None
            self._classes = []

    @property
    def available(self) -> bool:
        return self._model is not None and self._tokenizer is not None and len(self._classes) > 0

    @property
    def classes_(self) -> List[str]:
        return self._classes

    @property
    def model_type(self) -> str:
        return "transformer"

    def _predict_proba_raw(self, text: str) -> Optional[np.ndarray]:
        if not self.available:
            return None
        import torch

        inputs = self._tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self._model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().ravel()
        return probs

    def predict(self, text: str) -> str:
        probs = self._predict_proba_raw(text)
        if probs is None:
            raise RuntimeError("Transformer model is not available.")
        return str(self._classes[int(probs.argmax())])

    def predict_proba(self, text: str) -> Dict[str, float]:
        probs = self._predict_proba_raw(text)
        if probs is None:
            raise RuntimeError("Transformer model is not available.")
        return {cls: round(float(p), 4) for cls, p in zip(self._classes, probs)}

    def predict_with_details(self, text: str) -> Dict[str, Any]:
        probs = self._predict_proba_raw(text)
        if probs is None:
            raise RuntimeError("Transformer model is not available.")
        pred_idx = int(probs.argmax())
        pred = str(self._classes[pred_idx])
        confidence = round(float(probs[pred_idx]), 4)
        uncertain = confidence < 0.5
        return {
            "text": text,
            "emotion": pred,
            "confidence": confidence,
            "uncertain": uncertain,
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(self._classes, probs)},
            "top_features": [],
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict_with_details(t) for t in texts]

class EnsemblePredictor(BasePredictor):
    """Loads three transformer predictors + stacking meta-learner.

    Concatenates the three models' 6-class probability vectors (shape [N, 18])
    and applies the stacking meta-learner (LogisticRegression).
    """

    def __init__(
        self,
        model_dirs: Optional[Sequence[str]] = None,
        meta_path: str = TRANSFORMER_STACKING_META_PATH,
        max_length: int = 128,
    ) -> None:
        self.model_dirs = list(model_dirs or [DZIRIBERT_BEST_DIR, MARBERTV2_BEST_DIR, ARABERTV2_BEST_DIR])
        self.meta_path = meta_path
        self.max_length = max_length
        self._predictors: List[TransformerPredictor] = []
        self._meta: Optional[Any] = None
        self._classes: List[str] = []
        self._load()

    def _load(self) -> None:
        import pickle

        for d in self.model_dirs:
            p = TransformerPredictor(model_dir=d, max_length=self.max_length)
            if p.available:
                self._predictors.append(p)
        if not self._predictors:
            return
        self._classes = self._predictors[0].classes_
        if os.path.exists(self.meta_path):
            with open(self.meta_path, "rb") as f:
                self._meta = pickle.load(f)

    @property
    def available(self) -> bool:
        return len(self._predictors) >= 3 and self._meta is not None

    @property
    def classes_(self) -> List[str]:
        return self._classes

    @property
    def model_type(self) -> str:
        return "ensemble"

    def _concat_probas(self, text: str) -> Optional[np.ndarray]:
        if not self.available:
            return None
        probs_list = [p._predict_proba_raw(text) for p in self._predictors]
        if any(p is None for p in probs_list):
            return None
        return np.concatenate(probs_list).reshape(1, -1)

    def predict(self, text: str) -> str:
        X = self._concat_probas(text)
        if X is None:
            raise RuntimeError("Ensemble model is not available.")
        return str(self._meta.predict(X)[0])

    def predict_proba(self, text: str) -> Dict[str, float]:
        X = self._concat_probas(text)
        if X is None:
            raise RuntimeError("Ensemble model is not available.")
        probs = self._meta.predict_proba(X)[0]
        return {cls: round(float(p), 4) for cls, p in zip(self._classes, probs)}

    def predict_with_details(self, text: str) -> Dict[str, Any]:
        X = self._concat_probas(text)
        if X is None:
            raise RuntimeError("Ensemble model is not available.")
        pred = str(self._meta.predict(X)[0])
        probs_arr = self._meta.predict_proba(X)[0]
        probs = {cls: round(float(p), 4) for cls, p in zip(self._classes, probs_arr)}
        confidence = round(float(np.max(probs_arr)), 4)
        uncertain = confidence < 0.5
        return {
            "text": text,
            "emotion": pred,
            "confidence": confidence,
            "uncertain": uncertain,
            "probabilities": probs,
            "top_features": [],
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict_with_details(t) for t in texts]

def load_predictor(model_type: Optional[str] = None) -> BasePredictor:
    """Factory: returns a predictor based on PREDICTOR_TYPE env var.

    Priority: explicit model_type arg > PREDICTOR_TYPE env var > "transformer"
    Fallback: "sklearn" if the requested transformer checkpoint is missing.
    """
    if model_type is None:
        model_type = os.environ.get("PREDICTOR_TYPE", "transformer")
    model_type = model_type.lower()

    if model_type == "ensemble":
        p = EnsemblePredictor()
        if p.available:
            return p
        # fallback to single transformer
        p = TransformerPredictor()
        if p.available:
            return p
        p = SklearnPredictor(
            model_path="models/stacking_ensemble.pkl",
            model_type="ensemble",
        )
        if p.available:
            return p
        return SklearnPredictor()

    if model_type == "transformer":
        p = TransformerPredictor()
        if p.available:
            return p
        return SklearnPredictor()

    if model_type == "classical_v2":
        p = ClassicalWordCharPredictor()
        if p.available:
            return p
        return SklearnPredictor()

    # sklearn / legacy
    return SklearnPredictor()
