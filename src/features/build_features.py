"""Full feature engineering pipeline (DT-49).

Combines TF-IDF, ArSEL lexicon, and stylistic features into deterministic
feature matrices for train, validation, and test splits.

Usage
-----
    python -m src.features.build_features
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import re
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.preprocessing import StandardScaler

from src.features.lexicon_features import (
    LEXICON_EMOTIONS,
    extract_lexicon_matrix,
    load_lexicon,
)
from src.features.tfidf_features import build_tfidf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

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

STYLISTIC_COLS: Tuple[str, ...] = (
    "text_length",
    "word_count",
    "punctuation_count",
    "emoji_count",
)


def compute_stylistic_features(df: pd.DataFrame) -> np.ndarray:
    """Extract 4 stylistic features per document from raw and cleaned text."""
    raw_texts = df["text_raw"].fillna("").astype(str)
    clean_texts = df["text_clean"].fillna("").astype(str)

    text_length = clean_texts.str.len().to_numpy(dtype=np.float32)
    word_count = clean_texts.apply(lambda s: len(s.split())).to_numpy(dtype=np.float32)
    punctuation_count = raw_texts.apply(lambda s: len(_PUNCT_RE.findall(s))).to_numpy(dtype=np.float32)
    emoji_count = raw_texts.apply(lambda s: len(_EMOJI_RE.findall(s))).to_numpy(dtype=np.float32)

    return np.column_stack([text_length, word_count, punctuation_count, emoji_count])


def build_feature_pipeline(
    processed_dir: str = "data/processed",
    output_dir: str = "data/processed/features",
    models_dir: str = "models",
    lexicon_path: str = "data/external/arsel_lexicon.tsv",
    max_features: int = 10000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> Dict[str, object]:
    """Run the full feature pipeline on train/val/test splits and save artifacts."""
    train_df = pd.read_csv(os.path.join(processed_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(processed_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(processed_dir, "test.csv"))

    train_texts = train_df["text_clean"].fillna("").astype(str).tolist()
    val_texts = val_df["text_clean"].fillna("").astype(str).tolist()
    test_texts = test_df["text_clean"].fillna("").astype(str).tolist()

    # 1. TF-IDF features (fit on train only)
    os.makedirs(models_dir, exist_ok=True)
    vectorizer, X_train_tfidf, X_val_tfidf, X_test_tfidf = build_tfidf(
        train_texts,
        val_texts,
        test_texts,
        max_features=max_features,
        ngram_range=ngram_range,
        save_path=os.path.join(models_dir, "tfidf_vectorizer.pkl"),
    )

    # 2. ArSEL lexicon features
    lexicon = load_lexicon(lexicon_path)
    X_train_lex, cov_train = extract_lexicon_matrix(train_texts, lexicon)
    X_val_lex, cov_val = extract_lexicon_matrix(val_texts, lexicon)
    X_test_lex, cov_test = extract_lexicon_matrix(test_texts, lexicon)

    # 3. Stylistic features (standardized on train only)
    X_train_sty_raw = compute_stylistic_features(train_df)
    X_val_sty_raw = compute_stylistic_features(val_df)
    X_test_sty_raw = compute_stylistic_features(test_df)

    scaler = StandardScaler()
    X_train_sty = scaler.fit_transform(X_train_sty_raw)
    X_val_sty = scaler.transform(X_val_sty_raw)
    X_test_sty = scaler.transform(X_test_sty_raw)

    with open(os.path.join(models_dir, "stylistic_scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # 4. Combine [TF-IDF | lexicon | stylistic]
    X_train_comb = hstack([X_train_tfidf, csr_matrix(X_train_lex), csr_matrix(X_train_sty)], format="csr")
    X_val_comb = hstack([X_val_tfidf, csr_matrix(X_val_lex), csr_matrix(X_val_sty)], format="csr")
    X_test_comb = hstack([X_test_tfidf, csr_matrix(X_test_lex), csr_matrix(X_test_sty)], format="csr")

    # 5. Labels
    y_train = train_df["emotion"].astype(str).to_numpy()
    y_val = val_df["emotion"].astype(str).to_numpy()
    y_test = test_df["emotion"].astype(str).to_numpy()

    os.makedirs(output_dir, exist_ok=True)
    save_npz(os.path.join(output_dir, "X_train_tfidf.npz"), X_train_tfidf)
    save_npz(os.path.join(output_dir, "X_val_tfidf.npz"), X_val_tfidf)
    save_npz(os.path.join(output_dir, "X_test_tfidf.npz"), X_test_tfidf)

    save_npz(os.path.join(output_dir, "X_train_combined.npz"), X_train_comb)
    save_npz(os.path.join(output_dir, "X_val_combined.npz"), X_val_comb)
    save_npz(os.path.join(output_dir, "X_test_combined.npz"), X_test_comb)

    np.save(os.path.join(output_dir, "y_train.npy"), y_train)
    np.save(os.path.join(output_dir, "y_val.npy"), y_val)
    np.save(os.path.join(output_dir, "y_test.npy"), y_test)

    tfidf_names = vectorizer.get_feature_names_out().tolist()
    all_feature_names = (
        tfidf_names
        + [f"lex_{e}" for e in LEXICON_EMOTIONS]
        + [f"sty_{c}" for c in STYLISTIC_COLS]
    )
    metadata = {
        "tfidf_dim": int(X_train_tfidf.shape[1]),
        "lexicon_dim": int(X_train_lex.shape[1]),
        "stylistic_dim": int(X_train_sty.shape[1]),
        "combined_dim": int(X_train_comb.shape[1]),
        "train_samples": int(X_train_comb.shape[0]),
        "val_samples": int(X_val_comb.shape[0]),
        "test_samples": int(X_test_comb.shape[0]),
        "lexicon_coverage_train": round(cov_train, 4),
        "lexicon_coverage_val": round(cov_val, 4),
        "lexicon_coverage_test": round(cov_test, 4),
        "feature_names": all_feature_names,
    }
    with open(os.path.join(output_dir, "feature_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    logger.info(
        "Feature pipeline complete | TF-IDF=%s | Combined=%s | ArSEL cov=%.2f%%",
        X_train_tfidf.shape,
        X_train_comb.shape,
        cov_train * 100.0,
    )
    return metadata


if __name__ == "__main__":
    build_feature_pipeline()
