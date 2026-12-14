"""TF-IDF feature extraction module (DT-39).

Fits TfidfVectorizer strictly on training texts to prevent data leakage,
transforms validation and test sets, and supports saving/loading via pickle.
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Iterable, Optional, Tuple

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

logger = logging.getLogger(__name__)


def build_tfidf(
    train_texts: Iterable[str],
    val_texts: Optional[Iterable[str]] = None,
    test_texts: Optional[Iterable[str]] = None,
    *,
    max_features: int = 10000,
    ngram_range: Tuple[int, int] = (1, 2),
    sublinear_tf: bool = True,
    min_df: int = 2,
    analyzer: str = "word",
    save_path: Optional[str] = "models/tfidf_vectorizer.pkl",
) -> Tuple[TfidfVectorizer, csr_matrix, Optional[csr_matrix], Optional[csr_matrix]]:
    """Fit a TF-IDF vectorizer on training texts only and transform splits.

    Parameters
    ----------
    train_texts : iterable of str
        Cleaned training documents.
    val_texts : iterable of str, optional
        Cleaned validation documents.
    test_texts : iterable of str, optional
        Cleaned test documents.
    max_features : int
        Maximum vocabulary size.
    ngram_range : tuple of (int, int)
        N-gram range for tokenization.
    sublinear_tf : bool
        Apply sublinear TF scaling (1 + log(tf)).
    min_df : int
        Minimum document frequency.
    analyzer : str
        'word', 'char', or 'char_wb'.
    save_path : str, optional
        If provided, saves the fitted vectorizer to disk with pickle.

    Returns
    -------
    tuple
        (vectorizer, X_train, X_val, X_test)
    """
    train_list = [str(t) if t is not None else "" for t in train_texts]

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        analyzer=analyzer,
        token_pattern=r"(?u)\b\w+\b",
    )

    X_train = vectorizer.fit_transform(train_list)
    X_val = (
        vectorizer.transform([str(t) if t is not None else "" for t in val_texts])
        if val_texts is not None
        else None
    )
    X_test = (
        vectorizer.transform([str(t) if t is not None else "" for t in test_texts])
        if test_texts is not None
        else None
    )

    logger.info(
        "TF-IDF fitted on %d train docs | vocab=%d | X_train=%s",
        len(train_list),
        len(vectorizer.vocabulary_),
        X_train.shape,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(vectorizer, f)
        logger.info("Saved TF-IDF vectorizer to %s", save_path)

    return vectorizer, X_train, X_val, X_test


def load_tfidf_vectorizer(path: str = "models/tfidf_vectorizer.pkl") -> TfidfVectorizer:
    """Load a previously saved TfidfVectorizer from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


def build_word_char_tfidf(
    train_texts: Iterable[str],
    val_texts: Optional[Iterable[str]] = None,
    test_texts: Optional[Iterable[str]] = None,
    *,
    word_max_features: int = 12000,
    char_max_features: int = 25000,
    save_path: Optional[str] = "models/tfidf_wordchar_vectorizer.pkl",
) -> Tuple[FeatureUnion, csr_matrix, Optional[csr_matrix], Optional[csr_matrix]]:
    """Fit a Word (1,2) + Char_wb (2,5) TF-IDF FeatureUnion on training texts only."""
    train_list = [str(t) if t is not None else "" for t in train_texts]

    union = FeatureUnion([
        (
            "word",
            TfidfVectorizer(
                max_features=word_max_features,
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=2,
                token_pattern=r"(?u)\b\w+\b",
            ),
        ),
        (
            "char",
            TfidfVectorizer(
                max_features=char_max_features,
                analyzer="char_wb",
                ngram_range=(2, 5),
                sublinear_tf=True,
                min_df=3,
            ),
        ),
    ])

    X_train = union.fit_transform(train_list)
    X_val = (
        union.transform([str(t) if t is not None else "" for t in val_texts])
        if val_texts is not None
        else None
    )
    X_test = (
        union.transform([str(t) if t is not None else "" for t in test_texts])
        if test_texts is not None
        else None
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(union, f)
        logger.info("Saved Word+Char TF-IDF FeatureUnion to %s", save_path)

    return union, X_train, X_val, X_test
