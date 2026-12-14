"""Unit tests for feature engineering modules (DT-39, DT-42, DT-49)."""

import os
import numpy as np
import pandas as pd

from src.features.tfidf_features import build_tfidf, build_word_char_tfidf, load_tfidf_vectorizer
from src.features.lexicon_features import (
    LEXICON_EMOTIONS,
    buckwalter_to_arabic,
    compute_lexicon_features,
    extract_lexicon_matrix,
)
from src.features.build_features import compute_stylistic_features


def test_tfidf_fits_on_train_only(tmp_path):
    train = ["فرحان بزاف اليوم", "حزين جدا من هذا", "فرحان والجو جميل"]
    val = ["كلمة جديدة غير موجودة فرحان"]
    test = ["حزين جدا"]
    vec_path = os.path.join(tmp_path, "vec.pkl")

    vec, X_tr, X_val, X_te = build_tfidf(
        train, val, test, max_features=100, min_df=1, save_path=vec_path
    )
    assert X_tr.shape[0] == 3
    assert X_val.shape == (1, X_tr.shape[1])
    assert X_te.shape == (1, X_tr.shape[1])
    assert "كلمة" not in vec.vocabulary_
    loaded = load_tfidf_vectorizer(vec_path)
    assert loaded.vocabulary_ == vec.vocabulary_


def test_buckwalter_to_arabic():
    assert buckwalter_to_arabic("fariH") == "فرح"
    assert buckwalter_to_arabic("Haziyn") == "حزين"


def test_lexicon_features_vector_and_coverage():
    lexicon = {
        "فرح": np.array([0.8, 0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.1], dtype=np.float32),
        "حزن": np.array([0.0, 0.9, 0.1, 0.0, 0.0, 0.0, 0.85, 0.0], dtype=np.float32),
    }
    vec, cov = compute_lexicon_features("فرح اليوم", lexicon)
    assert vec.shape == (len(LEXICON_EMOTIONS),)
    assert np.isclose(cov, 0.5)
    assert np.isclose(vec[5], 0.9)

    vec_empty, cov_empty = compute_lexicon_features("", lexicon)
    assert np.all(vec_empty == 0.0)
    assert cov_empty == 0.0

    mat, mean_cov = extract_lexicon_matrix(["فرح اليوم", "حزن"], lexicon)
    assert mat.shape == (2, 8)
    assert np.isclose(mean_cov, 0.75)


def test_stylistic_features_shape():
    df = pd.DataFrame({
        "text_raw": ["السلام عليكم!! 😊", "مرحبا"],
        "text_clean": ["السلام عليكم", "مرحبا"],
    })
    sty = compute_stylistic_features(df)
    assert sty.shape == (2, 4)
    assert sty[0, 2] == 2.0  # two '!'
    assert sty[0, 3] == 1.0  # one emoji


def test_word_char_tfidf_shape(tmp_path):
    train = ["راني فرحان بزاف", "حزين جدا اليوم", "خايف من الامتحان", "فرحان والجو جميل"]
    val = ["راني فرحان"]
    test = ["حزين بزاف"]
    vec_path = os.path.join(tmp_path, "wc_vec.pkl")
    union, X_tr, X_val, X_te = build_word_char_tfidf(
        train, val, test, word_max_features=100, char_max_features=200, save_path=vec_path
    )
    assert X_tr.shape[0] == 4
    assert X_val.shape == (1, X_tr.shape[1])
    assert X_te.shape == (1, X_tr.shape[1])
    assert os.path.exists(vec_path)
