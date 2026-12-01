"""ArSEL emotion lexicon feature builder (DT-42).

Downloads and parses the Arabic Sentiment and Emotion Lexicon (ArSEL),
converts Buckwalter lemmas to normalized Arabic script, and computes
8-dimensional emotion/sentiment vectors plus token coverage statistics.
"""

from __future__ import annotations

import csv
import logging
import os
import urllib.request
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from src.preprocessing.arabic_cleaner import normalize_arabic_text

logger = logging.getLogger(__name__)

ARSEL_BASE_URL = "https://raw.githubusercontent.com/Husseinjd/ArSEL/master/Arsel"
ARSEL_FILES = ("ArSEL_a.txt", "ArSEL_n.txt", "ArSEL_r.txt", "ArSEL_v.txt")

LEXICON_EMOTIONS: Tuple[str, ...] = (
    "pos_sentiment",
    "neg_sentiment",
    "anger",
    "disgust",
    "fear",
    "joy",
    "sadness",
    "surprise",
)

# Standard Buckwalter-to-Arabic transliteration table (subset covering SAMA lemmas)
_BUCKWALTER_MAP = {
    "'": "ء",
    "|": "آ",
    ">": "أ",
    "&": "ؤ",
    "<": "إ",
    "}": "ئ",
    "A": "ا",
    "b": "ب",
    "p": "ة",
    "t": "ت",
    "v": "ث",
    "j": "ج",
    "H": "ح",
    "x": "خ",
    "d": "د",
    "*": "ذ",
    "r": "ر",
    "z": "ز",
    "s": "س",
    "$": "ش",
    "S": "ص",
    "D": "ض",
    "T": "ط",
    "Z": "ظ",
    "E": "ع",
    "g": "غ",
    "_": "ـ",
    "f": "ف",
    "q": "ق",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "h": "ه",
    "w": "و",
    "Y": "ى",
    "y": "ي",
    "F": "ً",
    "N": "ٌ",
    "K": "ٍ",
    "a": "َ",
    "u": "ُ",
    "i": "ِ",
    "~": "ّ",
    "o": "ْ",
    "`": "ٰ",
    "{": "ٱ",
}


def buckwalter_to_arabic(text: str) -> str:
    """Convert a Buckwalter transliterated string into normalized Arabic script."""
    arabic = "".join(_BUCKWALTER_MAP.get(ch, ch) for ch in text)
    # Remove any leftover non-Arabic markers like '-' or digits
    arabic = arabic.replace("-", "").replace("ٱ", "ا")
    return normalize_arabic_text(arabic)


def download_arsel_lexicon(
    output_path: str = "data/external/arsel_lexicon.tsv",
    force: bool = False,
) -> str:
    """Download ArSEL POS files from GitHub and write a consolidated TSV."""
    if os.path.exists(output_path) and not force:
        logger.info("ArSEL lexicon already exists at %s", output_path)
        return output_path

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    aggregated: Dict[str, List[np.ndarray]] = {}

    for fname in ARSEL_FILES:
        url = f"{ARSEL_BASE_URL}/{fname}"
        logger.info("Downloading ArSEL shard: %s", url)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            lines = resp.read().decode("utf-8", errors="replace").splitlines()

        reader = csv.DictReader(lines, delimiter=";")
        for row in reader:
            raw_lemma = (row.get("SAMA_Lemma") or "").strip()
            if not raw_lemma:
                continue
            arabic_lemma = buckwalter_to_arabic(raw_lemma)
            if not arabic_lemma:
                continue
            try:
                vec = np.array(
                    [
                        float(row.get("Pos_Sentiment_score", 0.0) or 0.0),
                        float(row.get("Neg_Sentiment_Score", 0.0) or 0.0),
                        float(row.get("ANGER", 0.0) or 0.0),
                        float(row.get("DISGUST", 0.0) or 0.0),
                        float(row.get("FEAR", 0.0) or 0.0),
                        float(row.get("JOY", 0.0) or 0.0),
                        float(row.get("SADNESS", 0.0) or 0.0),
                        float(row.get("SURPRISE", 0.0) or 0.0),
                    ],
                    dtype=np.float32,
                )
            except ValueError:
                continue
            aggregated.setdefault(arabic_lemma, []).append(vec)

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["lemma", *LEXICON_EMOTIONS])
        for lemma, vecs in sorted(aggregated.items()):
            mean_vec = np.mean(vecs, axis=0)
            writer.writerow([lemma, *[f"{v:.6f}" for v in mean_vec]])

    logger.info("Saved consolidated ArSEL lexicon (%d lemmas) to %s", len(aggregated), output_path)
    return output_path


def load_lexicon(path: str = "data/external/arsel_lexicon.tsv") -> Dict[str, np.ndarray]:
    """Load the consolidated ArSEL TSV into a dict mapping lemma -> 8-dim vector."""
    if not os.path.exists(path):
        download_arsel_lexicon(path)

    lexicon: Dict[str, np.ndarray] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            lemma = (row.get("lemma") or "").strip()
            if not lemma:
                continue
            vec = np.array([float(row[col]) for col in LEXICON_EMOTIONS], dtype=np.float32)
            lexicon[lemma] = vec

    logger.info("Loaded %d entries from ArSEL lexicon (%s)", len(lexicon), path)
    return lexicon


def compute_lexicon_features(
    text: str, lexicon: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, float]:
    """Compute mean 8-dim ArSEL score vector and token coverage for a single text."""
    tokens = normalize_arabic_text(str(text)).split()
    if not tokens:
        return np.zeros(len(LEXICON_EMOTIONS), dtype=np.float32), 0.0

    matched_vecs = [lexicon[tok] for tok in tokens if tok in lexicon]
    coverage = len(matched_vecs) / len(tokens)
    if not matched_vecs:
        return np.zeros(len(LEXICON_EMOTIONS), dtype=np.float32), 0.0

    mean_vec = np.mean(matched_vecs, axis=0).astype(np.float32)
    return mean_vec, coverage


def extract_lexicon_matrix(
    texts: Iterable[str], lexicon: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, float]:
    """Compute (N, 8) lexicon feature matrix and mean token coverage across texts."""
    rows: List[np.ndarray] = []
    coverages: List[float] = []
    for text in texts:
        vec, cov = compute_lexicon_features(text, lexicon)
        rows.append(vec)
        coverages.append(cov)

    matrix = np.vstack(rows) if rows else np.zeros((0, len(LEXICON_EMOTIONS)), dtype=np.float32)
    mean_coverage = float(np.mean(coverages)) if coverages else 0.0
    if mean_coverage < 0.30:
        logger.warning(
            "ArSEL lexicon coverage on dataset is %.2f%% (<30%%) — expected limitation for Algerian Darija vs MSA lexicon.",
            mean_coverage * 100.0,
        )
    else:
        logger.info("ArSEL lexicon coverage: %.2f%%", mean_coverage * 100.0)
    return matrix, mean_coverage
