"""Streamlit dashboard for Arabic Emotion Detection (DT-19, DT-22, DT-43).

Tabs:
1. Predict  — single Darija text, class probabilities, top feature drivers.
2. Batch    — pasted lines or CSV upload, emotion distribution, downloadable results.
3. Model    — headline metrics, model comparison, confusion matrix, error analysis.

Usage
-----
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import altair as alt
import pandas as pd
import streamlit as st

from src.mining.predict import EmotionPredictor

EMOTION_COLORS = {
    "happy": "#E9A23B",
    "sadness": "#4C78A8",
    "anger": "#D1495B",
    "fear": "#7B5EA7",
    "disgust": "#5B8C5A",
    "surprise": "#2CA6A4",
}
EXAMPLES = {
    "Happy": "الحمد لله فرحت بزاف",
    "Anger": "حسبي الله ونعم الوكيل فيكم يا الظالمين",
    "Fear": "خفت بزاف ربي يستر",
    "Sadness": "الله يرحمو ربي يصبر اهلو",
    "Disgust": "قسما بالله راني حاشم في بلاصتهم",
    "Surprise": "سبحان الله ما كنتش متوقع هذا الخبر",
}
EXP_PATH = os.path.join(ROOT, "docs/experiments/experiment_log.csv")
FIG_DIR = os.path.join(ROOT, "docs/reports")

TRANSFORMER_MODEL_DIR = os.path.join(ROOT, "models", "marbertv2_best")
TRANSFORMER_MAX_LENGTH = 128


class TransformerEmotionPredictor:
    """Inference wrapper around the fine-tuned MARBERTv2/DarijaBERT checkpoint."""

    def __init__(
        self,
        model_dir: str = TRANSFORMER_MODEL_DIR,
        max_length: int = TRANSFORMER_MAX_LENGTH,
    ) -> None:
        self.model_dir = model_dir
        self.max_length = max_length
        self.model = None
        self.tokenizer = None
        self.classes_: List[str] = []
        self._load()

    def _load(self) -> None:
        try:
            import torch  # noqa: F401  (ensures torch is available)
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if not os.path.isdir(self.model_dir):
                raise FileNotFoundError(f"Transformer model dir not found: {self.model_dir}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.eval()
            id2label = self.model.config.id2label or {}
            self.classes_ = [str(id2label[i]) for i in range(len(id2label))]
        except Exception as exc:  # pragma: no cover - fallback path
            st.warning(
                f"Transformer model could not be loaded ({exc}). "
                "Falling back to the classical Logistic Regression model."
            )
            self.model = None
            self.tokenizer = None
            self.classes_ = []

    @property
    def available(self) -> bool:
        return self.model is not None and self.tokenizer is not None and len(self.classes_) > 0

    def _predict_proba_raw(self, text: str) -> Tuple[Optional[np.ndarray], Optional[str]]:
        if not self.available:
            return None, None
        import numpy as np
        import torch

        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy().ravel()
        return probs, None

    def predict(self, text: str) -> str:
        probs, _ = self._predict_proba_raw(text)
        if probs is None:
            raise RuntimeError("Transformer model is not available.")
        return str(self.classes_[int(probs.argmax())])

    def predict_proba(self, text: str) -> Dict[str, float]:
        probs, _ = self._predict_proba_raw(text)
        if probs is None:
            raise RuntimeError("Transformer model is not available.")
        return {cls: round(float(p), 4) for cls, p in zip(self.classes_, probs)}

    def predict_with_details(self, text: str, top_k: int = 5) -> Dict[str, Any]:
        probs, _ = self._predict_proba_raw(text)
        if probs is None:
            raise RuntimeError("Transformer model is not available.")
        import numpy as np

        pred_idx = int(probs.argmax())
        pred = str(self.classes_[pred_idx])
        confidence = round(float(probs[pred_idx]), 4)
        uncertain = confidence < 0.5
        return {
            "text": text,
            "emotion": pred,
            "confidence": confidence,
            "uncertain": uncertain,
            "probabilities": {
                cls: round(float(p), 4) for cls, p in zip(self.classes_, probs)
            },
            "top_features": [],
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        return [self.predict_with_details(t) for t in texts]


import numpy as np  # noqa: E402  (used in type hints above)


@st.cache_resource
def load_classical_predictor() -> EmotionPredictor:
    return EmotionPredictor()


@st.cache_resource
def load_transformer_predictor() -> TransformerEmotionPredictor:
    return TransformerEmotionPredictor()


def color_scale() -> alt.Scale:
    return alt.Scale(domain=list(EMOTION_COLORS), range=list(EMOTION_COLORS.values()))


def bar_chart(df: pd.DataFrame, value: str, fmt: str, title: str) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3, height=22)
        .encode(
            x=alt.X(f"{value}:Q", title=title, axis=alt.Axis(format=fmt, grid=False)),
            y=alt.Y("emotion:N", sort="-x", title=None),
            color=alt.Color("emotion:N", scale=color_scale(), legend=None),
            tooltip=["emotion", alt.Tooltip(f"{value}:Q", format=fmt)],
        )
        .properties(height=230)
    )


def get_predictor(model_choice: str) -> Tuple[Any, str]:
    """Return the active predictor and a display label."""
    if model_choice.startswith("Transformer"):
        predictor = load_transformer_predictor()
        label = "Transformer (MARBERTv2 / DarijaBERT fine-tuned)"
        if not predictor.available:
            st.warning("Transformer model unavailable; using classical fallback.")
            predictor = load_classical_predictor()
            label = "Classical (Logistic Regression) — fallback"
        return predictor, label
    return load_classical_predictor(), "Classical (Logistic Regression)"


st.set_page_config(page_title="Darija Emotion Detection", layout="wide")
st.markdown(
    """
    <style>
      .block-container {max-width: 1150px; padding-top: 2.2rem;}
      textarea {direction: rtl; text-align: right; font-size: 1.15rem !important;}
      .rtl {direction: rtl; text-align: right;}
      .result {border: 1px solid rgba(128,128,128,.25); border-radius: 10px; padding: 1.1rem 1.3rem;}
      .result .label {font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65;}
      .result .emotion {font-size: 2rem; font-weight: 650; line-height: 1.2; margin: .15rem 0 .4rem;}
      .result .note {font-size: .9rem; opacity: .75;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- Model selector (sidebar)
st.sidebar.header("Model")
model_choice = st.sidebar.radio(
    "Inference model",
    ["Classical (Logistic Regression)", "Transformer (MARBERTv2 fine-tuned)"],
    index=1,
    help="The transformer model is the new deployment candidate (Test Macro F1 0.7162).",
)
predictor, model_label = get_predictor(model_choice)

st.title("Emotion detection in Algerian Darija")
st.caption(
    f"Active model: {model_label} · "
    "trained on 1,960 deduplicated Dz-Emotion comments · six Ekman emotions"
)

tab_predict, tab_batch, tab_eval = st.tabs(["Predict", "Batch", "Model"])

# --------------------------------------------------------------------------- Predict
with tab_predict:
    if "text" not in st.session_state:
        st.session_state.text = EXAMPLES["Happy"]

    st.write("Try an example:")
    cols = st.columns(len(EXAMPLES))
    for col, (name, txt) in zip(cols, EXAMPLES.items()):
        if col.button(name, use_container_width=True):
            st.session_state.text = txt

    text = st.text_area("Text", key="text", height=100, label_visibility="collapsed",
                        placeholder="اكتب جملة بالدارجة…")

    if text.strip():
        res = predictor.predict_with_details(text)
        probs = pd.DataFrame({"emotion": list(res["probabilities"]), "p": list(res["probabilities"].values())})
        left, right = st.columns([1, 1.6], gap="large")
        with left:
            color = EMOTION_COLORS.get(res["emotion"], "#888")
            note = (
                "Low confidence (below 50%): treat this as a guess."
                if res.get("uncertain")
                else "Confidence is above the 50% review threshold."
            )
            st.markdown(
                f"""<div class="result">
                      <div class="label">Predicted emotion</div>
                      <div class="emotion" style="color:{color}">{res['emotion'].capitalize()}</div>
                      <div>{res['confidence'] * 100:.0f}% confidence</div>
                      <div class="note">{note}</div>
                    </div>""",
                unsafe_allow_html=True,
            )
            if res["top_features"]:
                st.markdown("#### What drove it")
                feats = pd.DataFrame(res["top_features"]).rename(
                    columns={"feature": "Feature", "contribution": "Weight"}
                )
                st.dataframe(feats, hide_index=True, use_container_width=True,
                             column_config={"Weight": st.column_config.NumberColumn(format="%+.3f")})
        with right:
            st.markdown("#### Probability by emotion")
            st.altair_chart(bar_chart(probs, "p", ".0%", None), use_container_width=True)
    else:
        st.info("Type a sentence or pick an example.")

# --------------------------------------------------------------------------- Batch
with tab_batch:
    mode = st.radio("Input", ["Paste lines", "Upload CSV"], horizontal=True, label_visibility="collapsed")
    lines: list[str] = []
    if mode == "Paste lines":
        raw = st.text_area(
            "One text per line (up to 1,000)",
            value="\n".join(list(EXAMPLES.values())[:3]),
            height=150,
        )
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()][:1000]
    else:
        up = st.file_uploader("CSV with a `text` column (up to 1,000 rows)", type=["csv"])
        if up is not None:
            try:
                df_in = pd.read_csv(up)
                if "text" not in df_in.columns:
                    st.error("The CSV needs a `text` column.")
                else:
                    lines = [str(t).strip() for t in df_in["text"].fillna("") if str(t).strip()][:1000]
                    st.caption(f"{len(lines)} rows loaded.")
            except Exception as exc:
                st.error(f"Could not read the CSV: {exc}")

    if st.button("Analyze", type="primary", disabled=not lines):
        out = pd.DataFrame(predictor.predict_batch(lines))[["text", "emotion", "confidence", "uncertain"]]
        m1, m2, m3 = st.columns(3)
        m1.metric("Texts", len(out))
        modes = out["emotion"].mode()
        m2.metric("Most common", modes[0].capitalize() if len(modes) == 1 else "Tied")
        m3.metric("Low confidence", f"{out['uncertain'].mean():.0%}")

        left, right = st.columns([1, 1.6], gap="large")
        with left:
            dist = out["emotion"].value_counts().rename_axis("emotion").reset_index(name="n")
            st.markdown("#### Distribution")
            st.altair_chart(bar_chart(dist, "n", "d", "Texts"), use_container_width=True)
        with right:
            st.markdown("#### Predictions")
            st.dataframe(
                out, hide_index=True, use_container_width=True, height=260,
                column_config={"confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)},
            )
            st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")

# --------------------------------------------------------------------------- Model
with tab_eval:
    if os.path.exists(EXP_PATH):
        log = pd.read_csv(EXP_PATH)
        best = log.loc[log["val_macro_f1"].idxmax()]
        baseline = log[log["model"].str.contains("Baseline", case=False)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected model (by val F1)", best["model"].replace("_", " "))
        m2.metric("Test macro F1", f"{best['macro_f1']:.2f}")
        m3.metric("Test accuracy", f"{best['accuracy']:.0%}")
        if not baseline.empty:
            m4.metric("Majority baseline accuracy", f"{baseline.iloc[0]['accuracy']:.0%}")

        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.markdown("#### F1 by emotion (selected model)")
            per_class = json.loads(best["per_class_f1"]) if isinstance(best["per_class_f1"], str) else {}
            pc = pd.DataFrame({"emotion": list(per_class), "f1": list(per_class.values())})
            st.altair_chart(bar_chart(pc, "f1", ".2f", "F1"), use_container_width=True)
        with right:
            st.markdown("#### All experiments")
            st.dataframe(
                log[["exp_id", "model", "features", "val_macro_f1", "macro_f1", "accuracy"]].rename(columns={
                    "exp_id": "ID", "model": "Model", "features": "Features",
                    "val_macro_f1": "Val F1", "macro_f1": "Test F1", "accuracy": "Test acc.",
                }),
                hide_index=True, use_container_width=True,
            )

    figs = [
        ("confusion_matrix_best.png", "Confusion matrix (normalized), selected model"),
        ("model_comparison.png", "Accuracy and macro F1 across models"),
        ("error_categories.png", "Error categories on the test set"),
        ("explain_top_features.png", "Most important features (random forest)"),
    ]
    figs = [(f, c) for f, c in figs if os.path.exists(os.path.join(FIG_DIR, f))]
    for i in range(0, len(figs), 2):
        cols = st.columns(2, gap="large")
        for col, (f, cap) in zip(cols, figs[i:i + 2]):
            col.markdown(f"#### {cap}")
            col.image(os.path.join(FIG_DIR, f))
