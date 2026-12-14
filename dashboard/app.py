"""Streamlit dashboard for Arabic Emotion Detection (DT-19, DT-22, DT-43, Phase 7).

Tabs:
1. Predict  — single Darija text, class probabilities, confidence bar.
2. Batch    — pasted lines or CSV upload, emotion distribution, downloadable results.
3. Model    — headline metrics, model comparison (old vs new), confusion matrix.

Usage
-----
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import altair as alt
import pandas as pd
import streamlit as st

from src.serving.predictor import (
    BasePredictor,
    ClassicalWordCharPredictor,
    EnsemblePredictor,
    SklearnPredictor,
    TransformerPredictor,
    load_predictor,
)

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
COMPARISON_MD = os.path.join(ROOT, "docs/reports/model_upgrade_comparison.md")
DZIRIBERT_RESULTS_MD = os.path.join(ROOT, "docs/reports/dziribert_results.md")

MODEL_CHOICES = [
    "Transformer Ensemble (3 models — 76.4% Acc)",
    "Transformer (DziriBERT — 71.9% Acc)",
    "Classical Upgraded (Word+Char ComplementNB — 62.6% Acc)",
    "Legacy (Logistic Regression — 53.6% Acc)",
]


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


@st.cache_resource
def get_predictor_cached(model_type: str) -> Tuple[BasePredictor, str]:
    """Cached predictor loader keyed by model type."""
    try:
        predictor = load_predictor(model_type)
        label = predictor.model_type
        return predictor, label
    except Exception as exc:  # pragma: no cover - defensive
        st.warning(f"Could not load {model_type} predictor ({exc}). Falling back to sklearn.")
        predictor = load_predictor("sklearn")
        return predictor, predictor.model_type


def load_comparison_table() -> str:
    if os.path.exists(COMPARISON_MD):
        with open(COMPARISON_MD, "r", encoding="utf-8") as f:
            return f.read()
    return "# Comparison table not found.\n"


def load_dziribert_results() -> str:
    if os.path.exists(DZIRIBERT_RESULTS_MD):
        with open(DZIRIBERT_RESULTS_MD, "r", encoding="utf-8") as f:
            return f.read()
    return "# DziriBERT results not found.\n"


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
      .warning-banner {background: #fff3cd; color: #856404; padding: 0.75rem 1rem; border-radius: 6px; margin-bottom: 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- Sidebar model selector
st.sidebar.header("Model")
model_choice = st.sidebar.radio(
    "Inference model",
    MODEL_CHOICES,
    index=0,
    help="Compare inference behavior live across models.",
)

choice_to_type = {
    "Transformer Ensemble (3 models — 76.4% Acc)": "ensemble",
    "Transformer (DziriBERT — 71.9% Acc)": "transformer",
    "Classical Upgraded (Word+Char ComplementNB — 62.6% Acc)": "classical_v2",
    "Legacy (Logistic Regression — 53.6% Acc)": "sklearn",
}
model_type = choice_to_type[model_choice]

predictor, model_label = get_predictor_cached(model_type)

if not predictor.available:
    st.markdown(
        '<div class="warning-banner">⚠️ Transformer checkpoint not found — running in legacy '
        "(sklearn) mode. Train the transformer checkpoint first to use transformer models.</div>",
        unsafe_allow_html=True,
    )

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
        probs = res["probabilities"]
        probs_df = pd.DataFrame({"emotion": list(probs), "p": list(probs.values())})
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
        with right:
            st.markdown("#### Probability by emotion")
            st.altair_chart(bar_chart(probs_df, "p", ".0%", None), use_container_width=True)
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
        numeric_cols = ["val_macro_f1", "macro_f1", "accuracy"]
        for c in numeric_cols:
            log[c] = pd.to_numeric(log[c], errors="coerce")
        best = log.loc[log["macro_f1"].idxmax()]
        baseline = log[log["model"].str.contains("Baseline", case=False)]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best model (by test Macro F1)", best["model"].replace("_", " "))
        m2.metric("Test macro F1", f"{best['macro_f1']:.3f}")
        m3.metric("Test accuracy", f"{best['accuracy']:.1%}")
        if not baseline.empty:
            m4.metric("Majority baseline accuracy", f"{baseline.iloc[0]['accuracy']:.0%}")

        left, right = st.columns([1, 1.3], gap="large")
        with left:
            st.markdown("#### F1 by emotion (best model)")
            per_class_raw = best["per_class_f1"]
            try:
                per_class = json.loads(per_class_raw) if isinstance(per_class_raw, str) else per_class_raw
            except Exception:
                per_class = {}
            pc = pd.DataFrame({"emotion": list(per_class), "f1": list(per_class.values())})
            st.altair_chart(bar_chart(pc, "f1", ".3f", "F1"), use_container_width=True)
        with right:
            st.markdown("#### All experiments (sorted by test Macro F1)")
            st.dataframe(
                log[["exp_id", "model", "features", "val_macro_f1", "macro_f1", "accuracy"]]
                .sort_values("macro_f1", ascending=False)
                .rename(columns={
                    "exp_id": "ID", "model": "Model", "features": "Features",
                    "val_macro_f1": "Val F1", "macro_f1": "Test F1", "accuracy": "Test acc.",
                }),
                hide_index=True, use_container_width=True,
            )

    st.markdown("---")
    st.markdown("## Visual Progression & Confusion Matrix")
    c_img1, c_img2 = st.columns(2, gap="large")
    with c_img1:
        comp_png = os.path.join(FIG_DIR, "model_comparison.png")
        if os.path.exists(comp_png):
            st.image(comp_png, caption="Model Progression (Classical Word+Char vs Transformers vs Regularized Stacking)")
    with c_img2:
        cm_png = os.path.join(FIG_DIR, "confusion_matrix_best.png")
        if os.path.exists(cm_png):
            st.image(cm_png, caption="Normalized Confusion Matrix — Regularized Stacking Ensemble (76.4% Acc)")

    st.markdown("---")
    st.markdown("## Model Comparison Report")
    st.markdown(load_comparison_table())

    st.markdown("---")
    st.markdown("## DziriBERT Results")
    st.markdown(load_dziribert_results())
