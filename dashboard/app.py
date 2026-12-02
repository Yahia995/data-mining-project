"""Streamlit dashboard for Arabic Emotion Detection (DT-19, DT-22, DT-43).

Provides three tabs:
1. Single Text Prediction (DT-19): interactive Darija input, confidence distribution, top feature drivers.
2. Batch Analysis (DT-43): multi-line / CSV upload with emotion distribution bar chart & downloadable results.
3. Model Evaluation & Insights (DT-22): experiment log comparison, confusion matrix, and error analysis charts.

Usage
-----
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd
import streamlit as st

from src.mining.predict import EmotionPredictor

st.set_page_config(
    page_title="Arabic Emotion Detection — Darija NLP",
    page_icon="🎭",
    layout="wide",
)


@st.cache_resource
def load_predictor() -> EmotionPredictor:
    return EmotionPredictor()


st.title("🎭 Arabic Emotion Detection Pipeline (Algerian Darija)")
st.caption("End-to-end Data Mining & Classical ML System · Model: LogisticRegression_Combined (TF-IDF + ArSEL + Stylistic)")

tab_predict, tab_batch, tab_eval = st.tabs([
    "🔍 Single Prediction",
    "📊 Batch Analysis",
    "📈 Evaluation & Insights",
])

predictor = load_predictor()

with tab_predict:
    st.subheader("Predict Emotion from Arabic / Darija Text")
    sample_texts = [
        "راني فرحان بزاف اليوم الحمد لله",
        "يا ربي واش هذا الظلم كرهت حياتي",
        "راني خايف بزاف من النتائج تاع غدوة",
        "سبحان الله ما كنتش متوقع هذا الخبر",
    ]
    selected_sample = st.selectbox("Quick examples (optional):", ["(Custom input)"] + sample_texts)
    default_txt = "" if selected_sample == "(Custom input)" else selected_sample
    user_text = st.text_area("Enter Arabic / Darija text:", value=default_txt, height=110)

    if st.button("Predict Emotion", type="primary"):
        if not user_text.strip():
            st.warning("Please enter non-empty text.")
        else:
            res = predictor.predict_with_details(user_text)
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("Predicted Emotion", res["emotion"].upper())
                st.metric("Confidence", f"{res['confidence'] * 100:.1f}%")
                st.progress(min(max(float(res["confidence"]), 0.0), 1.0))
                if res.get("uncertain"):
                    st.warning("⚠️ Uncertain prediction (confidence < 50%) — flagged for human review.")
                else:
                    st.success("✅ Confident prediction (confidence ≥ 50%).")
                if res["top_features"]:
                    st.markdown("**Top Feature Drivers:**")
                    for feat in res["top_features"]:
                        st.write(f"- `{feat['feature']}` ({feat['contribution']:+.3f})")
            with col2:
                prob_df = pd.DataFrame(
                    {"Emotion": list(res["probabilities"].keys()), "Probability": list(res["probabilities"].values())}
                ).set_index("Emotion")
                st.bar_chart(prob_df)

with tab_batch:
    st.subheader("Batch Emotion Distribution Analysis")
    batch_input = st.text_area(
        "Paste multiple texts (one per line, max 100):",
        value="راني فرحان بزاف اليوم\nراني خايف من الامتحان\nوالله عيب عليكم هذا الشي",
        height=150,
    )
    if st.button("Analyze Batch"):
        lines = [ln.strip() for ln in batch_input.splitlines() if ln.strip()][:100]
        if not lines:
            st.warning("Provide at least one non-empty line.")
        else:
            results = predictor.predict_batch(lines)
            out_df = pd.DataFrame([
                {
                    "text": r["text"],
                    "emotion": r["emotion"],
                    "confidence": r["confidence"],
                }
                for r in results
            ])
            dist = out_df["emotion"].value_counts()
            c1, c2 = st.columns([1, 1])
            with c1:
                st.markdown("**Emotion Distribution**")
                st.bar_chart(dist)
            with c2:
                st.markdown("**Predictions Table**")
                st.dataframe(out_df, use_container_width=True)

with tab_eval:
    st.subheader("Model Comparison & Error Analysis")
    exp_path = "docs/experiments/experiment_log.csv"
    if os.path.exists(exp_path):
        st.markdown("**Experiment Log (`docs/experiments/experiment_log.csv`)**")
        st.dataframe(pd.read_csv(exp_path), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("docs/reports/model_comparison.png"):
            st.image("docs/reports/model_comparison.png", caption="Model Comparison (Accuracy vs Macro F1)")
        if os.path.exists("docs/reports/explain_top_features.png"):
            st.image("docs/reports/explain_top_features.png", caption="Top Global Features (Random Forest Gini)")
    with c2:
        if os.path.exists("docs/reports/confusion_matrix_best.png"):
            st.image("docs/reports/confusion_matrix_best.png", caption="Normalized Confusion Matrix — Best Model")
        if os.path.exists("docs/reports/error_categories.png"):
            st.image("docs/reports/error_categories.png", caption="Error Analysis Breakdown")
