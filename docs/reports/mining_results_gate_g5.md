# Gate G5 — Mining Results Review (DT-57)

**Date:** 2026-12-01  
**Reviewer:** Mohamed Bouchoucha (`@mohamed-bouchoucha`)  
**Decision:** **GO (PASS)** ✅  
**Selected Model for Deployment:** `LogisticRegression_Combined` (`models/best_model.pkl`)

---

## 1. Model Selection & Evaluation Summary (Held-Out Test Set, N = 420)

| Exp ID | Model | Features | Val Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---:|---:|---:|
| EXP-001 | MajorityBaseline | none | 0.0488 | 0.1714 | 0.0488 |
| EXP-002 | LogisticRegression (`C=5.0`) | TF-IDF (1–2g) | 0.5162 | 0.5190 | 0.5270 |
| EXP-003 | MultinomialNB (`alpha=0.5`) | TF-IDF (1–2g) | 0.4963 | **0.5405** | 0.5392 |
| EXP-004 | LinearSVC Calibrated (`C=1.0`) | TF-IDF (1–2g) | 0.5193 | 0.5143 | 0.5153 |
| EXP-005 | RandomForest (`n_estimators=200`) | TF-IDF + ArSEL + Stylistic | 0.4313 | 0.4548 | 0.4601 |
| **EXP-006** | **LogisticRegression_Combined (`C=5.0`)** | **TF-IDF + ArSEL + Stylistic** | **0.5207** | 0.5357 | **0.5393** |

---

## 2. Key Scientific & Explainability Findings

1. **All ML models beat the Majority Baseline** (`0.1714` accuracy / `0.0488` Macro F1) by +28 to +37 percentage points in accuracy.
2. **Most Reliably Detectable Emotions:** `surprise` (F1 `0.6667`), `fear` (F1 `0.6452`), and `happy` (F1 `0.6043`) achieve strong F1 scores in `LogisticRegression_Combined` (`happy` reaches `0.6763` in `MultinomialNB`).
3. **Most Ambiguous Emotions:** `disgust` (`0.3704`) and `anger` (`0.3974`) exhibit substantial lexical overlap with `sadness` (`0.5517`), which directly answers the research question on emotion detectability.
4. **Feature Ablation:** Adding ArSEL lexicon + stylistic features to Logistic Regression improved Test Macro F1 from `0.5270` to `0.5393` (+0.0123), even though ArSEL MSA coverage on Algerian Darija is low (0.32%).
5. **Explainability & Error Analysis:** Global coefficients, Random Forest Gini importances, and local per-prediction feature drivers (`src/evaluation/error_analysis.py`) are documented in `notebooks/06-error-analysis.ipynb` and `docs/reports/error_analysis_samples.csv`.

---

## 3. Gate Criteria Checklist

- [x] All planned models trained and evaluated (`EXP-001` to `EXP-006`)
- [x] Model comparison complete with clear winner (`LogisticRegression_Combined` on Val & Test Macro F1)
- [x] Confusion matrix analysis complete (`notebooks/05-model-comparison.ipynb`)
- [x] Error analysis & model explainability complete (`notebooks/06-error-analysis.ipynb`)
- [x] Experiment log complete (`docs/experiments/experiment_log.csv`)
- [x] Best model's Macro F1 (0.5393) >> majority baseline (0.0488)
- [x] GO decision recorded for application layer (`api/` & `dashboard/`)
