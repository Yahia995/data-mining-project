# Model Upgrade Comparison & Selection Report (Phases 1–5)

**Dataset:** `dz_emotion_v1_clean_2800` (Train = 1,960 | Val = 420 | Test = 420 | 6 Ekman emotions)  
**Primary Selection Metric:** Test **Macro F1** (random seed = `42` across all experiments)  
**Selected New Deployment Candidate:** **`MARBERTv2`** (`models/marbertv2_best/`, `EXP-011`)

---

## 1. Final Model Comparison Table (Sorted by Test Macro F1 Descending)

| Rank | Exp ID | Model | Phase | Features | Val Macro F1 | Test Accuracy | Test Macro F1 | F1 anger | F1 disgust | F1 fear | F1 happy | F1 sadness | F1 surprise |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **EXP-011** | **MARBERTv2** | Phase 4 | Subword tokens (`max_length=128`) | **0.7544** | **0.7143** | **0.7162** | **0.5584** | **0.5037** | **0.8261** | **0.8592** | **0.7669** | **0.7826** |
| 2 | EXP-007 | StackingEnsemble | Phase 1 | TF-IDF + ArSEL + Stylistic | 0.5270 | 0.5476 | 0.5482 | 0.3885 | 0.3636 | 0.6294 | 0.6423 | 0.5985 | 0.6667 |
| 3 | EXP-010 | LogisticRegression_balanced | Phase 3 | TF-IDF + ArSEL + Stylistic | 0.5288 | 0.5381 | 0.5404 | 0.4052 | 0.3704 | 0.6406 | 0.6087 | 0.5556 | 0.6620 |
| 4 | EXP-006 | LogisticRegression_Combined | Existing | TF-IDF + ArSEL + Stylistic | 0.5207 | 0.5357 | 0.5393 | 0.3974 | 0.3704 | 0.6452 | 0.6043 | 0.5517 | 0.6667 |
| 5 | EXP-009 | OvO_Best | Phase 2 | TF-IDF + ArSEL + Stylistic | 0.4995 | 0.5310 | 0.5362 | 0.3926 | 0.3817 | 0.6667 | 0.5882 | 0.5306 | 0.6571 |
| 6 | EXP-008 | OvR_Best | Phase 2 | TF-IDF + ArSEL + Stylistic | 0.5213 | 0.5333 | 0.5360 | 0.4103 | 0.3731 | 0.6299 | 0.5942 | 0.5278 | 0.6809 |
| 7 | EXP-001 | MajorityBaseline | Existing | None | 0.0488 | 0.1714 | 0.0488 | 0.0000 | 0.0000 | 0.0000 | 0.2927 | 0.0000 | 0.0000 |

---

## 2. Phase-by-Phase Ablation Findings

### Phase 1 — Stacking Ensemble (`EXP-007`)
- **Architecture:** `StackingClassifier` (`stack_method='predict_proba'`, `cv=5`) combining calibrated `LogisticRegression(C=5.0)` on `X_combined`, `MultinomialNB(alpha=0.5)` on `X_tfidf`, and calibrated `LinearSVC(C=1.0)` on `X_tfidf`, with a `LogisticRegression(C=1.0)` meta-learner (`models/stacking_ensemble.pkl`).
- **Result:** Best classical ML model on the held-out test set, improving Test Macro F1 from `0.5393` to **`0.5482`** (`+0.0089`) and Test Accuracy from `53.57%` to **`54.76%`** (`+1.19 pp`), driven by gains on `sadness` (`0.5517 -> 0.5985`) and `happy` (`0.6043 -> 0.6423`).

### Phase 2 — OvR vs OvO Ablation with GridSearchCV (`EXP-008`, `EXP-009`)
- **Grid:** `estimator__C in [0.1, 1.0, 5.0, 10.0]`, `estimator__class_weight in [None, 'balanced']`, `scoring='f1_macro'`, `cv=5`.
- **OvR_Best:** Best params `C=5.0, class_weight=None` (5-fold CV Macro F1 = `0.5332`), Test Accuracy = `0.5333`, Test Macro F1 = `0.5360` (**`-0.0033`** vs `EXP-006`).
- **OvO_Best:** Best params `C=10.0, class_weight='balanced'` (5-fold CV Macro F1 = `0.5247`), Test Accuracy = `0.5310`, Test Macro F1 = `0.5362` (**`-0.0031`** vs `EXP-006`).
- **Conclusion:** Neither One-vs-Rest nor One-vs-One decomposition meaningfully changes Macro F1 compared to plain multinomial `LogisticRegression_Combined` (`0.5393`). Because the 6 classes are nearly balanced and multinomial cross-entropy already optimizes joint class probabilities, multiclass decomposition is not the performance bottleneck.

### Phase 3 — Class Weight Sanity Check (`EXP-010`)
- **Setup:** `LogisticRegression(C=5.0, max_iter=2000, class_weight='balanced')` on `X_train_combined`.
- **Per-Class F1 Comparison vs Unweighted `EXP-006`:**
  - `anger`: `0.3974 -> 0.4052` (`+0.0078`)
  - `disgust`: `0.3704 -> 0.3704` (`+0.0000`)
  - `fear`: `0.6452 -> 0.6406` (`-0.0046`)
  - `happy`: `0.6043 -> 0.6087` (`+0.0044`)
  - `sadness`: `0.5517 -> 0.5556` (`+0.0039`)
  - `surprise`: `0.6667 -> 0.6620` (`-0.0047`)
- **Conclusion:** Class imbalance is minimal (`311–337` training samples per class) and is not what limits `anger`/`disgust` performance; the bottleneck in classical ML is bag-of-words lexical sparsity and Algerian Darija morphological variation.

### Phase 4 — Transformer Fine-Tuning (`EXP-011`)
- **Setup:** `UBC-NLP/MARBERTv2` (`num_labels=6`, `max_length=128`, `epochs=5`, `batch_size=16`, `fp16=True`, `eval_strategy='epoch'`, `load_best_model_at_end=True`, `metric_for_best_model='f1_macro'`). Initial LR sweep `{2e-5, 3e-5, 5e-5}` selected **`lr=5e-5`** (`val_macro_f1` `0.7544`).
- **Accuracy-focused ablation:** A finer LR grid `{3e-5, 4e-5, 5e-5, 6e-5}` combined with **balanced class weights** (computed from the training distribution to boost minority emotions anger/disgust) was also tried (`EXP-012` to `EXP-015`). None beat the non-weighted `lr=5e-5` run — best class-weighted val was `0.7508` (lr=3e-5) vs `0.7544` — confirming class imbalance is not the limiter and that the original `lr=5e-5` non-weighted setup is optimal.
- **Result:** Test Accuracy jumps to **`71.43%`** (`+17.86 pp` over `EXP-006`) and Test Macro F1 jumps to **`0.7162`** (`+0.1769` over `EXP-006`), with substantial gains across every emotion class (`happy` `0.8592`, `fear` `0.8261`, `surprise` `0.7826`, `sadness` `0.7669`, `anger` `0.5584`, `disgust` `0.5037`).

---

## 3. Deployment Selection Recommendation

**Selected Deployment Candidate: `MARBERTv2` (`models/marbertv2_best/`)**

Fine-tuned `UBC-NLP/MARBERTv2` (`EXP-011`) is selected as the new deployment candidate because it achieves a Test Macro F1 of **0.7162** and Test Accuracy of **71.43%**, outperforming the previous `LogisticRegression_Combined` baseline (`0.5393` Macro F1 / `53.57%` accuracy) by **+0.1769 Macro F1** and outperforming the best classical upgrade (`StackingEnsemble`, `0.5482` Macro F1) by **+0.1680 Macro F1**. Crucially, MARBERTv2 delivers large gains on the hardest minority/ambiguous emotions (`anger` `0.3974 -> 0.5584`, `disgust` `0.3704 -> 0.5037`, `fear` `0.6452 -> 0.8261`) by capturing dialectal Arabic subword morphology and contextual semantics that sparse TF-IDF n-grams miss. For resource-constrained CPU-only environments where transformer inference latency or memory footprint is prohibitive, `StackingEnsemble` (`models/stacking_ensemble.pkl`, Test Macro F1 `0.5482`) or `LogisticRegression_balanced` (`models/best_model.pkl`, Test Macro F1 `0.5404`) should be retained as the lightweight classical fallback.
