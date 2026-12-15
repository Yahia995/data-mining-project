# Arabic Emotion Detection (Algerian Darija)

Classifying Ekman emotions (`anger`, `disgust`, `fear`, `happy`, `sadness`, `surprise`) in Algerian Darija social-media comments, packaged with a reproducible training pipeline, a FastAPI service, and a Streamlit interface.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/Pytest-63%20passed-10B981?logo=pytest&logoColor=white)](tests/)

## Research Question

Can an automated pipeline classify emotions in Algerian Darija social-media text reliably enough to tell which emotions separate cleanly and which ones bleed into each other?

Darija breaks standard Arabic NLP tools for concrete reasons. People elongate words (`فرحاااان`), mix Arabic script with French borrowings, and switch into Latinized Arabizi (`3`, `7`, `9`) mid-sentence. Full problem framing sits in [`docs/methodology/methodology.md`](docs/methodology/methodology.md).

## What Actually Happened to the Data

| Dataset | Role | Raw Rows | Usable Rows | Source |
|---|---|---:|---:|---|
| `Dz-Emotion` | Primary training and evaluation | 6,000 | 2,800 | [HuggingFace Hub](https://huggingface.co/datasets/Houdna-khilouf/Dz-Emotion) |
| `ArSEL` | Lexical emotion features | 200 (sample) | 186 lemmas | [GitHub (Husseinjd/ArSEL)](https://github.com/Husseinjd/ArSEL) |
| `SemEval-2018 Task 1 (E-c Arabic)` | Zero-shot cross-dialect test | 1,518 (test) | 798 single-label | [HuggingFace Hub](https://huggingface.co/datasets/SemEvalWorkshop/sem_eval_2018_task_1) |

The `Dz-Emotion` card advertises 6,000 balanced samples (1,000 per emotion). Running our 14-rule data contract (`VR-001` through `VR-042` in [`src/validation/contract.py`](src/validation/contract.py)) caught **3,199 exact `(Text, Label)` duplicates (53.32%)** plus 1 null text row. Had we split the raw file directly, half the test set would have leaked from training. Deduplication left 2,800 unique rows (444 to 481 per class, max/min ratio 1.08:1), which we split deterministically (`random_state=42`) into 1,960 train, 420 validation, and 420 test rows.

Two caveats we kept visible in the logs:
- The `Husseinjd/ArSEL` repository hosts a 200-line sample rather than the full 32k-lemma lexicon, so token coverage on Darija sits at 0.32%.
- Zero-shot transfer of our Dz-Emotion classifier onto `SemEval-2018` Arabic dropped to 31.95% accuracy (0.2343 Macro F1), showing how much Darija vocabulary diverges from MSA and Levantine/Gulf tweets ([`notebooks/08-cross-dataset.ipynb`](notebooks/08-cross-dataset.ipynb)).

## Pipeline and Quality Gates

We structured the work around CRISP-DM quality gates so downstream modeling never runs on unverified inputs:

```mermaid
flowchart LR
    G1["Problem & Dataset Selection"] --> G2["Gate G2: Data Quality (10 dims)"]
    G2 --> G3["Gate G3: Cleaning, Split & Features"]
    G3 --> G5["Gate G5: Modeling & Error Analysis"]
    G5 --> G6["Gate G6: API, Dashboard & Docker"]
    G6 --> G7["Gate G7: Clean-Clone Verification"]
```

- **Gate G2 (Data Quality):** 10-dimension audit and 50-sample human spot check ([`docs/reports/data_quality_report.md`](docs/reports/data_quality_report.md)).
- **Gate G3 (Reproducibility):** Determinism check on `run_pipeline.py` and feature matrices ([`docs/reports/reproducibility_gate_g3.md`](docs/reports/reproducibility_gate_g3.md)).
- **Gate G5 (Mining Results):** Classical benchmark, confusion matrices, and local/global explanations ([`docs/reports/mining_results_gate_g5.md`](docs/reports/mining_results_gate_g5.md)).
- **Gate G6 (Product Readiness):** Live `EmotionPredictor`, FastAPI, Streamlit, and Docker checks ([`docs/reports/product_readiness_gate_g6.md`](docs/reports/product_readiness_gate_g6.md)).
- **Gate G7 (Final Verification):** Clean-clone reproduction check ([`docs/reports/reproducibility_gate_g7.md`](docs/reports/reproducibility_gate_g7.md)).

## Architecture

```mermaid
flowchart TD
    HF["Dz-Emotion (HuggingFace)"] --> INGEST["src/ingestion/download.py"]
    ARSEL["ArSEL TSV (GitHub)"] --> FE["src/features/build_features.py"]
    INGEST --> VAL["src/validation/contract.py (VR-001..042)"]
    VAL --> CLEAN["src/preprocessing/arabic_cleaner.py + split.py"]
    CLEAN --> FE
    FE --> CLF["src/mining/train.py + train_improved.py"]
    CLEAN --> TR["src/mining/finetune_transformer.py (DziriBERT, MARBERTv2, AraBERTv2)"]
    TR --> META["Regularized LR Meta-Learner (C=0.03, 18-dim OOF)"]
    CLF --> REG[("models/")]
    META --> REG
    REG --> SERVE["src/serving/predictor.py"]
    SERVE --> API["api/main.py (FastAPI)"]
    SERVE --> DASH["dashboard/app.py (Streamlit)"]
```

## Model Progression (Held-Out Test Set, N = 420)

All runs use the same 1,960 / 420 / 420 split (`random_state=42`). Full metrics for all 19 completed experiments live in [`docs/experiments/experiment_log.csv`](docs/experiments/experiment_log.csv).

| Exp | Model | Features | Val / OOF F1 | Test Acc | Test Macro F1 |
|---|---|---|---:|---:|---:|
| `EXP-001` | `MajorityBaseline` | none | 0.0488 | 17.14% | 0.0488 |
| `EXP-002` | `LogisticRegression (C=5.0)` | Word TF-IDF (1-2g) | 0.5162 | 51.90% | 0.5270 |
| `EXP-003` | `MultinomialNB (alpha=0.5)` | Word TF-IDF (1-2g) | 0.4963 | 54.05% | 0.5392 |
| `EXP-006` | `LogisticRegression_Combined` | Word TF-IDF + ArSEL + Stylistic | 0.5207 | 53.57% | 0.5393 |
| `EXP-007` | `StackingEnsemble (Classical)` | Word TF-IDF + ArSEL + Stylistic | 0.5270 | 54.76% | 0.5482 |
| `EXP-024` | `ComplementNB_WordChar (alpha=0.1)` | Word (1-2g) + `char_wb` (2-5g) TF-IDF | 0.6069 | **62.62%** | **0.6200** |
| `EXP-022` | `AraBERTv2` | Subword `max_length=128`, Focal Loss | 0.6800 | 64.29% | 0.6358 |
| `EXP-021` | `MARBERTv2` | Subword `max_length=128`, Focal Loss | 0.7100 | 70.71% | 0.7112 |
| `EXP-020` | `DziriBERT` | Subword `max_length=128`, Focal Loss | 0.7200 | 71.90% | 0.7211 |
| `EXP-023` | `StackingEnsemble (C=1.0)` | 18-dim OOF probas (3 transformers) | 0.7500 | 74.00% | 0.7469 |
| `EXP-025` | `StackingEnsemble_Regularized (C=0.03)` | 18-dim OOF probas (5-fold CV tuned) | **0.7608** | **76.43%** | **0.7678** |

Three findings explain the jump from 54.76% to 76.43%:
1. Adding `char_wb (2, 5)` n-grams with `ComplementNB` handles Darija spelling variation without GPU hardware (+7.86 pp over classical stacking).
2. `alger-ia/dziribert` pretrained on Algerian text beats MSA `AraBERTv2` by +8.53 pp Macro F1 when trained with Focal Loss (`gamma=2.0`) and Label Smoothing (`0.1`).
3. Tightening L2 regularization (`C=0.03`) on the 3-transformer stacking meta-learner stops it from overfitting to single-backbone quirks, lifting Test Macro F1 from 0.7469 to 0.7678. In per-class F1, `happy` (0.91), `fear` (0.86), and `sadness` (0.84) separate well; `anger` (0.57) and `disgust` (0.65) still overlap ([`notebooks/05-model-comparison.ipynb`](notebooks/05-model-comparison.ipynb), [`notebooks/06-error-analysis.ipynb`](notebooks/06-error-analysis.ipynb)).

| Model Progression | Confusion Matrix (Best Ensemble) |
|:---:|:---:|
| ![Model Comparison](docs/reports/model_comparison.png) | ![Confusion Matrix](docs/reports/confusion_matrix_best.png) |

---

## Guide d'Utilisation (Aide pour l'Enseignant(e))

Ce guide permet d'installer le projet, lancer le dashboard et tester chaque modèle ou endpoint API.

### 1. Installation

```powershell
git clone https://github.com/Yahia995/data-mining-project.git
cd data-mining-project

python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Le dossier `models/` n'est pas versionné sur Git (les poids Transformers dépassent 500 Mo). Les modèles classiques (`complement_nb_wordchar.pkl`, `best_model.pkl`, etc.) se régénèrent en moins de 10 secondes via `python run_pipeline.py` puis `python -m src.mining.train_improved`. Pour réentraîner les Transformers depuis zéro, utilisez `python scripts/download_models.py`.

### 2. Tester le Dashboard Streamlit

```powershell
.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501
```

Ouvrez **http://localhost:8501**. Dans la barre latérale gauche, vous pouvez basculer à chaud entre 4 modèles:
- `Transformer Ensemble (3 models — 76.4% Acc)` (modèle par défaut)
- `Transformer (DziriBERT — 71.9% Acc)`
- `Classical Upgraded (Word+Char ComplementNB — 62.6% Acc)` (exécution CPU rapide)
- `Legacy (Logistic Regression — 53.6% Acc)`

Dans l'onglet **Predict**, testez les boutons d'exemples ou collez vos propres phrases:

| Émotion attendue | Phrase en Darija |
|---|---|
| `happy` | `الحمد لله فرحت بزاف` |
| `anger` | `حسبي الله ونعم الوكيل فيكم يا الظالمين` |
| `fear` | `خفت بزاف ربي يستر` |
| `sadness` | `الله يرحمو ربي يصبر اهلو` |
| `disgust` | `قسما بالله راني حاشم في بلاصتهم` |
| `surprise` | `سبحان الله ما كنتش متوقع هذا الخبر` |

Lorsque la confiance passe sous 50%, l'interface affiche un avertissement. L'onglet **Batch** accepte jusqu'à 1 000 lignes (collées ou via un fichier CSV contenant une colonne `text`) et permet d'exporter les prédictions. L'onglet **Model** affiche le journal `experiment_log.csv`, le F1 par classe, et les graphiques comparatifs.

### 3. Tester l'API FastAPI

```powershell
# Par défaut (DziriBERT)
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Ou avec l'Ensemble (76.4% Acc)
$env:PREDICTOR_TYPE="ensemble"; .venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Valeurs acceptées pour `PREDICTOR_TYPE`: `ensemble`, `transformer`, `classical_v2`, `sklearn`.  
La documentation interactive **Swagger UI** est accessible sur **http://127.0.0.1:8000/docs** (bouton *Try it out*).

Exemples depuis PowerShell:

```powershell
# Santé de l'API et modèle actif
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# Prédiction simple (POST /predict)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"text": "الحمد لله فرحت بزاف"}'

# Analyse par lot jusqu'à 100 textes (POST /analyze)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/analyze" -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"texts": ["الحمد لله فرحت بزاف", "خفت بزاف ربي يستر", "حسبي الله ونعم الوكيل"]}'
```

L'endpoint `POST /predict/batch` accepte aussi un fichier CSV avec une colonne `text` (jusqu'à 1 000 lignes) et renvoie un CSV téléchargeable.

### 4. Reproduire le Pipeline et Lancer les Tests

```powershell
# Pipeline complet (téléchargement -> contrat -> nettoyage -> split -> features -> modèles de base)
.venv\Scripts\python.exe run_pipeline.py

# Modèles améliorés (Word+Char ComplementNB + Stacking régularisé C=0.03)
.venv\Scripts\python.exe -m src.mining.train_improved

# Suite complète des 63 tests (contrat, prétraitement, validation, features, évaluation, API)
.venv\Scripts\python.exe -m pytest tests/ -v
```

### 5. Déploiement Docker

```bash
docker-compose up --build   # API sur :8000, Dashboard sur :8501
docker-compose down
```

---

## Repository Structure

```text
data-mining-project/
├── README.md
├── requirements.txt                   # 21 pinned packages
├── run_pipeline.py                    # Data and classical ML orchestrator
├── Dockerfile / docker-compose.yml    # Multi-service container setup
├── .github/workflows/ci.yml           # CI: download, validate, pipeline, pytest
├── src/
│   ├── config.py                      # Seed (42), hyperparameters, model paths
│   ├── ingestion/download.py          # Dz-Emotion HuggingFace downloader
│   ├── validation/{contract,validate}.py # 14-rule DataContract (VR-001..042)
│   ├── preprocessing/{arabic_cleaner,split}.py # Normalization + 70/15/15 stratified split
│   ├── features/{tfidf_features,lexicon_features,build_features}.py
│   ├── mining/{baseline,train,train_improved,finetune_transformer,losses,predict}.py
│   ├── evaluation/{evaluate,error_analysis}.py
│   └── serving/predictor.py           # Ensemble, Transformer, ClassicalV2, Sklearn predictors
├── api/{main,schemas}.py              # FastAPI service
├── dashboard/app.py                   # Streamlit app
├── notebooks/                         # 00-inspection, 01-eda, 02-quality, 05-comparison, 06-errors, 08-cross-dataset
├── docs/
│   ├── methodology/                   # methodology.md, dataset_evaluation.md, data_contract.md
│   ├── experiments/experiment_log.csv # 19 completed experiments
│   └── reports/                       # Gate G2–G7 sign-offs, quality report, figures
├── scripts/                           # build_phase1_package, download_models, upload_model_to_hf, linear_cli
└── tests/                             # 7 test files (63 collected tests)
```

## Team

- **Yahia Achouri** ([@Yahia995](https://github.com/Yahia995)): Data ingestion, pipeline engineering, transformer fine-tuning, classical ML
- **Mohamed Bouchoucha** ([@mohamed-bouchoucha](https://github.com/mohamed-bouchoucha)): Data contract & quality, feature engineering, model upgrades, evaluation, API & dashboard
