# 🧠 Arabic Emotion Detection Pipeline (Algerian Darija)

> **End-to-end, gate-driven Data Mining & NLP pipeline** for emotion classification in Algerian Darija social-media text — from automated ingestion and a 14-rule Data Contract to classical ML, fine-tuned Arabic Transformers (**DziriBERT**, **MARBERTv2**, **AraBERTv2**), a **76.43% accuracy** regularized stacking ensemble, a **FastAPI** REST service, and an interactive **Streamlit** dashboard.

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39.0-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Pytest-63%20passed-10B981?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📋 Table of Contents

- [1. Project Overview & Research Question](#-1-project-overview--research-question)
- [2. End-to-End Methodology & Quality Gates](#-2-end-to-end-methodology--quality-gates)
- [3. Datasets & Critical Data Quality Discovery](#-3-datasets--critical-data-quality-discovery)
- [4. System Architecture](#-4-system-architecture)
- [5. Modeling Progression & Verified Results](#-5-modeling-progression--verified-results)
- [6. Guide d'Utilisation & Manuel de Test (Pour l'Enseignant(e))](#-6-guide-dutilisation--manuel-de-test-pour-lenseignante)
  - [6.1 Installation Rapide](#61-installation-rapide)
  - [6.2 Tester le Dashboard Interactif (Streamlit)](#62-tester-le-dashboard-interactif-streamlit)
  - [6.3 Tester l'API REST (FastAPI & Swagger)](#63-tester-lapi-rest-fastapi--swagger)
  - [6.4 Reproduire le Pipeline & Lancer les Tests](#64-reproduire-le-pipeline--lancer-les-tests)
  - [6.5 Déploiement Docker](#65-déploiement-docker)
- [7. Complete Repository Map](#-7-complete-repository-map)
- [8. Team & Academic Deliverables](#-8-team--academic-deliverables)

---

## 🔬 1. Project Overview & Research Question

> *Can we build a reproducible data mining pipeline that automatically classifies emotions in Algerian Darija social-media text across the 6 Ekman categories, and identify which emotions are reliably detectable versus linguistically ambiguous?*

### Why Algerian Darija Is Challenging
- **No standardized orthography:** Social-media users write the same word with multiple spellings or elongated letters (e.g., `فرحاااان` vs `فرحان`).
- **Code-switching & Arabizi:** Comments mix Arabic script, French borrowings, and Latinized Arabic (`3`, `7`, `9`).
- **Resource scarcity:** Standard Arabic (MSA) lexicons and models underperform on North African dialectal text.

For the full theoretical decomposition, see [`docs/methodology/methodology.md`](docs/methodology/methodology.md).

---

## 🧪 2. End-to-End Methodology & Quality Gates

The project follows **CRISP-DM** with formal **Quality Gates (G2 → G7)** — no downstream stage proceeds until its gate report is verified and signed off:

```mermaid
flowchart LR
    G1["1. Problem Definition"] --> G2["2. Ingestion & Gate G2 (Data Quality)"]
    G2 --> G3["3. Cleaning, Split & Gate G3 (Reproducibility)"]
    G3 --> G4["4. Feature Engineering (TF-IDF + ArSEL)"]
    G4 --> G5["5. Modeling & Gate G5 (Mining Results)"]
    G5 --> G6["6. API, Dashboard & Gate G6 (Product Readiness)"]
    G6 --> G7["7. Clean-Clone Gate G7 (Final Verification)"]

    classDef stepStyle fill:#F8FAFC,stroke:#64748B,stroke-width:1.5px,color:#0F172A;
    classDef gateStyle fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A,font-weight:bold;
    class G1,G4 stepStyle;
    class G2,G3,G5,G6,G7 gateStyle;
```

| Gate | Scope | Outcome | Report |
|---|---|---|---|
| **G2** | 10-dimension Data Quality Audit & 50-sample human spot check | ✅ **PASS** | [`docs/reports/data_quality_report.md`](docs/reports/data_quality_report.md) |
| **G3** | Deterministic `run_pipeline.py` & feature pipeline reproducibility | ✅ **PASS** | [`docs/reports/reproducibility_gate_g3.md`](docs/reports/reproducibility_gate_g3.md) |
| **G5** | Classical ML comparison, confusion analysis & explainability | ✅ **PASS** | [`docs/reports/mining_results_gate_g5.md`](docs/reports/mining_results_gate_g5.md) |
| **G6** | `EmotionPredictor`, FastAPI, Streamlit & Docker readiness | ✅ **PASS** | [`docs/reports/product_readiness_gate_g6.md`](docs/reports/product_readiness_gate_g6.md) |
| **G7** | Final clean-clone & CI verification | ✅ **PASS** | [`docs/reports/reproducibility_gate_g7.md`](docs/reports/reproducibility_gate_g7.md) |

---

## 📊 3. Datasets & Critical Data Quality Discovery

| Dataset | Role | Size | Source |
|---|---|---|---|
| **Dz-Emotion** | **Primary** (Algerian Darija, 6 Ekman classes) | 6,000 raw → **2,800 unique** | [HuggingFace Hub](https://huggingface.co/datasets/Houdna-khilouf/Dz-Emotion) |
| **ArSEL Lexicon** | **Supplementary** (MSA/dialectal emotion scores) | 186 consolidated lemmas (GitHub sample) | [GitHub — Husseinjd/ArSEL](https://github.com/Husseinjd/ArSEL) |
| **SemEval-2018 Task 1 (E-c Arabic)** | **Secondary** (cross-dialect generalization) | 1,518 test tweets (**798** single-label Ekman) | [HuggingFace / CodaLab](https://huggingface.co/datasets/SemEvalWorkshop/sem_eval_2018_task_1) |

### Key Data Quality Finding (Gate G2)
- During validation against our **14-rule Data Contract** (`VR-001` to `VR-042` in [`src/validation/contract.py`](src/validation/contract.py)), we discovered **3,199 exact `(Text, Label)` duplicates (53.32%)** and **1 null record** in the 6,000-row raw dataset.
- Removing those duplicates prevented severe train/test leakage and yielded **2,800 clean, near-balanced records** (444–481 per class, max/min ratio **1.08:1**), split deterministically (`random_state=42`) into **Train (1,960)** / **Val (420)** / **Test (420)**.

---

## 🏗 4. System Architecture

```mermaid
flowchart TD
    subgraph SOURCES["1. External Data Sources"]
        HF["Dz-Emotion (HuggingFace Hub)"]
        ARSEL["ArSEL Lexicon (GitHub)"]
        SEMEVAL["SemEval-2018 Arabic (Cross-Dialect)"]
    end

    subgraph OFFLINE["2. Reproducible Data & Mining Pipeline"]
        INGEST["Ingestion (src/ingestion/download.py)"]
        CONTRACT["14-Rule Data Contract (src/validation/contract.py)"]
        CLEAN["Arabic Cleaner & 70/15/15 Split (src/preprocessing/)"]
        FE["Features: Word+Char TF-IDF, ArSEL, Stylistic (src/features/)"]
        CLASSICAL["Classical ML & Word+Char ComplementNB (src/mining/train*.py)"]
        TRANS["Fine-Tuned Transformers: DziriBERT, MARBERTv2, AraBERTv2"]
        STACK["Regularized Stacking Meta-Learner C=0.03 (18-dim OOF)"]
        EVAL["Evaluation, Confusion Matrix & Explainability (src/evaluation/)"]

        INGEST --> CONTRACT --> CLEAN --> FE --> CLASSICAL --> EVAL
        CLEAN --> TRANS --> STACK --> EVAL
    end

    subgraph SERVING["3. Serving & User Applications"]
        REG[("Model Registry (models/)")]
        UNIFIED["Unified Serving Layer (src/serving/predictor.py)"]
        API["FastAPI Backend (api/main.py): /, /health, /predict, /predict/batch, /analyze"]
        DASH["Streamlit Dashboard (dashboard/app.py): Predict · Batch · Model"]

        EVAL --> REG --> UNIFIED
        UNIFIED --> API
        UNIFIED --> DASH
    end

    HF --> INGEST
    ARSEL --> FE
    SEMEVAL -.-> EVAL
```

---

## 📈 5. Modeling Progression & Verified Results

All models were trained on the same stratified training set (`N = 1,960`) and evaluated on the held-out test set (`N = 420`, `random_state = 42`). Full logs are in [`docs/experiments/experiment_log.csv`](docs/experiments/experiment_log.csv).

| Stage | Exp ID | Model | Features | Val / OOF F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---:|---:|---:|
| **Baseline** | `EXP-001` | `MajorityBaseline` | none | 0.0488 | 17.14% | 0.0488 |
| **Classical** | `EXP-002` | `LogisticRegression (C=5.0)` | Word TF-IDF (1–2g) | 0.5162 | 51.90% | 0.5270 |
| **Classical** | `EXP-003` | `MultinomialNB (alpha=0.5)` | Word TF-IDF (1–2g) | 0.4963 | 54.05% | 0.5392 |
| **Classical** | `EXP-006` | `LogisticRegression_Combined` | Word TF-IDF + ArSEL + Stylistic | 0.5207 | 53.57% | 0.5393 |
| **Classical** | `EXP-007` | `StackingEnsemble (Classical)` | Word TF-IDF + ArSEL + Stylistic | 0.5270 | 54.76% | 0.5482 |
| **Classical v2** | **`EXP-024`** | **`ComplementNB_WordChar (alpha=0.1)`** | **Word (1–2g) + `char_wb` (2–5g) TF-IDF** | **0.6069** | **62.62%** | **0.6200** |
| **Transformer** | `EXP-022` | `AraBERTv2` (`aubmindlab/bert-base-arabertv2`) | Subword `max_length=128`, Focal Loss | 0.6800 | 64.29% | 0.6358 |
| **Transformer** | `EXP-021` | `MARBERTv2` (`UBC-NLP/MARBERTv2`) | Subword `max_length=128`, Focal Loss | 0.7100 | 70.71% | 0.7112 |
| **Transformer** | `EXP-020` | `DziriBERT` (`alger-ia/dziribert`) | Subword `max_length=128`, Focal Loss | 0.7200 | 71.90% | 0.7211 |
| **Ensemble v1** | `EXP-023` | `StackingEnsemble (C=1.0)` | 18-dim OOF probas (3 Transformers) | 0.7500 | 74.00% | 0.7469 |
| **Ensemble v2 (Best)** | **`EXP-025`** | **`StackingEnsemble_Regularized (C=0.03)`** | **18-dim OOF probas (5-fold CV tuned)** | **0.7608** | **76.43%** | **0.7678** |

### Key Scientific Insights
1. **Subword Character N-Grams Boost Classical Darija NLP:** Adding `char_wb (2, 5)` n-grams with `ComplementNB` boosted the CPU-fast classical model by **+7.86 pp accuracy** (`54.76%` → `62.62%`).
2. **Algerian Pretraining + Focal Loss:** Fine-tuning `alger-ia/dziribert` with Focal Loss (`gamma=2.0`) + Label Smoothing (`0.1`) outperformed MSA-oriented `AraBERTv2` by **+8.53 pp Macro F1**.
3. **L2-Regularized Stacking Wins:** Tuning the meta-learner regularization (`C=0.03` via 5-fold OOF-CV) pushed the 3-transformer ensemble to **76.43% Accuracy / 0.7678 Macro F1**.
4. **Reliable vs. Ambiguous Emotions:** `happy` (0.91 F1 in ensemble), `fear` (0.86), and `sadness` (0.84) are reliably detected, whereas `anger` (0.57) and `disgust` (0.65) overlap lexically in Darija (see [`notebooks/05-model-comparison.ipynb`](notebooks/05-model-comparison.ipynb) and [`notebooks/06-error-analysis.ipynb`](notebooks/06-error-analysis.ipynb)).
5. **Cross-Dialect Transfer (`SemEval-2018`):** Evaluating the Dz-Emotion model zero-shot on SemEval-2018 Arabic (`N = 798` single-label Ekman tweets) yielded **31.95% Accuracy / 0.2343 Macro F1**, confirming dialect specificity ([`notebooks/08-cross-dataset.ipynb`](notebooks/08-cross-dataset.ipynb)).

| Model Progression | Confusion Matrix (Best Ensemble) |
|:---:|:---:|
| ![Model Comparison](docs/reports/model_comparison.png) | ![Confusion Matrix](docs/reports/confusion_matrix_best.png) |

---

## 🎓 6. Guide d'Utilisation & Manuel de Test (Pour l'Enseignant(e))

Ce guide permet à l'évaluateur / enseignant(e) d'installer, lancer et tester **tous les modèles**, le **dashboard interactif Streamlit** et l'**API REST FastAPI** en quelques minutes.

### 6.1 Installation Rapide

```powershell
# 1. Cloner le dépôt et entrer dans le dossier
git clone https://github.com/Yahia995/data-mining-project.git
cd data-mining-project

# 2. Créer et activer l'environnement virtuel
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

# 3. Installer les dépendances épinglées
pip install -r requirements.txt
```

> **Note sur les poids des modèles (`models/`):**  
> Le dossier `models/` est ignoré par Git (fichiers > 500 Mo pour les Transformers).  
> - **Modèles classiques (`best_model.pkl`, `complement_nb_wordchar.pkl`, etc.) :** Régénérés en **< 10 secondes** via `python run_pipeline.py` puis `python -m src.mining.train_improved`.  
> - **Modèles Transformers (`dziribert_best`, `marbertv2_best`, `arabertv2_best`) :** Déjà présents localement si vous évaluez sur cette machine, ou régénérables via `python scripts/download_models.py`.

---

### 6.2 Tester le Dashboard Interactif (Streamlit)

Lancez le dashboard dans un terminal :

```powershell
.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501
```

Ouvrez ensuite **http://localhost:8501** dans votre navigateur.

#### Comment tester chaque fonctionnalité :
1. **Sélectionner le modèle (Barre latérale gauche) :**  
   Comparez en direct les 4 niveaux de modèles :
   - `Transformer Ensemble (3 models — 76.4% Acc)` *(recommandé, meilleur score)*
   - `Transformer (DziriBERT — 71.9% Acc)`
   - `Classical Upgraded (Word+Char ComplementNB — 62.6% Acc)` *(ultra-rapide sur CPU)*
   - `Legacy (Logistic Regression — 53.6% Acc)`
2. **Onglet `Predict` — Exemples prêts à tester (copier-coller ou cliquer sur les boutons) :**

   | Émotion cible | Phrase de test en Darija algérien | Comportement attendu |
   |---|---|---|
   | **Happy** | `الحمد لله فرحت بزاف` | Prédit `happy` avec confiance élevée (> 80%) |
   | **Anger** | `حسبي الله ونعم الوكيل فيكم يا الظالمين` | Prédit `anger` |
   | **Fear** | `خفت بزاف ربي يستر` | Prédit `fear` |
   | **Sadness** | `الله يرحمو ربي يصبر اهلو` | Prédit `sadness` |
   | **Disgust** | `قسما بالله راني حاشم في بلاصتهم` | Prédit `disgust` |
   | **Surprise** | `سبحان الله ما كنتش متوقع هذا الخبر` | Prédit `surprise` |

   *(Sous 50% de confiance, l'interface affiche un avertissement « Low confidence ».)*

3. **Onglet `Batch` — Analyse par lot :**
   - Collez plusieurs lignes (ou importez un fichier `.csv` contenant une colonne `text`) et cliquez sur **Analyze** pour obtenir la distribution des émotions et télécharger le CSV de résultats.
4. **Onglet `Model` — Métriques & Rapports :**
   - Consultez le tableau des expériences (`EXP-001` à `EXP-025`), le graphique F1 par émotion, la matrice de confusion du meilleur modèle et les graphiques d'évolution.

---

### 6.3 Tester l'API REST (FastAPI & Swagger)

Lancez le serveur API dans un terminal :

```powershell
# Mode par défaut (DziriBERT) :
.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Ou avec le meilleur modèle Ensemble (76.4% Acc) :
$env:PREDICTOR_TYPE="ensemble"; .venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

> Valeurs possibles pour `PREDICTOR_TYPE` : `ensemble` (76.4%), `transformer` (71.9%), `classical_v2` (62.6%), `sklearn` (53.6%).

#### Interfaces et Endpoints disponibles :
- **Documentation interactive Swagger UI :** **http://127.0.0.1:8000/docs** *(cliquez sur « Try it out » pour tester sans ligne de commande)*
- **Accueil & Santé :** `GET http://127.0.0.1:8000/` · `GET http://127.0.0.1:8000/health`

#### Exemples de requêtes (Windows PowerShell) :

```powershell
# 1. Vérifier l'état de l'API et le modèle chargé
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -Method Get

# 2. Prédire l'émotion d'un texte unique (POST /predict)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"text": "الحمد لله فرحت بزاف"}'

# 3. Analyser un lot de textes (POST /analyze)
Invoke-RestMethod -Uri "http://127.0.0.1:8000/analyze" -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body '{"texts": ["الحمد لله فرحت بزاف", "خفت بزاف ربي يستر", "حسبي الله ونعم الوكيل"]}'
```

*(Vous pouvez également importer un fichier CSV via `POST /predict/batch` directement depuis `/docs`.)*

---

### 6.4 Reproduire le Pipeline & Lancer les Tests

```powershell
# 1. Pipeline complet (Ingestion -> Data Contract -> Nettoyage -> Split -> Features -> Modèles classiques)
.venv\Scripts\python.exe run_pipeline.py

# 2. Modèles améliorés (Word+Char ComplementNB + Ensemble Transformers régularisé C=0.03)
.venv\Scripts\python.exe -m src.mining.train_improved

# 3. Exécuter la suite complète des 63 tests automatisés (Data Contract, Prétraitement, Features, Évaluation, API)
.venv\Scripts\python.exe -m pytest tests/ -v
```

---

### 6.5 Déploiement Docker

```bash
# Construire et démarrer l'API (port 8000) et le Dashboard (port 8501)
docker-compose up --build

# Arrêter les conteneurs
docker-compose down
```

---

## 📁 7. Complete Repository Map

```text
data-mining-project/
├── README.md                          # Project documentation & teacher evaluation guide
├── LICENSE                            # MIT License
├── requirements.txt                   # 21 pinned Python dependencies
├── run_pipeline.py                    # End-to-end data & classical ML orchestrator
├── Dockerfile                         # Container image for API & Dashboard
├── docker-compose.yml                 # Multi-service orchestration (ports 8000 & 8501)
├── .github/workflows/ci.yml           # GitHub Actions CI (ingestion, validation, pipeline, pytest)
│
├── src/                               # Modular Python source code
│   ├── config.py                      # Hyperparameters, seed (42), checkpoint paths
│   ├── ingestion/download.py          # Programmatic HuggingFace Dz-Emotion downloader
│   ├── validation/
│   │   ├── contract.py                # Formal 14-rule DataContract (VR-001 to VR-042)
│   │   └── validate.py                # Standalone CLI & discrete validation checks
│   ├── preprocessing/
│   │   ├── arabic_cleaner.py          # Diacritics, tatweel, Alef/Yeh/Teh, social noise cleaning
│   │   └── split.py                   # Stratified 70/15/15 train/val/test splitter
│   ├── features/
│   │   ├── tfidf_features.py          # Word (1,2) & Word+Char_wb (2,5) TF-IDF builders
│   │   ├── lexicon_features.py        # ArSEL Buckwalter->Arabic converter & 8-dim emotion scorer
│   │   └── build_features.py          # [TF-IDF | ArSEL | Stylistic] matrix builder
│   ├── mining/
│   │   ├── baseline.py                # MajorityBaseline classifier
│   │   ├── train.py                   # Classical ML benchmark & model selection
│   │   ├── train_improved.py          # Word+Char ComplementNB (EXP-024) & Reg. Stacking (EXP-025)
│   │   ├── finetune_transformer.py    # DziriBERT / MARBERTv2 / AraBERTv2 fine-tuning + OOF probas
│   │   ├── losses.py                  # Focal Loss + Label Smoothing
│   │   └── predict.py                 # Legacy EmotionPredictor wrapper
│   ├── evaluation/
│   │   ├── evaluate.py                # Accuracy, Macro-F1, confusion matrices, comparison charts
│   │   └── error_analysis.py          # Global/local feature explanations & error categorization
│   └── serving/
│       └── predictor.py               # Unified BasePredictor (Ensemble, Transformer, ClassicalV2, Sklearn)
│
├── api/                               # FastAPI REST backend
│   ├── main.py                        # Routes: GET /, GET /health, POST /predict, /predict/batch, /analyze
│   └── schemas.py                     # Pydantic v2 validation & Top-3 response schemas
│
├── dashboard/
│   └── app.py                         # Interactive 3-tab Streamlit app (Predict, Batch, Model)
│
├── notebooks/                         # Executed Jupyter notebooks
│   ├── 00-data-inspection.ipynb       # Initial raw inspection
│   ├── 01-data-exploration.ipynb      # 10-question EDA on cleaned corpus
│   ├── 02-data-quality.ipynb          # 10-dimension quality audit
│   ├── 05-model-comparison.ipynb      # Model comparison & confusion matrix analysis
│   ├── 06-error-analysis.ipynb        # Explainability & misclassified sample review
│   └── 08-cross-dataset.ipynb         # Zero-shot evaluation on SemEval-2018 Arabic
│
├── docs/
│   ├── methodology/                   # methodology.md, dataset_evaluation.md, data_contract.md
│   ├── experiments/experiment_log.csv # Audited log of all 19 completed experiments
│   ├── reports/                       # Gate G2–G7 sign-offs, quality report, PNG charts
│   ├── phase1/                        # Phase 1 HTML/CSS academic report templates
│   └── Phase1_Presentation_Academic_Expert.{pptx,pdf} # 10-slide Phase 1 defense deck
│
├── scripts/                           # Helper utilities (download_models, upload_model_to_hf, linear_cli, etc.)
└── tests/                             # 7 test files (63 collected tests covering all modules & API)
```

---

## 👥 8. Team & Academic Deliverables

| Member | GitHub | Primary Responsibilities |
|---|---|---|
| **Yahia Achouri** | [@Yahia995](https://github.com/Yahia995) | Data acquisition, pipeline engineering, transformer fine-tuning, classical ML |
| **Mohamed Bouchoucha** | [@mohamed-bouchoucha](https://github.com/mohamed-bouchoucha) | Data quality & contract, feature engineering, model upgrades, evaluation, API & dashboard |

- **Academic Presentation (10 slides):** [`docs/Phase1_Presentation_Academic_Expert.pdf`](docs/Phase1_Presentation_Academic_Expert.pdf) ([editable PPTX](docs/Phase1_Presentation_Academic_Expert.pptx))
- **License:** [MIT License](LICENSE)
