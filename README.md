# Customer Feedback Sentiment Analysis

> Classify women's e-commerce clothing reviews as **positive**, **neutral**, or **negative** using classical NLP techniques and machine learning — built as an academic NLP project.

**Status:** Phase 7 of 7 complete — interactive Streamlit sentiment dashboard
Phase 8 (in progress): controlled model-improvement experiments, see [docs/MODEL_IMPROVEMENT.md](docs/MODEL_IMPROVEMENT.md)

---

## Project Overview

E-commerce product reviews often combine praise and criticism in short, informal text, and star-rating distributions are heavily skewed toward positive scores. This project builds an end-to-end, leak-free classical NLP pipeline to classify customer review text into three sentiment classes (`negative`, `neutral`, `positive`), compare lexicon heuristics against supervised classifiers, and surface predictions and diagnostics in a multi-page Streamlit dashboard.

---

## Dataset Summary

- **Source:** Women's Clothing E-Commerce Reviews (Kaggle; see [docs/DATASET.md](docs/DATASET.md) for download instructions)
- **Size:** **22,634** cleaned reviews (from 23,486 raw rows after removing blank texts and text duplicates), split deterministically (`80/20`, stratified, `random_state=42`) into **18,107** training and **4,527** held-out test reviews
- **Class mapping & distribution** (derived from 1–5 star `Rating`):
  - **1–2 stars → Negative:** 2,369 reviews (10.47%)
  - **3 stars → Neutral:** 2,823 reviews (12.47%)
  - **4–5 stars → Positive:** 17,442 reviews (77.06%)
- **Proxy-label caveat:** Rating-derived classes are **proxy labels**, not independently human-annotated sentiment labels. A 3-star review frequently contains mixed sentiment, and 4–5 star reviews can still include critical remarks.

---

## Methodology

1. **Text preprocessing:** Produces a light-cleaned view (`text_light`: HTML unescaping, markup/URL stripping) for lexicon scoring and a normalized view (`text_normalized`: contraction expansion, punctuation removal, negation-preserving stopword filtering retaining terms like `no`, `nor`, `not`, `never`, POS tagging, and WordNet lemmatization) for supervised models.
2. **Lexicon baselines:** VADER and TextBlob compound/polarity scoring (`0.05` threshold) evaluated against rating-derived labels.
3. **Feature extraction:** Train-fitted TF-IDF (`TfidfVectorizer` with unigrams and bigrams `(1, 2)`, `max_features=20,000`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `stop_words=None`) fitted strictly inside training pipelines.
4. **Supervised models:** Multinomial Naive Bayes (`alpha=1.0`) and Logistic Regression (`max_iter=1000`, `random_state=42`) built as scikit-learn `Pipeline` objects.
5. **Evaluation:** Accuracy, per-class and macro/weighted precision, recall, and F1-score, confusion matrices, error analysis, and training-only stratified cross-validation (selecting models by training CV macro F1 rather than test accuracy).

---

## Results Summary

### Phase 6 Held-Out Test Results (4,527 Held-Out Reviews)

| Model | Accuracy | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 | Test Errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7751 | 0.3201 | 0.6827 | 0.0758 | 0.0105 | 0.8740 | 1,018 |
| Logistic Regression *(selected)* | 0.8226 | 0.5655 | 0.7943 | 0.4782 | 0.3012 | 0.9171 | 803 |

- In Phase 6 5-fold **training-only cross-validation**, Logistic Regression achieved **0.5623** mean macro F1 vs **0.3054** for Multinomial Naive Bayes and was selected as the production baseline.

### Phase 8 Experiments (Training-Only 5×3 Repeated Stratified CV, 18,107 Training Reviews)

> **Note:** Phase 8 metrics below are **training-only cross-validation** results, not held-out test results. The held-out test set remained untouched, and no saved production model was replaced.

- **Experiment 1 (`class_weight="balanced"`):** Improved training CV macro F1 from **0.5647** (`baseline`) to **0.6257** (`+0.0610` across 15/15 folds; Negative F1 `0.4805 → 0.5432`, Neutral F1 `0.2983 → 0.4217`, Positive F1 `0.9155 → 0.9124`, Accuracy `0.8221 → 0.7996`), passing all pre-declared advisory criteria.
- **Experiment 2 (TF-IDF configuration sweep):** Tested unigrams `(1, 1)`, `min_df` (`1, 2, 3, 5`), `max_df` (`0.90, 0.95, 1.0`), `sublinear_tf` (`True, False`), and `max_features` (`10000, 20000, 30000`). **TF-IDF optimization did not produce a meaningful improvement** over the existing reference configuration (`max_features=30000` gained only `+0.0010` macro F1 to `0.6267` on `9/15` folds, failing the pre-declared improvement threshold, while removing bigrams `(1, 1)` dropped macro F1 to `0.5998`).

---

## Tech Stack

| Layer | Libraries |
|---|---|
| Data | Pandas, NumPy |
| NLP | NLTK, TextBlob, VADER (vaderSentiment) |
| Machine Learning | scikit-learn (TF-IDF, Naive Bayes, Logistic Regression), joblib |
| Visualisation | Matplotlib, Seaborn, Plotly, WordCloud |
| Dashboard | Streamlit |
| Testing | pytest |

---

## Setup & Usage (Windows PowerShell)

```powershell
# 1. Create and activate the virtual environment
py -3.10 -m venv .venv

# 2. Install dependencies
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Install the project package in editable mode
.venv\Scripts\python.exe -m pip install -e .

# 4. Download required NLTK data into .venv\nltk_data
.venv\Scripts\python.exe scripts\setup_nltk.py

# 5. Place the dataset
#    Download from Kaggle (see docs/DATASET.md) and copy the CSV to:
#    data/raw/Womens Clothing E-Commerce Reviews.csv

# 6. Verify everything is working
.venv\Scripts\python.exe scripts\check_environment.py

# 7. Run the full test suite
.venv\Scripts\python.exe -m pytest -q

# 8. Clean the dataset and save a reproducible sample
.venv\Scripts\python.exe scripts\prepare_data.py

# 9. Generate EDA statistics, label-noise examples, and figures
.venv\Scripts\python.exe scripts\run_eda.py

# 10. Generate light-cleaned and normalized review text
.venv\Scripts\python.exe scripts\preprocess_data.py

# 11. Score and compare VADER and TextBlob
.venv\Scripts\python.exe scripts\run_lexicon_analysis.py

# 12. Build and compare train-fitted TF-IDF representations
.venv\Scripts\python.exe scripts\run_tfidf_analysis.py

# 13. Train baseline supervised sentiment models
.venv\Scripts\python.exe scripts\train_models.py

# 14. Evaluate and compare saved models
.venv\Scripts\python.exe scripts\evaluate_models.py

# 15. (Optional) Run Phase 8 audit and controlled experiments
.venv\Scripts\python.exe scripts\audit_model_setup.py
.venv\Scripts\python.exe scripts\run_exp01_class_weight.py
.venv\Scripts\python.exe scripts\run_exp02_tfidf.py

# 16. Launch the interactive Streamlit dashboard
streamlit run app/streamlit_app.py
```

---

## Project Structure

```
customer-feedback-sentiment-analysis/
├── app/
│   ├── streamlit_app.py        # Streamlit navigation and application entry point
│   ├── dashboard_data.py       # Cached access to saved models, data, and reports
│   ├── page_utils.py           # Shared dashboard chart and layout helpers
│   └── pages/                  # Overview, predictions, exploration, and model pages
├── data/
│   ├── raw/                    # Original dataset — git-ignored
│   ├── processed/              # Cleaned and preprocessed review data — git-ignored
│   └── sample/                 # Reproducible sample reviews
├── docs/
│   ├── DATASET.md              # Dataset provenance and download instructions
│   ├── NLP_METHODS.md          # VADER/TextBlob methods and measured results
│   ├── TFIDF.md                # TF-IDF concepts, configuration, and measured results
│   ├── MODELS.md               # Supervised models, train/test workflow, and results
│   ├── EVALUATION.md           # Model comparison, cross-validation, and error analysis
│   ├── DASHBOARD.md            # Dashboard launch, usage, CSV format, and limitations
│   ├── PREPROCESSING.md        # Text views, negation policy, and preprocessing results
│   └── MODEL_IMPROVEMENT.md    # Phase 8 audit and controlled experiment findings
├── models/                     # Train-fitted vectorizers and model pipelines — git-ignored
├── reports/
│   ├── figures/                # EDA, TF-IDF, and model evaluation plots
│   ├── metrics/                # Cleaning, EDA, preprocessing, lexicon, TF-IDF, model reports
│   └── experiments/            # Phase 8 experiment outputs (exp01_class_weight, exp02_tfidf)
├── scripts/
│   ├── setup_nltk.py           # Downloads required NLTK corpora into .venv
│   ├── check_environment.py    # Verifies the full setup
│   ├── prepare_data.py         # Cleans raw reviews and writes reports
│   ├── run_eda.py              # Saves EDA summaries, examples, and figures
│   ├── preprocess_data.py      # Saves light and normalized text views
│   ├── run_lexicon_analysis.py # Scores and evaluates VADER and TextBlob
│   ├── run_tfidf_analysis.py   # Fits and compares train-only TF-IDF features
│   ├── train_models.py         # Trains and saves supervised sentiment pipelines
│   ├── evaluate_models.py      # Evaluates saved pipelines and writes comparison reports
│   ├── audit_model_setup.py    # Read-only Phase 8 model and leakage audit
│   ├── run_exp01_class_weight.py # Phase 8 Experiment 1 (class_weight="balanced")
│   └── run_exp02_tfidf.py      # Phase 8 Experiment 2 (TF-IDF configuration sweep)
├── src/
│   └── feedback_sentiment/     # Main Python package
│       ├── __init__.py
│       ├── config.py           # Shared constants (paths, labels, etc.)
│       ├── data_loader.py      # Raw dataset loading and cleaning
│       ├── eda.py              # Summary statistics and EDA figures
│       ├── preprocessing.py    # Sentiment-preserving and normalized text
│       ├── lexicon_sentiment.py # VADER and TextBlob scoring
│       ├── evaluation.py       # Shared metrics, plots, and JSON output
│       ├── tfidf_features.py   # Reusable sparse TF-IDF helpers
│       ├── models.py           # Supervised pipelines, splitting, and persistence
│       ├── dashboard.py        # Prediction preprocessing and dashboard artifact helpers
│       └── experiments.py      # Phase 8 paired CV harness and manifest helpers
├── tests/
│   ├── test_config.py          # pytest tests for config constants
│   ├── test_data_loader.py     # Dataset loading and cleaning tests
│   ├── test_eda.py             # Summary, noise example, and plot tests
│   ├── test_preprocessing.py
│   ├── test_lexicon_sentiment.py
│   ├── test_evaluation.py
│   ├── test_run_lexicon_analysis.py
│   ├── test_tfidf.py
│   ├── test_models.py
│   ├── test_model_evaluation.py
│   ├── test_dashboard.py       # Prediction, upload preservation, and artifact helper tests
│   ├── test_experiments.py     # Phase 8 CV harness, leakage, and manifest tests
│   └── test_scripts_ascii.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 7-Phase Roadmap

- [x] **Phase 1** — Project scaffolding and environment
- [x] **Phase 2** — Data loading and exploratory data analysis (EDA)
- [x] **Phase 3** — Text preprocessing and lexicon sentiment baselines
- [x] **Phase 4** — Feature engineering (TF-IDF)
- [x] **Phase 5** — Supervised sentiment models
- [x] **Phase 6** — Model evaluation, comparison, and error analysis
- [x] **Phase 7** — Results dashboard and project reporting

---

## Documentation

- [docs/DATASET.md](docs/DATASET.md) — Dataset provenance, download instructions, and proxy-label caveat.
- [docs/PREPROCESSING.md](docs/PREPROCESSING.md) — Text views, negation-preserving stopword policy, and preprocessing results.
- [docs/NLP_METHODS.md](docs/NLP_METHODS.md) — VADER and TextBlob scoring, evaluation results, and generated artifacts.
- [docs/TFIDF.md](docs/TFIDF.md) — TF-IDF concepts, train-only fitting workflow, and feature representation results.
- [docs/MODELS.md](docs/MODELS.md) — Supervised-model training workflow and preliminary held-out results.
- [docs/EVALUATION.md](docs/EVALUATION.md) — Held-out comparison, training-only cross-validation, confidence summaries, and error analysis.
- [docs/DASHBOARD.md](docs/DASHBOARD.md) — Dashboard launch, usage, CSV format, and limitations.
- [docs/MODEL_IMPROVEMENT.md](docs/MODEL_IMPROVEMENT.md) — Phase 8 pre-experiment audit and Experiments 1–2 findings.

## Streamlit Dashboard (Phase 7)

The dashboard provides project overview, individual and batch predictions, dataset exploration, model performance, and model comparison across six pages. It loads the saved Logistic Regression or Multinomial Naive Bayes pipeline and displays the generated Phase 6 reports and figures without retraining models.

Launch from the project root (with `.venv` activated, or prefixed with `.venv\Scripts\python.exe -m`):

```powershell
streamlit run app/streamlit_app.py
```

For installation steps, supported CSV input and output, required model/report artifacts, and known limitations, see [docs/DASHBOARD.md](docs/DASHBOARD.md).
