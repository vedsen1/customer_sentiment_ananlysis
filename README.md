# Customer Feedback Sentiment Analysis

> Classify women's e-commerce clothing reviews as **positive**, **neutral**, or **negative** using classical NLP techniques and machine learning — built as a learning project for a B.Tech student studying NLP.

**Status:** Phase 7 of 7 complete — interactive Streamlit sentiment dashboard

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

## Setup (Windows PowerShell)

```powershell
# 1. Create and activate the virtual environment
py -3.10 -m venv .venv

# 2. Install dependencies
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Install the project package in editable mode
.venv\Scripts\python.exe -m pip install -e .

# 4. Download NLTK data
.venv\Scripts\python.exe scripts\setup_nltk.py

# 5. Place the dataset
#    Download from Kaggle (see docs/DATASET.md) and copy the CSV to:
#    data/raw/Womens Clothing E-Commerce Reviews.csv

# 6. Verify everything is working
.venv\Scripts\python.exe scripts\check_environment.py

# 7. Clean the dataset and save a reproducible sample
.venv\Scripts\python.exe scripts\prepare_data.py

# 8. Generate EDA statistics, label-noise examples, and figures
.venv\Scripts\python.exe scripts\run_eda.py

# 9. Generate light-cleaned and normalized review text
.venv\Scripts\python.exe scripts\preprocess_data.py

# 10. Score and compare VADER and TextBlob
.venv\Scripts\python.exe scripts\run_lexicon_analysis.py

# 11. Build and compare train-fitted TF-IDF representations
.venv\Scripts\python.exe scripts\run_tfidf_analysis.py

# 12. Train baseline supervised sentiment models
.venv\Scripts\python.exe scripts\train_models.py

# 13. Evaluate and compare saved models
.venv\Scripts\python.exe scripts\evaluate_models.py

# 14. Launch the interactive dashboard
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

---

## Project Structure

```
customer-feedback-sentiment-analysis/
├── app/
│   ├── streamlit_app.py    # Streamlit navigation and application entry point
│   ├── dashboard_data.py   # Cached access to saved models, data, and reports
│   ├── page_utils.py       # Shared dashboard chart and layout helpers
│   └── pages/              # Overview, predictions, exploration, and model pages
├── data/
│   ├── raw/                # Original dataset — git-ignored
│   ├── processed/          # Cleaned and preprocessed review data — git-ignored
│   └── sample/             # Reproducible sample reviews
├── docs/
│   ├── DATASET.md          # Dataset provenance and download instructions
│   ├── NLP_METHODS.md      # VADER/TextBlob methods and measured results
│   ├── TFIDF.md            # TF-IDF concepts, configuration, and measured results
│   ├── MODELS.md           # Supervised models, train/test workflow, and results
│   ├── EVALUATION.md       # Model comparison, cross-validation, and error analysis
│   ├── DASHBOARD.md        # Dashboard launch, usage, CSV format, and limitations
│   └── PREPROCESSING.md    # Text views, negation policy, and preprocessing results
├── models/                 # Train-fitted vectorizers and model pipelines — git-ignored
├── reports/
│   ├── figures/            # EDA, TF-IDF, and model evaluation plots
│   └── metrics/            # Cleaning, EDA, preprocessing, lexicon, TF-IDF, model reports
├── scripts/
│   ├── setup_nltk.py       # Downloads required NLTK corpora
│   ├── check_environment.py  # Verifies the full setup
│   ├── prepare_data.py     # Cleans raw reviews and writes reports
│   ├── run_eda.py          # Saves EDA summaries, examples, and figures
│   ├── preprocess_data.py  # Saves light and normalized text views
│   ├── run_lexicon_analysis.py # Scores and evaluates VADER and TextBlob
│   ├── run_tfidf_analysis.py # Fits and compares train-only TF-IDF features
│   ├── train_models.py     # Trains and saves supervised sentiment pipelines
│   └── evaluate_models.py  # Evaluates saved pipelines and writes comparison reports
├── src/
│   └── feedback_sentiment/ # Main Python package
│       ├── __init__.py
│       ├── config.py       # Shared constants (paths, labels, etc.)
│       ├── data_loader.py  # Raw dataset loading and cleaning
│       ├── eda.py          # Summary statistics and EDA figures
│       ├── preprocessing.py  # Sentiment-preserving and normalized text
│       ├── lexicon_sentiment.py # VADER and TextBlob scoring
│       ├── evaluation.py   # Shared metrics, plots, and JSON output
│       ├── tfidf_features.py # Reusable sparse TF-IDF helpers
│       ├── models.py       # Supervised pipelines, splitting, and persistence
│       └── dashboard.py    # Prediction preprocessing and dashboard artifact helpers
├── tests/
│   ├── test_config.py      # pytest tests for config constants
│   ├── test_data_loader.py # Dataset loading and cleaning tests
│   ├── test_eda.py         # Summary, noise example, and plot tests
│   ├── test_preprocessing.py
│   ├── test_lexicon_sentiment.py
│   ├── test_evaluation.py
│   ├── test_run_lexicon_analysis.py
│   ├── test_tfidf.py
│   ├── test_models.py
│   ├── test_model_evaluation.py
│   ├── test_dashboard.py   # Prediction, upload preservation, and artifact helper tests
│   └── test_scripts_ascii.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 7-Phase Roadmap

- [x] **Phase 1** — Project scaffolding and environment
  - Git initialisation is deferred by the user.
- [x] **Phase 2** — Data loading and exploratory data analysis (EDA)
- [x] **Phase 3** — Text preprocessing and lexicon sentiment baselines
- [x] **Phase 4** — Feature engineering (TF-IDF)
- [x] **Phase 5** — Supervised sentiment models
- [x] **Phase 6** — Model evaluation, comparison, and error analysis
- [x] **Phase 7** — Results dashboard and project reporting

---

## Dataset

See [docs/DATASET.md](docs/DATASET.md) for download instructions, column descriptions, and licence information.

See [docs/PREPROCESSING.md](docs/PREPROCESSING.md) for the two text views,
negation-preserving stopword policy, and measured preprocessing results.

See [docs/NLP_METHODS.md](docs/NLP_METHODS.md) for VADER and TextBlob scoring,
evaluation results, and generated artifacts.

See [docs/TFIDF.md](docs/TFIDF.md) for TF-IDF concepts, the train-only fitting
workflow, and measured feature representation results.

See [docs/MODELS.md](docs/MODELS.md) for the supervised-model training workflow
and preliminary held-out results.

See [docs/EVALUATION.md](docs/EVALUATION.md) for the held-out comparison,
training-only cross-validation, confidence summaries, and error analysis.

## Streamlit Dashboard (Phase 7)

The dashboard provides project overview, individual and batch predictions,
dataset exploration, model performance, and model comparison. It loads the
saved Logistic Regression or Naive Bayes pipeline, and displays the generated
Phase 6 reports and figures without training models.

Launch from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

For installation steps, supported CSV input and output, required model/report
artifacts, and known limitations, see [docs/DASHBOARD.md](docs/DASHBOARD.md).
