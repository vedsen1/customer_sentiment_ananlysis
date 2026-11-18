# Customer Feedback Sentiment Analysis

> Classify women's e-commerce clothing reviews as **positive**, **neutral**, or **negative** using classical NLP techniques and machine learning — built as a learning project for a B.Tech student studying NLP.

**Status:** Phase 2 of 12 complete — data preparation and exploratory analysis ✅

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
```

---

## Project Structure

```
customer-feedback-sentiment-analysis/
├── app/                    # Streamlit dashboard (Phase 12)
├── data/
│   ├── raw/                # Original dataset — git-ignored
│   ├── processed/          # Cleaned review dataset — git-ignored
│   └── sample/             # Reproducible sample reviews
├── docs/
│   └── DATASET.md          # Dataset provenance and download instructions
├── models/                 # Serialised trained models — git-ignored
├── reports/
│   ├── figures/            # Saved EDA plots
│   └── metrics/            # Cleaning and EDA reports
├── scripts/
│   ├── setup_nltk.py       # Downloads required NLTK corpora
│   ├── check_environment.py  # Verifies the full setup
│   ├── prepare_data.py     # Cleans raw reviews and writes reports
│   └── run_eda.py          # Saves EDA summaries, examples, and figures
├── src/
│   └── feedback_sentiment/ # Main Python package
│       ├── __init__.py
│       ├── config.py       # Shared constants (paths, labels, etc.)
│       ├── data_loader.py  # Raw dataset loading and cleaning
│       └── eda.py          # Summary statistics and EDA figures
├── tests/
│   ├── test_config.py      # pytest tests for config constants
│   ├── test_data_loader.py # Dataset loading and cleaning tests
│   ├── test_eda.py         # Summary, noise example, and plot tests
│   └── test_scripts_ascii.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 12-Phase Roadmap

- [x] **Phase 1** — Project scaffolding and environment
  - Git initialisation is deferred by the user.
- [x] **Phase 2** — Data loading and exploratory data analysis (EDA)
- [ ] Phase 3 — Data cleaning and text pre-processing
- [ ] Phase 4 — Lexicon-based sentiment scoring (VADER + TextBlob)
- [ ] Phase 5 — Feature engineering (TF-IDF)
- [ ] Phase 6 — Baseline Naive Bayes classifier
- [ ] Phase 7 — Logistic Regression classifier
- [ ] Phase 8 — Model evaluation and comparison
- [ ] Phase 9 — Error analysis and insights
- [ ] Phase 10 — Visualisations and word clouds
- [ ] Phase 11 — Reports and metrics export
- [ ] Phase 12 — Streamlit dashboard

---

## Dataset

See [docs/DATASET.md](docs/DATASET.md) for download instructions, column descriptions, and licence information.
