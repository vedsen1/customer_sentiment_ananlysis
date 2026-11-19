# Streamlit Sentiment Dashboard

The Phase 7 dashboard provides a demonstration interface for the existing
customer-review sentiment project. It loads the saved Phase 5 model pipelines,
the processed dataset, and the Phase 6 reports and figures. It does not train
models or rewrite evaluation outputs.

## Installation and launch

From the project root in Windows PowerShell, install the pinned dependencies
and project package if they are not already installed:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip install -e .
```

Launch Streamlit from the project root:

```powershell
.venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
```

The sidebar navigation contains six sections:

1. **Project Overview** - project workflow, dataset size, class proportions,
   and a saved model-performance figure.
2. **Individual Sentiment Prediction** - classify one original review and
   display the predicted sentiment and class probabilities.
3. **Batch Predictions** - upload reviews as CSV, choose a text column, inspect
   predictions and their distribution, and download the result CSV.
4. **Dataset Exploration** - explore the actual sentiment and rating
   distributions, review lengths by sentiment, and rating/sentiment counts.
5. **Model Performance** - inspect the selected model's test metrics,
   per-class report, confusion matrix, and training-only cross-validation.
6. **Model Comparison** - compare Naive Bayes and Logistic Regression using
   the Phase 6 held-out and cross-validation reports.

Logistic Regression is selected by default because Phase 6 selected it by the
higher mean macro F1 across stratified cross-validation folds of training data.
Use the sidebar control to switch the prediction pages to Multinomial Naive
Bayes.

## Prediction preprocessing

The saved pipelines include their fitted TF-IDF vectorizer and expect the
project's `text_normalized` representation. The dashboard applies the existing
`light_clean_text` and `normalize_text` functions from
`feedback_sentiment.preprocessing` to raw prediction input. This reuses the
same light cleaning, contraction expansion, tokenization, stopword policy,
and POS-aware lemmatization used when producing the training data.

If a required NLTK tokenizer, POS tagger, stopword list, or WordNet corpus is
missing, run the existing setup command and retry:

```powershell
.venv\Scripts\python.exe scripts\setup_nltk.py
```

The dashboard loads, but never fits, model files. If a Phase 5 model artifact
is missing, prepare the project dataset and run the existing
`scripts\train_models.py` workflow before launching predictions. Missing Phase
6 reports or figures are reported with a direction to run
`scripts\evaluate_models.py`.

## Supported CSV format

- Upload a UTF-8/UTF-8-with-BOM comma-separated `.csv` file with a header row.
- Any column may contain review text; choose the appropriate column from the
  selector. `Review Text` is selected automatically when it is present.
- Non-empty string cells are preprocessed and classified. Missing, blank, and
  non-text cells remain in the output but are marked `Not predicted`.
- The original columns and row order are retained. The dashboard appends
  `Predicted sentiment` and `Prediction status` columns, using a numbered
  column name if the upload already contains one of those names.
- The result is generated in memory and can be downloaded as
  `sentiment_predictions.csv`. Uploaded data is not saved by this application.

## Artifacts and evaluation data

Predictions use the existing files:

- `models/logistic_regression_pipeline.joblib`
- `models/naive_bayes_pipeline.joblib`

The performance and comparison pages load the existing Phase 6 reports from
`reports/metrics/`: model comparison, each model's classification report,
cross-validation results, and class distribution. Saved figures are read from
`reports/figures/`, including confusion matrices, aggregate and per-class
comparisons, class distribution, cross-validation, and confidence plots.
These reports and figures are displayed as generated; the dashboard does not
recompute or edit their metrics.

The dataset page reads `data/processed/reviews_preprocessed.csv` through the
project's `load_preprocessed_reviews` function. It uses `Review Text`,
`Rating`, and `sentiment` alongside the existing preprocessed text columns.

## Interpretation and limitations

- Sentiment labels are derived from ratings: ratings 1-2 map to negative,
  rating 3 to neutral, and ratings 4-5 to positive. They are a proxy for human
  sentiment, not hand-labeled sentence-level truth.
- The dataset is imbalanced toward positive reviews. Macro F1 gives each class
  equal weight and is useful alongside accuracy; neutral sentiment is
  particularly difficult for the current baselines.
- Model `predict_proba` outputs are not calibrated and should not be treated as
  guaranteed real-world confidence.
- Both models use fixed Phase 5 TF-IDF vocabularies and weights. New wording
  outside the saved vocabulary cannot teach the model new features.
- CSV processing is local and synchronous. Very large uploads may take time
  to normalize and classify; this project is a demonstration dashboard, not a
  high-throughput service.
- The app has no authentication or role-based access control. Do not expose it
  publicly or upload sensitive review data without adding an appropriate
  deployment security and privacy layer.
