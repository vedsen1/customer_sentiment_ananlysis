# Model Evaluation and Error Analysis

Phase 6 evaluates the saved Phase 5 Multinomial Naive Bayes and Logistic
Regression pipelines. It uses the same deterministic, stratified 80/20 split
as training, reports class-specific performance, runs five-fold cross-validation
on the training partition only, and summarizes held-out mistakes and model
scores.

## Run the evaluation

From the project root in PowerShell:

```powershell
.venv\Scripts\python.exe scripts\evaluate_models.py
```

The script loads the existing fitted pipelines; it does not retrain them on the
test set. It reconstructs the Phase 5 split and checks that its row counts,
columns, and model settings agree with the saved training metadata. If the
processed dataset or recorded settings no longer match, the script stops
rather than silently evaluating a different split.

## Data and evaluation method

The selected input is `text_normalized`, and the target is `sentiment`. Labels
are the existing rating-derived `negative`, `neutral`, and `positive`
categories. The complete processed dataset has 22,634 reviews:

| Label | Count | Share |
|---|---:|---:|
| Negative | 2,369 | 10.47% |
| Neutral | 2,823 | 12.47% |
| Positive | 17,442 | 77.06% |

The deterministic split contains 18,107 training reviews and 4,527 held-out
test reviews (`random_state=42`). Stratification preserves similar class
proportions in both partitions. The test set is used for final reporting only;
it is not used to fit, tune, or select a model.

The two already fitted pipelines are evaluated against the same test rows. A
classification report gives precision, recall, and F1 for each class, while
the confusion matrices use this order for both actual rows and predicted
columns: negative, neutral, positive. Thus, for example, the top-right cell is
the count of negative reviews predicted as positive.

Five-fold `StratifiedKFold` cross-validation is run on the training partition
only, with `shuffle=True` and `random_state=42`. Each fold clones the full
TF-IDF-plus-classifier pipeline and fits its vectorizer only on that fold's
training rows. The held-out test partition is not included in cross-validation.
The selection criterion is mean cross-validation macro F1, which gives each
sentiment class equal weight. No hyperparameter search is performed.

## Held-out test results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Multinomial Naive Bayes | 0.7751 | 0.3201 | 0.6827 |
| Logistic Regression | 0.8226 | 0.5655 | 0.7943 |

| Model | Negative F1 | Neutral F1 | Positive F1 |
|---|---:|---:|---:|
| Multinomial Naive Bayes | 0.0758 | 0.0105 | 0.8740 |
| Logistic Regression | 0.4782 | 0.3012 | 0.9171 |

The test set contains 474 negative, 565 neutral, and 3,488 positive reviews.
Logistic Regression performed better on all three per-class F1 scores in this
run. Both models found positive reviews much easier than neutral reviews.
Accuracy by itself is not a sufficient summary: because more than three
quarters of the dataset is positive, a model can achieve a seemingly strong
accuracy while performing poorly on the smaller classes.

The confusion matrices (actual rows, predicted columns; class order negative,
neutral, positive) were:

```text
Multinomial Naive Bayes
[[19, 5, 450],
 [8, 3, 554],
 [0, 1, 3487]]

Logistic Regression
[[181, 105, 188],
 [81, 128, 356],
 [21, 52, 3415]]
```

## Training-only cross-validation and selection

| Model | Accuracy, mean +/- SD | Macro precision, mean +/- SD | Macro recall, mean +/- SD | Macro F1, mean +/- SD | Weighted F1, mean +/- SD |
|---|---:|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.7730 +/- 0.0006 | 0.6666 +/- 0.0575 | 0.3408 +/- 0.0014 | 0.3054 +/- 0.0027 | 0.6769 +/- 0.0011 |
| Logistic Regression | 0.8214 +/- 0.0035 | 0.6531 +/- 0.0113 | 0.5254 +/- 0.0120 | 0.5623 +/- 0.0116 | 0.7920 +/- 0.0055 |

The standard deviations are across the five folds. Logistic Regression is the
selected Phase 6 baseline because its mean training-only cross-validation macro
F1 (0.5623) exceeds Naive Bayes (0.3054). This decision is based on the
training partition's cross-validation results, not the held-out test scores.
It is a comparison of these initial configurations, not evidence that
hyperparameter tuning or other models would not improve performance.

## Error analysis

There were 1,018 Naive Bayes test errors and 803 Logistic Regression test
errors. The most frequent error for each was a neutral review predicted as
positive: 554 cases for Naive Bayes and 356 for Logistic Regression. Naive
Bayes also predicted 450 negative reviews as positive; Logistic Regression
predicted 188 negative reviews as positive and 105 as neutral.
Logistic Regression also predicted 21 positive reviews as negative and 52 as
neutral.

Some reviews include mixed signals. For example, one neutral review says it
was exciting to receive a top and that the reviewer wanted to love it, then
describes the side ruffles as more pronounced than expected and says the item
was returned. Positive words and a critical outcome appear together, so a
bag-of-words model can miss the overall nuance. A negative review that begins
with strong affection for an item before describing a problem with its stretch
is another example of conflicting lexical evidence. These examples illustrate
possible error patterns; they do not establish the cause of every
misclassification. The labels themselves are derived from star ratings, so
they may also simplify mixed human opinions.

Neutral-review errors numbered 562 for Naive Bayes and 437 for Logistic
Regression. Of those errors, 317 Naive Bayes predictions and 78 Logistic
Regression predictions assigned at least 0.8 probability to the predicted
class. This is a count threshold, not a guarantee of certainty. Model
probability outputs are not calibrated in this project and should not be read
as reliable real-world confidence without a separate calibration study.

## Generated artifacts

The evaluation script writes:

- `reports/metrics/model_comparison.json` - held-out aggregate metrics and
  selected model based on cross-validation macro F1.
- `reports/metrics/naive_bayes_classification_report.json` and
  `reports/metrics/logistic_regression_classification_report.json` - per-class
  metrics and confusion matrices.
- `reports/metrics/cross_validation_results.json` - fold scores and
  mean/standard deviation for training-only cross-validation.
- `reports/metrics/naive_bayes_errors.csv` and
  `reports/metrics/logistic_regression_errors.csv` - each test
  misclassification with review ID, original review text, actual and predicted
  labels, rating, and predicted-class scores.
- `reports/metrics/class_distribution.json` and
  `reports/metrics/confidence_analysis.json` - dataset composition and
  descriptive prediction-score summaries.
- `reports/figures/naive_bayes_confusion_matrix.png`,
  `reports/figures/logistic_regression_confusion_matrix.png`,
  `reports/figures/model_performance_comparison.png`,
  `reports/figures/per_class_f1_comparison.png`,
  `reports/figures/model_class_distribution.png`,
  `reports/figures/cross_validation_comparison.png`, and
  `reports/figures/model_confidence_analysis.png`.

The result files are generated outputs, not manually entered measurements.
Rerun the script after changing the processed dataset or saved models so the
reports correspond to the current artifacts.
