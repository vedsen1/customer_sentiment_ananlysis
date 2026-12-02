# Phase 8: Model Improvement

## Goal and Guardrails

Phase 8 investigates controlled, single-variable improvements to the baseline supervised sentiment model (`LogisticRegression` + TF-IDF) with the goal of improving minority-class (`negative` and `neutral`) classification without invalidating the Phase 6 held-out benchmark.

**Hard rules enforced across all Phase 8 experiments:**
- **Held-out test set untouched:** The 4,527 held-out test rows are never scored, predicted on, tuned on, or used for model selection during Phase 8 experiments. They are loaded solely to verify row/class counts and confirm `review_id` disjointness with the training split.
- **Protected artifacts unchanged:** Existing models (`models/`), Phase 1–7 metrics and figures (`reports/` excluding `reports/experiments/`), and processed datasets (`data/processed/`) are never modified or overwritten. Integrity is verified before and after every experiment via SHA-256 manifests (`protected_files_manifest_before.json` and `protected_files_manifest_after.json`).
- **Training-only cross-validation:** All comparisons run inside `RepeatedStratifiedKFold` on the 18,107 training rows only, cloning the full pipeline inside each fold so TF-IDF is fit exclusively on fold-training rows. No oversampling or resampling is performed.

---

## Pre-Experiment Audit Findings

Executed read-only via `scripts/audit_model_setup.py` (saved to `reports/experiments/exp01_class_weight/audit_findings.json`). No leakage or baseline defect was found.

### Environment and Saved Artifacts
- **Versions:** Python `3.10.11`, scikit-learn `1.7.2`, NumPy `2.2.6`, Pandas `2.3.3`
- **Artifacts in `models/`** (all loaded with zero warnings):
  - `logistic_regression_pipeline.joblib`: `1,283,332` bytes, modified `2026-11-18T20:45:02.534190+00:00`, `sklearn.pipeline.Pipeline` with steps `['tfidf', 'classifier']`
  - `naive_bayes_pipeline.joblib`: `1,763,257` bytes, modified `2026-11-18T20:44:59.803053+00:00`, `sklearn.pipeline.Pipeline` with steps `['tfidf', 'classifier']`
  - `tfidf_light.joblib`: `781,141` bytes, modified `2026-11-18T20:34:57.612732+00:00`, `TfidfVectorizer`
  - `tfidf_normalized.joblib`: `802,490` bytes, modified `2026-11-18T20:34:59.507393+00:00`, `TfidfVectorizer`

### Split, Text Input, and Model Configuration
- **Split function:** `feedback_sentiment.models.prepare_model_split` (`text_column='text_normalized'`, `target_column='sentiment'`, `test_size=0.2`, `random_state=42`, `stratify=True`).
- **Dataset sizes:** Full `22,634` rows; filtered non-empty `22,634` rows; training `18,107` rows; test `4,527` rows.
- **Class distributions:**
  - Full (`22,634`): `negative` `2,369` (`10.47%`), `neutral` `2,823` (`12.47%`), `positive` `17,442` (`77.06%`)
  - Train (`18,107`): `negative` `1,895` (`10.47%`), `neutral` `2,258` (`12.47%`), `positive` `13,954` (`77.06%`)
  - Test (`4,527`, counts only): `negative` `474`, `neutral` `565`, `positive` `3,488`
- **Stratification and overlap checks:**
  - Max class-share difference vs full data: `0.0031` percentage points (train) and `0.0122` percentage points (test) — well within 1 percentage point.
  - `review_id` disjointness: `True` (`0` overlapping IDs).
  - Informational text check: `1` test row shares its stripped lowercase `text_normalized` string with a training row (deduplication in `data_loader.py` was performed on raw `Review Text`).
- **Text representation & empty text handling:** Models use `text_normalized`. `prepare_model_split` drops rows without non-empty `text_normalized` before splitting (`src/feedback_sentiment/models.py:83-87`). `0` rows had empty `text_normalized` in the full dataset or training set.
- **TF-IDF parameters** (identical between `logistic_regression_pipeline.joblib` and `tfidf_normalized.joblib`): `ngram_range=[1, 2]`, `min_df=2`, `max_df=0.95`, `max_features=20000`, `sublinear_tf=True`, `lowercase=True`, `stop_words=None`, `token_pattern='(?u)\\b\\w\\w+\\b'`, `norm='l2'`, `use_idf=True`, `smooth_idf=True`, fitted vocabulary size `20,000`.
- **Classifier parameters:**
  - Logistic Regression: `C=1.0`, `class_weight=None`, `penalty='l2'`, `solver='lbfgs'`, `max_iter=1000`, `random_state=42`, `n_iter_=[52]`, convergence warnings `[]`.
  - Multinomial Naive Bayes: `alpha=1.0`.

### Code Review Checklist
- **No `fit` or `fit_transform` outside training split — PASS:** `scripts/run_tfidf_analysis.py:128,156` fits TF-IDF (`src/feedback_sentiment/tfidf_features.py:62`) on `train_df` only; `scripts/train_models.py:69-71,123` fits pipelines (`src/feedback_sentiment/models.py:142`) on `train_text` / `train_labels` only.
- **TF-IDF fitted inside a `Pipeline` — PASS:** `src/feedback_sentiment/models.py:38-43,53-61` wrap `create_tfidf_vectorizer()` and the classifier inside `sklearn.pipeline.Pipeline`, and saved artifacts are `Pipeline(['tfidf', 'classifier'])`.
- **Existing CV used only training data — PASS:** `scripts/evaluate_models.py:244-250,333-339` passes `train_text` and `train_labels` to `cross_validate_pipelines` (`src/feedback_sentiment/evaluation.py:302-324`), which uses `StratifiedKFold` and clones each pipeline per fold.
- **No resampling — PASS:** No oversampling, undersampling, or synthetic resampling exists anywhere in `src/` or `scripts/`.

---

## Experiment 1: `class_weight="balanced"` on Logistic Regression

### Design
- **Question:** Does setting `class_weight="balanced"` improve Logistic Regression when all other pipeline settings, features, and folds are identical?
- **Configurations compared on identical paired folds (`5` splits x `3` repeats = `15` folds, `random_state=42`, `18,107` training reviews):**
  - `baseline` (A): Unfitted clone of `models/logistic_regression_pipeline.joblib` (`class_weight=None`).
  - `balanced` (B): Identical clone with only `classifier__class_weight="balanced"`.
  - `dummy_most_frequent`: `DummyClassifier(strategy="most_frequent")` floor reference.
- **Implied balanced class weights on training labels:** `negative=3.185048`, `neutral=2.673014`, `positive=0.432540`.
- **Baseline reproduction check (training set only):** Fitting the `baseline` clone on the full 18,107 training rows matched `models/logistic_regression_pipeline.joblib` predictions on `18,107 / 18,107` training reviews (`100.0000%` agreement).

### Results (15-Fold Paired Training CV)

| Configuration | Accuracy | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 0.8221 +/- 0.0035 | 0.5647 +/- 0.0115 | 0.7930 +/- 0.0049 | 0.4805 +/- 0.0238 | 0.2983 +/- 0.0175 | 0.9155 +/- 0.0021 | 1.4032 +/- 0.0956 |
| `balanced` | 0.7996 +/- 0.0090 | 0.6257 +/- 0.0145 | 0.8125 +/- 0.0079 | 0.5432 +/- 0.0197 | 0.4217 +/- 0.0243 | 0.9124 +/- 0.0051 | 1.5874 +/- 0.1899 |
| `dummy_most_frequent` | 0.7706 +/- 0.0001 | 0.2902 +/- 0.0000 | 0.6708 +/- 0.0002 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.8705 +/- 0.0001 | 0.0029 +/- 0.0001 |

**Per-class Precision / Recall (mean +/- std across 15 folds):**
- `baseline`: negative `P=0.6495 +/- 0.0256`, `R=0.3817 +/- 0.0251`; neutral `P=0.4564 +/- 0.0257`, `R=0.2217 +/- 0.0150`; positive `P=0.8596 +/- 0.0038`, `R=0.9791 +/- 0.0024`.
- `balanced`: negative `P=0.5076 +/- 0.0212`, `R=0.5849 +/- 0.0272`; neutral `P=0.3699 +/- 0.0221`, `R=0.4906 +/- 0.0285`; positive `P=0.9487 +/- 0.0047`, `R=0.8787 +/- 0.0072`.

**Paired Differences (`balanced` minus `baseline`, 15 folds):**
- `accuracy`: mean `-0.0226`, std `0.0076`, min `-0.0389`, max `-0.0121`, wins `0/15`
- `macro_f1`: mean `+0.0610`, std `0.0125`, min `+0.0306`, max `+0.0777`, wins `15/15`
- `weighted_f1`: mean `+0.0196`, std `0.0076`, min `+0.0015`, max `+0.0318`, wins `15/15`
- `negative_f1`: mean `+0.0627`, std `0.0151`, min `+0.0255`, max `+0.0803`, wins `15/15` (`P -0.1419`, `R +0.2032`)
- `neutral_f1`: mean `+0.1234`, std `0.0257`, min `+0.0782`, max `+0.1709`, wins `15/15` (`P -0.0865`, `R +0.2688`)
- `positive_f1`: mean `-0.0031`, std `0.0051`, min `-0.0146`, max `+0.0071`, wins `3/15` (`P +0.0891`, `R -0.1004`)

### Repeat-0 Out-of-Fold (OOF) Error Analysis (18,107 Training Reviews)
- **Total OOF errors:** `3,234` (`baseline`) vs `3,644` (`balanced`).
- **Predicted class share (true: `negative 10.47%`, `neutral 12.47%`, `positive 77.06%`):**
  - `baseline`: `negative 6.09%` (`1,103`), `neutral 6.10%` (`1,104`), `positive 87.81%` (`15,900`)
  - `balanced`: `negative 12.03%` (`2,179`), `neutral 16.42%` (`2,973`), `positive 71.55%` (`12,955`)
- **Top 3 confusion pairs:**
  - `baseline`: `neutral_as_positive` `1,446` (`44.71%` of errors), `negative_as_positive` `793` (`24.52%`), `negative_as_neutral` `391` (`12.09%`)
  - `balanced`: `positive_as_neutral` `1,246` (`34.19%` of errors), `neutral_as_negative` `641` (`17.59%`), `negative_as_neutral` `632` (`17.34%`)
- **Error rate by star rating (1 to 5):**
  - `baseline`: 1-star `50.61%`, 2-star `68.80%`, 3-star `77.81%`, 4-star `6.47%`, 5-star `0.40%`
  - `balanced`: 1-star `31.00%`, 2-star `47.86%`, 3-star `51.51%`, 4-star `29.11%`, 5-star `5.45%`
- **Mean predicted `neutral` probability by rating (1 to 5):**
  - `baseline`: 1-star `0.2598`, 2-star `0.2992`, 3-star `0.2833`, 4-star `0.1330`, 5-star `0.0518`
  - `balanced`: 1-star `0.2991`, 2-star `0.3819`, 3-star `0.4235`, 4-star `0.2748`, 5-star `0.1321`
- **Error rate by review word-count quartile (`Q1` 2–36 words, `Q2` 36–59, `Q3` 59–88, `Q4` 88–115):**
  - `baseline`: `Q1 13.81%`, `Q2 17.72%`, `Q3 19.20%`, `Q4 20.72%`
  - `balanced`: `Q1 15.09%`, `Q2 19.00%`, `Q3 20.26%`, `Q4 26.15%`

### Pre-Declared Decision Criteria and Verdict
Declared in `src/feedback_sentiment/config.py` before running Experiment 1:
1. Mean macro-F1 gain (`balanced` minus `baseline`) >= `0.01`: measured `+0.0610` -> **PASS**
2. `balanced` beats `baseline` on >= `12` of `15` folds on macro-F1: measured `15/15` -> **PASS**
3. Mean positive-class F1 drop <= `0.03`: measured `0.0031` (`-0.0031` difference) -> **PASS**

**Overall verdict: PASS** *(advisory only; no saved model artifact has been replaced).*

### Interpretation
- Setting `class_weight="balanced"` substantially increases minority-class recall (`negative` recall `+0.2032` from `0.3817` to `0.5849`; `neutral` recall `+0.2688` from `0.2217` to `0.4906`), raising `negative` F1 by `+0.0627` and `neutral` F1 by `+0.1234` and lifting macro-F1 on every one of the 15 paired folds (`+0.0610` mean).
- That recall gain comes from shifting predicted probabilities away from the majority `positive` class (`positive` predicted share drops from `87.81%` to `71.55%`, while `neutral` rises from `6.10%` to `16.42%` and `negative` from `6.09%` to `12.03%`).
- Consequently, precision drops for `negative` (`-0.1419`) and `neutral` (`-0.0865`), overall accuracy drops by `-0.0226`, and total repeat-0 OOF errors rise from `3,234` to `3,644`—driven primarily by `4`-star reviews (`29.11%` error rate vs `6.47%` baseline) and `5`-star reviews (`5.45%` vs `0.40%`) being predicted as `neutral` (`1,246` `positive_as_neutral` errors). Meanwhile, `positive` F1 changes only slightly (`-0.0031`) because higher `positive` precision (`+0.0891`) offsets lower `positive` recall (`-0.1004`).

### Limitations
- **Proxy labels:** Sentiment classes are derived from star ratings (`1-2` negative, `3` neutral, `4-5` positive) rather than human sentiment annotation; mixed 3- and 4-star reviews inherently overlap in language.
- **Single dataset:** All results are measured on one Women's Clothing E-Commerce Reviews dataset and may not generalize to other domains.
- **Non-independent CV folds:** Repeated `5x3` CV folds share training observations and are not independent, so formal hypothesis-test p-values are not computed.
- **Probability calibration not evaluated:** Class weighting shifts predicted class probabilities (for example, raising mean predicted `neutral` probability across all star ratings); probability calibration (Brier score, reliability curves) was not evaluated here.

---

## Experiment 2: TF-IDF Configuration Exploration

### Design
Executed via `scripts/run_exp02_tfidf.py` (outputs saved to `reports/experiments/exp02_tfidf/`).
- **Question:** Can TF-IDF parameter adjustments improve Logistic Regression macro-F1 over `orig_lr_baseline` (`class_weight=None`) and `balanced_lr_baseline` (`class_weight="balanced"`) without unacceptable loss in `positive` F1?
- **Experimental design:** Controlled one-factor-at-a-time (OFAT) ablation around the Phase 4 reference configuration (`ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `max_features=20000`, `sublinear_tf=True`) using `class_weight="balanced"` on identical `5` splits × `3` repeats (`15` paired stratified folds, `random_state=42`, `18,107` training reviews). A Stage 2 combined run was gated on ≥ 2 factors improving macro-F1 over `balanced_lr_baseline` (not triggered because only 1 factor improved).
- **Held-out test set:** Untouched (`4,527` rows, `review_id` disjoint verified; zero predictions or metrics computed).

### Results (15-Fold Paired Training CV)

| Configuration | Macro F1 | Accuracy | Weighted F1 | Neg F1 | Neu F1 | Pos F1 | Mean Vocab | Mean Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig_lr_baseline` | 0.5647 +/- 0.0115 | 0.8221 +/- 0.0035 | 0.7930 +/- 0.0049 | 0.4805 | 0.2983 | 0.9155 | 20,000 | 2.56 |
| `balanced_lr_baseline` | 0.6257 +/- 0.0145 | 0.7996 +/- 0.0090 | 0.8125 +/- 0.0079 | 0.5432 | 0.4217 | 0.9124 | 20,000 | 3.07 |
| `ngram_1_1` | 0.5998 +/- 0.0105 | 0.7667 +/- 0.0068 | 0.7884 +/- 0.0052 | 0.5167 | 0.3935 | 0.8893 | 5,142 | 1.50 |
| `min_df_1` | 0.6248 +/- 0.0151 | 0.7991 +/- 0.0092 | 0.8121 +/- 0.0080 | 0.5422 | 0.4201 | 0.9121 | 20,000 | 2.96 |
| `min_df_3` | 0.6251 +/- 0.0155 | 0.7993 +/- 0.0093 | 0.8123 +/- 0.0080 | 0.5409 | 0.4221 | 0.9123 | 20,000 | 2.77 |
| `min_df_5` | 0.6256 +/- 0.0143 | 0.7990 +/- 0.0086 | 0.8122 +/- 0.0077 | 0.5425 | 0.4223 | 0.9119 | 16,994 | 2.58 |
| `max_df_090` | 0.6257 +/- 0.0145 | 0.7996 +/- 0.0090 | 0.8125 +/- 0.0079 | 0.5432 | 0.4217 | 0.9124 | 20,000 | 1.86 |
| `max_df_100` | 0.6257 +/- 0.0145 | 0.7996 +/- 0.0090 | 0.8125 +/- 0.0079 | 0.5432 | 0.4217 | 0.9124 | 20,000 | 2.02 |
| `sublinear_tf_false` | 0.6243 +/- 0.0148 | 0.7982 +/- 0.0090 | 0.8115 +/- 0.0080 | 0.5403 | 0.4210 | 0.9115 | 20,000 | 2.35 |
| `max_features_10000` | 0.6224 +/- 0.0157 | 0.7948 +/- 0.0096 | 0.8095 +/- 0.0082 | 0.5388 | 0.4187 | 0.9095 | 10,000 | 2.14 |
| `max_features_30000` | 0.6267 +/- 0.0128 | 0.8011 +/- 0.0084 | 0.8135 +/- 0.0072 | 0.5435 | 0.4234 | 0.9132 | 30,000 | 2.98 |

### Paired Comparison vs `balanced_lr_baseline` and Verdict
- Only `max_features_30000` improved mean macro-F1 over `balanced_lr_baseline`: `+0.0010` (`0.6267` vs `0.6257`), winning `9/15` folds (`min=-0.0045`, `max=+0.0058`), with `+0.0003` negative F1, `+0.0018` neutral F1, and `+0.0009` positive F1. It fails the pre-declared decision criteria (`gain >= 0.01` and `>= 12/15` fold wins).
- Removing bigrams (`ngram_1_1`) reduced macro-F1 by `-0.0259` (`0/15` wins) and dropped vocabulary from `20,000` to `5,142`.
- Varying `max_df` (`0.90`, `0.95`, `1.0`) produced identical folds and metrics (`+0.0000` diff) because no normalized token/bigram exceeded 90% document frequency.
- Disabling `sublinear_tf` (`-0.0015`, `3/15` wins), tightening `max_features=10000` (`-0.0034`, `4/15` wins), or changing `min_df` to `1`, `3`, or `5` (`-0.0009`, `-0.0007`, `-0.0002`) did not improve over the reference settings.
- **Conclusion:** TF-IDF optimization did not produce a meaningful improvement over the existing `balanced_lr_baseline` TF-IDF configuration (`ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`, `max_features=20000`, `sublinear_tf=True`).

### Duplicate-Text Audit
- Cross-split inspection (`reports/experiments/exp02_tfidf/exp02_duplicate_audit.json`) confirmed that the single cross-split `text_normalized` overlap is a genuine near-duplicate review written by the same customer (`Age=35`, `Department=Tops`, `Class=Fine gauge`, `Rating=3`, `sentiment=neutral`):
  - Train `review_id=6290` (`Clothing ID=903`, Title `"Pretty shirt, not the right body type"`), ending `"...sadly, i'll be returning it."`
  - Test `review_id=22071` (`Clothing ID=895`, Title `"Nice shirt, wrong body type"`), ending `"...sadly, i'll be returning"` (truncated by `" it."`).
- **Impact assessment:** `1` row out of `4,527` test rows (`0.0221%`), plus `2` within-train normalized duplicate rows (`0.011%` of `18,107`). Impact on aggregate metrics is negligible; the existing split was left unmodified.

---

## Candidate Next Experiments
- Regularization strength sweep (`C`) for Logistic Regression with `class_weight="balanced"`
- Custom / damped class weights (e.g., interpolating between uniform and `"balanced"`) to trade minority recall against 4-star false-neutral errors
- Include `Title` text alongside `Review Text`
- LinearSVC or calibrated linear models vs Logistic Regression
- Probability threshold tuning for `neutral` / `negative` vs `positive`
- Grouped or near-duplicate-aware split (`StratifiedGroupKFold` on normalized text / near-duplicate clusters)
- Ordinal or rating-aware formulation exploiting the 1–5 star structure
