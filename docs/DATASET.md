# Dataset: Women's E-Commerce Clothing Reviews

## Overview

| Field | Value |
|---|---|
| **Name** | Women's E-Commerce Clothing Reviews |
| **Source URL** | https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews |
| **Kaggle uploader** | nicapotato |
| **Licence** | CC0: Public Domain *as listed by third-party sources.* **You MUST verify the current licence on the Kaggle dataset page at download time.** |
| **Origin** | Customer reviews from an unnamed women's e-commerce clothing retailer |

---

## Expected Columns

The CSV contains the following columns (in order):

| Column | Description |
|---|---|
| *(unnamed index)* | Row index from the original export |
| `Clothing ID` | Integer identifier for the clothing item |
| `Age` | Reviewer's age |
| `Title` | Short review title (may be empty) |
| `Review Text` | Full review text — the primary NLP input |
| `Rating` | Star rating from 1 (worst) to 5 (best) |
| `Recommended IND` | Binary flag: 1 = reviewer recommends the item |
| `Positive Feedback Count` | Number of other customers who found the review helpful |
| `Division Name` | High-level product division |
| `Department Name` | Department within the division |
| `Class Name` | Fine-grained clothing class |

> **Note:** The raw CSV columns were checked programmatically during Phase 2. Its
> leading unnamed index column is discarded when the dataset is loaded.

---

## Manual Download Steps

1. Create a free account at [kaggle.com](https://www.kaggle.com) if you do not already have one.
2. Navigate to: https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews
3. Click **Download** (you may need to accept the dataset's terms).
4. Unzip the downloaded archive.
5. Copy the CSV file into the project at:

   ```
   data/raw/Womens Clothing E-Commerce Reviews.csv
   ```

> **Important:** The `data/raw/` folder is git-ignored. Do **not** commit the CSV to version control.

---

## Rating-to-Sentiment Mapping

Star ratings are mapped to sentiment labels as follows:

| Rating | Sentiment |
|---|---|
| 1 ⭐ | negative |
| 2 ⭐ | negative |
| 3 ⭐ | neutral |
| 4 ⭐ | positive |
| 5 ⭐ | positive |

> **Caveat:** This mapping is a *proxy* for true sentiment. A 3-star review can be genuinely mixed or neutral, and a 4- or 5-star review may still contain negative phrases. These labels are used as the training signal; their quality directly affects every downstream model.

---

## Dataset Statistics

The figures below were computed from the project's raw CSV by
`scripts/prepare_data.py` and `scripts/run_eda.py`.

| Cleaning measure | Rows |
|---|---:|
| Raw rows | 23,486 |
| Rows after cleaning | 22,634 |
| Removed: missing or whitespace-only review text | 845 |
| Removed: missing or invalid rating | 0 |
| Removed: duplicate review text (case/whitespace-insensitive) | 7 |
| Fully duplicated rows (informational; included in duplicate-text removals) | 1 |
| Duplicate-text groups with conflicting sentiment labels | 0 |

The cleaning arithmetic is consistent: 23,486 - 845 - 0 - 7 = 22,634.
Missing metadata is retained and filled with an empty title or `Unknown`
category; among the retained reviews, 2,966 titles and 13 values each in
Division, Department, and Class were filled.

| Sentiment label | Reviews | Percentage |
|---|---:|---:|
| Negative | 2,369 | 10.47% |
| Neutral | 2,823 | 12.47% |
| Positive | 17,442 | 77.06% |

The class imbalance ratio (largest class divided by smallest class) is
**7.36**. These labels are derived from star ratings and remain an imperfect
proxy for the language in each review.
