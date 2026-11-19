"""Project overview dashboard page."""

import streamlit as st

from app.dashboard_data import get_dataset, get_named_figure, get_named_report
from app.page_utils import render_metric_row, render_page_header, render_saved_figure
from feedback_sentiment.config import LABEL_COLUMN, MODEL_TEXT_COLUMN


render_page_header(
    "Customer Feedback Sentiment",
    "A practical NLP workflow for classifying clothing reviews into three sentiment groups.",
)

try:
    distribution = get_named_report("class_distribution")
    comparison = get_named_report("model_comparison")
    dataset = get_dataset()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()
except ValueError as error:
    st.error(str(error))
    st.stop()

render_metric_row(
    [
        ("Processed reviews", f"{len(dataset):,}", None),
        ("Sentiment classes", "3", "negative / neutral / positive"),
        ("Model text view", MODEL_TEXT_COLUMN, None),
        ("Current baseline", comparison["cross_validation_selected_model"], "CV macro F1"),
    ]
)

left, right = st.columns([1.2, 1])
with left:
    st.subheader("What this project demonstrates")
    st.markdown(
        """
        - Reproducible review cleaning and text normalization.
        - Lexicon sentiment baselines and train-fitted TF-IDF features.
        - Saved Naive Bayes and Logistic Regression pipelines.
        - Held-out evaluation, stratified cross-validation, and error analysis.
        - Interactive single-review and CSV batch prediction.
        """
    )
    st.info(
        "Predictions use the existing saved Phase 5 pipelines. The dashboard "
        "does not retrain models or alter the Phase 6 evaluation results."
    )
with right:
    st.subheader("Dataset sentiment mix")
    counts = distribution["counts"]
    st.dataframe(
        [
            {
                "Sentiment": label.title(),
                "Reviews": f"{counts[label]:,}",
                "Share": f"{distribution['percentages'][label]:.1f}%",
            }
            for label in ("negative", "neutral", "positive")
        ],
        hide_index=True,
        width="stretch",
    )

st.subheader("Held-out model snapshot")
try:
    performance_figure = get_named_figure("model_performance")
except FileNotFoundError as error:
    st.warning(str(error))
else:
    render_saved_figure(performance_figure, "Phase 6 held-out performance")

st.caption(
    f"Model input: {MODEL_TEXT_COLUMN}. Labels are rating-derived and are a "
    f"proxy for human sentiment; they may not capture every nuance in a review. "
    f"Dataset target column: {LABEL_COLUMN}."
)
