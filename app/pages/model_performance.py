"""Show actual Phase 6 metrics for the selected saved model."""

import plotly.express as px
import pandas as pd
import streamlit as st

from app.dashboard_data import get_named_figure, get_named_report
from app.page_utils import (
    render_confusion_matrix,
    render_metric_row,
    render_page_header,
    render_saved_figure,
)


render_page_header(
    "Model Performance",
    "Held-out test metrics and training-only cross-validation values read from "
    "the generated Phase 6 evaluation reports.",
)

model_name = st.session_state.get("dashboard_model", "Logistic Regression")
report_key = (
    "logistic_regression"
    if model_name == "Logistic Regression"
    else "naive_bayes"
)

try:
    classification = get_named_report(report_key)
    cross_validation = get_named_report("cross_validation")
    comparison = get_named_report("model_comparison")
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

report = classification["classification_report"]
macro = report["macro avg"]
weighted = report["weighted avg"]
errors = comparison.get("error_analysis", {}).get(model_name, {}).get("error_count")
if errors is None:
    matrix = classification["confusion_matrix"]
    errors = int(sum(map(sum, matrix)) - sum(matrix[index][index] for index in range(len(matrix))))

st.subheader(model_name)
render_metric_row(
    [
        ("Test accuracy", f"{report['accuracy']:.1%}", None),
        ("Macro precision", f"{macro['precision']:.3f}", None),
        ("Macro recall", f"{macro['recall']:.3f}", None),
        ("Macro F1", f"{macro['f1-score']:.3f}", None),
        ("Weighted F1", f"{weighted['f1-score']:.3f}", None),
        ("Test errors", f"{errors:,}", None),
    ]
)

per_class = pd.DataFrame(
    {
        label.title(): {
            "Precision": report[label]["precision"],
            "Recall": report[label]["recall"],
            "F1-score": report[label]["f1-score"],
            "Support": int(report[label]["support"]),
        }
        for label in classification["labels"]
    }
).T
st.subheader("Per-class test performance")
st.dataframe(
    per_class.style.format(
        {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-score": "{:.3f}"}
    ),
    width="stretch",
)

left, right = st.columns([1.1, 1])
with left:
    render_confusion_matrix(
        classification["confusion_matrix"],
        f"{model_name} confusion matrix",
        classification["labels"],
    )
with right:
    st.subheader("Cross-validation on training data")
    model_cv = cross_validation["models"][model_name]["metrics"]
    cv_table = pd.DataFrame(
        {
            metric: {
                "Mean": values["mean"],
                "Standard deviation": values["standard_deviation"],
            }
            for metric, values in model_cv.items()
        }
    ).T
    st.dataframe(
        cv_table.style.format(
            {"Mean": "{:.4f}", "Standard deviation": "{:.4f}"}
        ),
        width="stretch",
    )
    metric_key = "f1_macro"
    fold_scores = model_cv[metric_key]["fold_scores"]
    fold_figure = px.line(
        x=list(range(1, len(fold_scores) + 1)),
        y=fold_scores,
        markers=True,
        labels={"x": "Training fold", "y": "Macro F1"},
        title="Macro F1 by training fold",
    )
    fold_figure.update_layout(yaxis={"range": [0, 1]}, height=300)
    st.plotly_chart(fold_figure, width="stretch")
    st.caption(
        f"{cross_validation['folds']}-fold stratified cross-validation; "
        f"training partition only (n={cross_validation['training_samples']:,})."
    )

st.subheader("Why interpret these scores carefully?")
left, right = st.columns(2)
with left:
    st.markdown(
        """
        **Macro F1** computes F1 separately for each sentiment class and then
        averages the scores equally. It is useful here because positive reviews
        are much more common than neutral or negative reviews.

        Neutral sentiment is difficult because 3-star labels are a proxy and
        often accompany mixed reviews containing both positive and critical
        language. The model learns review-level word patterns, not the
        full reviewer context or intent.
        """
    )
with right:
    st.warning(
        "Accuracy alone can be misleading: the dataset is strongly imbalanced "
        "toward positive reviews. A model can score well on accuracy while "
        "missing many neutral or negative reviews."
    )

st.subheader("Saved Phase 6 figures")
figure_columns = st.columns(3)
for column, name, caption in zip(
    figure_columns,
    (
        f"{'logistic_regression' if model_name == 'Logistic Regression' else 'naive_bayes'}_confusion_matrix",
        "cross_validation",
        "confidence",
    ),
    ("Confusion matrix", "Training-only cross-validation", "Prediction confidence"),
):
    with column:
        try:
            figure = get_named_figure(name)
        except FileNotFoundError as error:
            st.warning(str(error))
        else:
            render_saved_figure(figure, caption)
