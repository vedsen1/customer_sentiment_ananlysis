"""Compare saved model pipelines using Phase 6 evaluation artifacts."""

import plotly.express as px
import pandas as pd
import streamlit as st

from app.dashboard_data import get_named_figure, get_named_report
from app.page_utils import (
    render_confusion_matrix,
    render_page_header,
    render_saved_figure,
)
MODEL_NAMES = ("Logistic Regression", "Multinomial Naive Bayes")
REPORT_KEYS = {
    "Logistic Regression": "logistic_regression",
    "Multinomial Naive Bayes": "naive_bayes",
}

render_page_header(
    "Model Comparison",
    "Compare both saved pipelines using the same held-out Phase 6 evaluation "
    "and training-only cross-validation reports.",
)

try:
    comparison = get_named_report("model_comparison")
    cross_validation = get_named_report("cross_validation")
    reports = {
        name: get_named_report(REPORT_KEYS[name]) for name in MODEL_NAMES
    }
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

selected_model = comparison.get("cross_validation_selected_model")
if selected_model == "Logistic Regression":
    st.success(
        "Logistic Regression is the current default: it had the higher "
        "training-only cross-validation macro F1 in Phase 6."
    )
else:
    st.info(
        f"Phase 6 recorded {selected_model or 'no selected model'} as the "
        "training-only cross-validation choice."
    )

overall_rows = []
for name in MODEL_NAMES:
    report = reports[name]["classification_report"]
    macro = report["macro avg"]
    weighted = report["weighted avg"]
    matrix = reports[name]["confusion_matrix"]
    error_count = int(
        sum(map(sum, matrix))
        - sum(matrix[index][index] for index in range(len(matrix)))
    )
    cv_macro_f1 = cross_validation["models"][name]["metrics"]["f1_macro"]["mean"]
    overall_rows.append(
        {
            "Model": name,
            "Accuracy": report["accuracy"],
            "Macro precision": macro["precision"],
            "Macro recall": macro["recall"],
            "Macro F1": macro["f1-score"],
            "Weighted F1": weighted["f1-score"],
            "CV macro F1": cv_macro_f1,
            "Test errors": error_count,
        }
    )

st.subheader("Held-out overall metrics")
overall = pd.DataFrame(overall_rows).set_index("Model")
st.dataframe(
    overall.style.format(
        {
            "Accuracy": "{:.3f}",
            "Macro precision": "{:.3f}",
            "Macro recall": "{:.3f}",
            "Macro F1": "{:.3f}",
            "Weighted F1": "{:.3f}",
            "CV macro F1": "{:.3f}",
            "Test errors": "{:,.0f}",
        }
    ),
    width="stretch",
)

chart_data = overall.reset_index().melt(
    id_vars="Model",
    value_vars=("Accuracy", "Macro F1", "Weighted F1"),
    var_name="Metric",
    value_name="Score",
)
overall_figure = px.bar(
    chart_data,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    title="Held-out aggregate scores",
    range_y=[0, 1],
)
overall_figure.update_layout(height=390)
st.plotly_chart(overall_figure, width="stretch")

per_class_rows = []
for name in MODEL_NAMES:
    report = reports[name]["classification_report"]
    for label in reports[name]["labels"]:
        per_class_rows.append(
            {
                "Model": name,
                "Sentiment": label.title(),
                "F1-score": report[label]["f1-score"],
            }
        )
per_class_figure = px.bar(
    pd.DataFrame(per_class_rows),
    x="Sentiment",
    y="F1-score",
    color="Model",
    barmode="group",
    category_orders={"Sentiment": ["Negative", "Neutral", "Positive"]},
    color_discrete_sequence=px.colors.qualitative.Set2,
    title="Per-class held-out F1",
    range_y=[0, 1],
)
per_class_figure.update_layout(height=390)
st.plotly_chart(per_class_figure, width="stretch")

confusion_columns = st.columns(2)
for column, name in zip(confusion_columns, MODEL_NAMES):
    with column:
        render_confusion_matrix(
            reports[name]["confusion_matrix"],
            f"{name} confusion matrix",
            reports[name]["labels"],
        )

st.subheader("Training-only cross-validation")
cv_rows = []
for name in MODEL_NAMES:
    for metric in ("accuracy", "f1_macro", "f1_weighted"):
        values = cross_validation["models"][name]["metrics"][metric]
        cv_rows.append(
            {
                "Model": name,
                "Metric": metric.replace("_", " ").title(),
                "Mean": values["mean"],
                "Standard deviation": values["standard_deviation"],
            }
        )
st.dataframe(
    pd.DataFrame(cv_rows).set_index(["Model", "Metric"]).style.format(
        {"Mean": "{:.4f}", "Standard deviation": "{:.4f}"}
    ),
    width="stretch",
)

st.subheader("Saved Phase 6 comparison figures")
figure_columns = st.columns(3)
for column, name, caption in zip(
    figure_columns,
    ("model_performance", "per_class_f1", "class_distribution"),
    ("Aggregate test performance", "Per-class F1", "Dataset class distribution"),
):
    with column:
        try:
            figure = get_named_figure(name)
        except FileNotFoundError as error:
            st.warning(str(error))
        else:
            render_saved_figure(figure, caption)

st.caption(
    "Every score is loaded from the generated Phase 6 reports. Cross-validation "
    "uses training data only; the held-out test data is for final reporting."
)
