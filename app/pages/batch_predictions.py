"""CSV upload and batch sentiment prediction page."""

import plotly.express as px
import pandas as pd
import streamlit as st

from app.dashboard_data import get_pipeline
from app.page_utils import render_page_header
from feedback_sentiment.config import SENTIMENT_COLORS
from feedback_sentiment.dashboard import predict_uploaded_reviews


render_page_header(
    "Batch Predictions",
    "Upload a CSV, select the column containing original review text, and "
    "download a copy with sentiment predictions.",
)

model_name = st.session_state.get("dashboard_model", "Logistic Regression")
st.caption(f"Selected model: **{model_name}**")
uploaded_file = st.file_uploader(
    "Upload customer reviews as CSV",
    type=["csv"],
    help="The uploaded file is processed in memory and is not saved by the dashboard.",
)

if uploaded_file is not None:
    try:
        uploaded = pd.read_csv(uploaded_file)
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError, ValueError) as error:
        st.error(f"Could not read the uploaded CSV: {error}")
        st.stop()

    if uploaded.empty:
        st.error("The uploaded CSV contains no data rows.")
        st.stop()
    if len(uploaded.columns) == 0:
        st.error("The uploaded CSV does not contain any columns.")
        st.stop()

    st.write(f"Loaded **{len(uploaded):,} rows** and **{len(uploaded.columns)} columns**.")
    default_column = (
        uploaded.columns.get_loc("Review Text")
        if "Review Text" in uploaded.columns
        else 0
    )
    review_column = st.selectbox(
        "Review text column",
        options=list(uploaded.columns),
        index=default_column,
    )

    if st.button("Predict uploaded reviews", type="primary"):
        try:
            pipeline = get_pipeline(model_name)
            results, summary = predict_uploaded_reviews(
                uploaded,
                review_column,
                pipeline,
            )
        except FileNotFoundError as error:
            st.error(str(error))
        except LookupError:
            st.error(
                "A required NLTK tokenizer, POS tagger, stopword, or WordNet "
                r"resource is unavailable. Run scripts\setup_nltk.py and try again."
            )
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["batch_prediction_results"] = results
            st.session_state["batch_prediction_summary"] = summary
            st.session_state["batch_prediction_model"] = model_name

if "batch_prediction_results" in st.session_state:
    results = st.session_state["batch_prediction_results"]
    summary = st.session_state["batch_prediction_summary"]
    prior_model = st.session_state["batch_prediction_model"]
    if prior_model != model_name:
        st.info(
            f"These displayed results were produced with {prior_model}. "
            "Run prediction again to use the newly selected model."
        )
    st.subheader("Prediction results")
    left, right = st.columns(2)
    left.metric("Predicted reviews", f"{summary['valid_rows']:,}")
    right.metric("Skipped rows", f"{summary['invalid_rows']:,}")
    if summary["invalid_rows"]:
        st.warning(
            "Missing, blank, or non-text review values were preserved in the "
            "download and marked as not predicted."
        )
    st.dataframe(results, hide_index=True, width="stretch")

    prediction_column = summary["prediction_column"]
    predicted = results.loc[
        results[prediction_column].ne("Not predicted"), prediction_column
    ]
    if not predicted.empty:
        counts = predicted.value_counts().reindex(
            ("negative", "neutral", "positive"), fill_value=0
        )
        figure = px.bar(
            x=[label.title() for label in counts.index],
            y=counts.values,
            color=list(counts.index),
            color_discrete_map=SENTIMENT_COLORS,
            labels={"x": "Predicted sentiment", "y": "Reviews", "color": "Sentiment"},
            title="Predicted sentiment distribution",
        )
        figure.update_layout(showlegend=False, height=360)
        st.plotly_chart(figure, width="stretch")

    st.download_button(
        "Download predictions as CSV",
        data=results.to_csv(index=False).encode("utf-8-sig"),
        file_name="sentiment_predictions.csv",
        mime="text/csv",
        type="primary",
    )
    st.caption(
        "All original columns and rows are retained; prediction fields are added "
        "using new column names if the uploaded file already has matching names."
    )
