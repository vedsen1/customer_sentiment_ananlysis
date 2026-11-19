"""Explore the actual processed review dataset."""

import plotly.express as px
import pandas as pd
import streamlit as st

from app.dashboard_data import get_dataset, get_named_figure
from app.page_utils import render_page_header, render_saved_figure
from feedback_sentiment.config import (
    LABEL_COLUMN,
    RATING_COLUMN,
    SENTIMENT_COLORS,
    SENTIMENT_LABELS,
    TEXT_COLUMN,
)


render_page_header(
    "Dataset Exploration",
    "Explore the saved, preprocessed review data and its existing "
    "rating-derived sentiment labels.",
)

try:
    dataset = get_dataset()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

required_columns = (TEXT_COLUMN, RATING_COLUMN, LABEL_COLUMN)
missing_columns = [column for column in required_columns if column not in dataset]
if missing_columns:
    st.error(
        "The processed dataset is missing required exploration columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

data = dataset.loc[:, list(required_columns)].copy()
data[RATING_COLUMN] = pd.to_numeric(data[RATING_COLUMN], errors="coerce")
data = data.dropna(subset=[RATING_COLUMN, LABEL_COLUMN])
data["Review word count"] = (
    data[TEXT_COLUMN].fillna("").astype(str).str.split().str.len()
)

counts = data[LABEL_COLUMN].value_counts().reindex(SENTIMENT_LABELS, fill_value=0)
metrics = st.columns(4)
metrics[0].metric("Reviews", f"{len(data):,}")
metrics[1].metric("Positive", f"{counts['positive']:,}")
metrics[2].metric("Neutral", f"{counts['neutral']:,}")
metrics[3].metric("Negative", f"{counts['negative']:,}")

left, right = st.columns(2)
with left:
    sentiment_figure = px.pie(
        names=[label.title() for label in counts.index],
        values=counts.values,
        color=list(counts.index),
        color_discrete_map=SENTIMENT_COLORS,
        hole=0.56,
        title="Overall sentiment distribution",
    )
    sentiment_figure.update_layout(height=390)
    st.plotly_chart(sentiment_figure, width="stretch")
with right:
    rating_counts = (
        data[RATING_COLUMN]
        .astype(int)
        .value_counts()
        .reindex(range(1, 6), fill_value=0)
    )
    rating_figure = px.bar(
        x=rating_counts.index,
        y=rating_counts.values,
        labels={"x": "Star rating", "y": "Reviews"},
        title="Rating distribution",
        color=rating_counts.index.astype(str),
        color_discrete_sequence=px.colors.sequential.Blues[-5:],
    )
    rating_figure.update_layout(showlegend=False, xaxis={"dtick": 1}, height=390)
    st.plotly_chart(rating_figure, width="stretch")

left, right = st.columns(2)
with left:
    length_figure = px.box(
        data,
        x=LABEL_COLUMN,
        y="Review word count",
        color=LABEL_COLUMN,
        category_orders={LABEL_COLUMN: SENTIMENT_LABELS},
        color_discrete_map=SENTIMENT_COLORS,
        points=False,
        title="Review length by sentiment",
        labels={LABEL_COLUMN: "Sentiment"},
    )
    length_figure.update_layout(showlegend=False, height=410)
    st.plotly_chart(length_figure, width="stretch")
with right:
    rating_sentiment = (
        data.groupby([RATING_COLUMN, LABEL_COLUMN], observed=False)
        .size()
        .rename("Reviews")
        .reset_index()
    )
    rating_sentiment_figure = px.bar(
        rating_sentiment,
        x=RATING_COLUMN,
        y="Reviews",
        color=LABEL_COLUMN,
        category_orders={LABEL_COLUMN: SENTIMENT_LABELS},
        color_discrete_map=SENTIMENT_COLORS,
        labels={RATING_COLUMN: "Star rating", LABEL_COLUMN: "Sentiment"},
        title="Rating versus sentiment",
    )
    rating_sentiment_figure.update_layout(
        barmode="stack",
        xaxis={"dtick": 1},
        height=410,
    )
    st.plotly_chart(rating_sentiment_figure, width="stretch")

st.subheader("Phase 6 class distribution")
try:
    phase6_figure = get_named_figure("class_distribution")
except FileNotFoundError as error:
    st.warning(str(error))
else:
    render_saved_figure(phase6_figure, "Saved evaluation dataset distribution")

st.caption(
    "Sentiment labels are derived from ratings: 1-2 stars are negative, "
    "3 stars neutral, and 4-5 stars positive. This is a label proxy, not a "
    "manual annotation of every sentence."
)
