"""Shared visual helpers for dashboard pages."""

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from feedback_sentiment.config import SENTIMENT_COLORS, SENTIMENT_LABELS


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent title and short page description."""
    st.title(title)
    st.caption(subtitle)


def render_confusion_matrix(
    matrix: list[list[int]],
    title: str,
    labels: list[str] | None = None,
) -> None:
    """Show an annotated confusion matrix from a saved evaluation report."""
    class_labels = labels or SENTIMENT_LABELS
    figure = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[label.title() for label in class_labels],
            y=[label.title() for label in class_labels],
            text=matrix,
            texttemplate="%{text}",
            colorscale="Blues",
            colorbar={"title": "Reviews"},
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>Reviews %{z}<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        xaxis_title="Predicted sentiment",
        yaxis_title="Actual sentiment",
        yaxis={"autorange": "reversed"},
        height=390,
        margin={"l": 25, "r": 15, "t": 55, "b": 35},
    )
    st.plotly_chart(figure, width="stretch")


def render_saved_figure(
    figure_bytes: bytes | None,
    caption: str,
) -> None:
    """Display an existing Phase 6 figure, or report its absence."""
    if figure_bytes is None:
        st.info(f"{caption} is unavailable. Re-run the Phase 6 evaluation script.")
        return
    st.image(figure_bytes, caption=caption, width="stretch")


def render_metric_row(metrics: list[tuple[str, Any, str | None]]) -> None:
    """Render a responsive row of Streamlit metric cards."""
    columns = st.columns(len(metrics))
    for column, (label, value, delta) in zip(columns, metrics):
        column.metric(label, value, delta)


def sentiment_color(label: str) -> str:
    """Return the shared project color for a sentiment label."""
    return SENTIMENT_COLORS.get(label, "#526174")
