"""Cached access to saved dashboard resources."""

from pathlib import Path
from typing import Any

import streamlit as st
import pandas as pd
from sklearn.pipeline import Pipeline

from feedback_sentiment.dashboard import (
    DASHBOARD_FIGURES,
    DASHBOARD_REPORTS,
    load_dashboard_dataset,
    load_dashboard_figure,
    load_dashboard_json,
    load_dashboard_pipeline,
)


@st.cache_resource(show_spinner="Loading saved sentiment model...")
def get_pipeline(model_name: str) -> Pipeline:
    """Cache loaded pipelines without fitting or modifying them."""
    return load_dashboard_pipeline(model_name)


@st.cache_data(show_spinner="Loading the processed review dataset...")
def get_dataset() -> pd.DataFrame:
    """Cache the project's existing preprocessed review data."""
    return load_dashboard_dataset()


@st.cache_data(show_spinner=False)
def get_report(report_path: str) -> dict[str, Any]:
    """Cache a parsed JSON evaluation report by its configured path."""
    return load_dashboard_json(Path(report_path))


@st.cache_data(show_spinner=False)
def get_figure(figure_path: str) -> bytes:
    """Cache bytes from an existing evaluation figure."""
    return load_dashboard_figure(Path(figure_path))


def get_named_report(report_name: str) -> dict[str, Any]:
    """Load a report by its configured dashboard name."""
    if report_name not in DASHBOARD_REPORTS:
        raise ValueError(f"Unknown dashboard report: {report_name}")
    return get_report(str(DASHBOARD_REPORTS[report_name]))


def get_named_figure(figure_name: str) -> bytes:
    """Load a saved evaluation figure by its configured dashboard name."""
    if figure_name not in DASHBOARD_FIGURES:
        raise ValueError(f"Unknown dashboard figure: {figure_name}")
    return get_figure(str(DASHBOARD_FIGURES[figure_name]))
