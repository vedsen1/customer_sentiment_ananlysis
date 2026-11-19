"""Streamlit entry point for the Customer Feedback Sentiment dashboard."""

import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from feedback_sentiment.config import LOGISTIC_REGRESSION_PIPELINE_PATH


st.set_page_config(
    page_title="Customer Feedback Sentiment",
    page_icon=":material/rate_review:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: #f5f8fc;
        border: 1px solid #e4eaf2;
        border-radius: 0.8rem;
        padding: 1rem 1.1rem;
    }
    [data-testid="stMetricLabel"] {color: #526174;}
    div[data-testid="stSidebar"] {border-right: 1px solid #e8edf3;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Review sentiment")
st.sidebar.caption("Customer Feedback Sentiment Analysis")
st.sidebar.divider()
st.sidebar.selectbox(
    "Prediction model",
    ("Logistic Regression", "Multinomial Naive Bayes"),
    key="dashboard_model",
    help="Logistic Regression is the current Phase 6 baseline selected by training-only cross-validation.",
)
st.sidebar.caption(
    "Predictions use the saved Phase 5 pipelines. The dashboard never trains models."
)

navigation = st.navigation(
    [
        st.Page(
            "pages/overview.py",
            title="Project Overview",
            icon=":material/home:",
            default=True,
        ),
        st.Page(
            "pages/individual_prediction.py",
            title="Individual Sentiment Prediction",
            icon=":material/rate_review:",
        ),
        st.Page(
            "pages/batch_predictions.py",
            title="Batch Predictions",
            icon=":material/upload_file:",
        ),
        st.Page(
            "pages/dataset_exploration.py",
            title="Dataset Exploration",
            icon=":material/insights:",
        ),
        st.Page(
            "pages/model_performance.py",
            title="Model Performance",
            icon=":material/query_stats:",
        ),
        st.Page(
            "pages/model_comparison.py",
            title="Model Comparison",
            icon=":material/compare_arrows:",
        ),
    ]
)
navigation.run()
