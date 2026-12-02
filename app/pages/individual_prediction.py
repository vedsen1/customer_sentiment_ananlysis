"""Interactive single-review sentiment prediction page."""

import plotly.graph_objects as go
import streamlit as st

from app.dashboard_data import get_pipeline
from app.page_utils import render_page_header, sentiment_color
from feedback_sentiment.config import SENTIMENT_LABELS
from feedback_sentiment.dashboard import predict_single_review


render_page_header(
    "Individual Sentiment Prediction",
    "Enter an unprocessed customer review. The dashboard applies the same "
    "cleaning and normalization used to prepare the saved model input.",
)

model_name = st.session_state.get("dashboard_model", "Logistic Regression")
st.caption(f"Selected model: **{model_name}**")

with st.form("single_review_form"):
    review = st.text_area(
        "Customer review",
        placeholder="For example: The fabric feels soft and the fit is flattering.",
        height=150,
        max_chars=10_000,
        help="Paste the original customer review; do not normalize it yourself.",
    )
    submitted = st.form_submit_button("Analyze review", type="primary")

if submitted:
    if not review.strip():
        st.warning("Enter a non-empty review before requesting a prediction.")
    else:
        try:
            pipeline = get_pipeline(model_name)
            result = predict_single_review(pipeline, review)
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
            sentiment = result["sentiment"]
            if sentiment not in SENTIMENT_LABELS:
                st.error(f"The saved model returned an unsupported label: {sentiment}")
            else:
                st.subheader("Prediction")
                st.metric("Predicted sentiment", sentiment.title())
                st.markdown(
                    (
                        f"<div class='prediction-result' style='border-left: 6px solid "
                        f"{sentiment_color(sentiment)};'>"
                        f"<strong style='color: {sentiment_color(sentiment)};'>"
                        f"{sentiment.title()}</strong> sentiment predicted "
                        f"by {model_name}.</div>"
                    ),
                    unsafe_allow_html=True,
                )
                probabilities = result["probabilities"]
                if probabilities is None:
                    st.info("This saved model does not provide class probabilities.")
                else:
                    figure = go.Figure(
                        go.Bar(
                            x=[probabilities[label] for label in SENTIMENT_LABELS],
                            y=[label.title() for label in SENTIMENT_LABELS],
                            orientation="h",
                            marker_color=[
                                sentiment_color(label) for label in SENTIMENT_LABELS
                            ],
                            text=[
                                f"{probabilities[label]:.1%}"
                                for label in SENTIMENT_LABELS
                            ],
                            textposition="auto",
                        )
                    )
                    figure.update_layout(
                        title="Model probability by sentiment",
                        xaxis={"title": "Probability", "range": [0, 1]},
                        yaxis={"title": ""},
                        height=300,
                        margin={"l": 10, "r": 15, "t": 55, "b": 35},
                    )
                    st.plotly_chart(figure, width="stretch")
                    st.caption(
                        "Displayed probabilities are model scores and have not "
                        "been calibrated for real-world certainty."
                    )
