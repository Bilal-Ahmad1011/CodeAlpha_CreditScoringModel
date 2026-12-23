"""Streamlit interface for the saved Random Forest credit-risk model."""

import math
from numbers import Real
from pathlib import Path

import joblib
import streamlit as st

from src.data_preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from src.predict import DEFAULT_MODEL_PATH, predict_applicant


st.set_page_config(
    page_title="Credit Risk Estimator",
    page_icon="📊",
    layout="wide",
)

FEATURE_LABELS = {
    "checking_account_status": "Checking account status",
    "duration_months": "Credit duration (months)",
    "credit_history": "Credit history",
    "purpose": "Credit purpose",
    "credit_amount": "Credit amount",
    "savings_account": "Savings account or bonds",
    "employment_since": "Employment duration",
    "installment_rate": "Installment rate",
    "personal_status_sex": "Personal status / sex category",
    "other_debtors": "Other debtors or guarantors",
    "residence_since": "Residence duration level",
    "property": "Property category",
    "age": "Age (years)",
    "other_installment_plans": "Other installment plans",
    "housing": "Housing category",
    "existing_credits": "Existing credits at this bank",
    "job": "Job category",
    "people_liable": "People supported",
    "telephone": "Telephone category",
    "foreign_worker": "Foreign-worker category",
}

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
    .hero {
        padding: 1.8rem 2rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #10243a 0%, #174e67 100%);
        color: #ffffff;
        margin-bottom: 1.3rem;
    }
    .hero h1 {color: #ffffff; margin: 0.3rem 0 0.5rem 0;}
    .hero p {color: #e4f0f5; margin-bottom: 0;}
    .eyebrow {
        color: #a7e1d1;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.78rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Credit scoring · educational demo</div>
      <h1>Credit Risk Estimator</h1>
      <p>Enter the applicant details below to see the saved Random Forest model's estimate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "For learning and demonstration only. This historical model is not suitable "
    "for real lending or other consequential decisions."
)

if not DEFAULT_MODEL_PATH.is_file():
    st.error(
        f"The trained Random Forest model was not found at "
        f"`{DEFAULT_MODEL_PATH}`. From the project root, run "
        "`python -m src.train_model`, then restart this app."
    )
    st.stop()


@st.cache_resource
def load_saved_model(model_path: str):
    """Load the already-trained pipeline once; never fit or retrain it."""
    return joblib.load(Path(model_path))


model = load_saved_model(str(DEFAULT_MODEL_PATH))
preprocessor = model.named_steps["preprocessor"]
categorical_encoder = preprocessor.named_transformers_[
    "categorical"
].named_steps["one_hot_encoder"]
category_options = {
    feature: [str(value) for value in values]
    for feature, values in zip(CATEGORICAL_FEATURES, categorical_encoder.categories_)
}
numeric_pipeline = preprocessor.named_transformers_["numeric"]
numeric_defaults = {
    feature: max(0, int(round(value)))
    for feature, value in zip(
        NUMERIC_FEATURES,
        numeric_pipeline.named_steps["imputer"].statistics_,
    )
}

st.subheader("Applicant information")
st.caption(
    "Complete all 20 fields. Category dropdown choices are read directly from "
    "the saved model's fitted encoder."
)

with st.form("applicant_form"):
    numeric_column, category_column = st.columns(2, gap="large")
    applicant = {}

    with numeric_column:
        st.markdown("#### Numeric features")
        for feature in NUMERIC_FEATURES:
            applicant[feature] = st.number_input(
                FEATURE_LABELS[feature],
                min_value=0,
                value=numeric_defaults[feature],
                step=1,
                help=f"Non-negative numeric value for `{feature}`.",
            )

    with category_column:
        st.markdown("#### Categorical features")
        for feature in CATEGORICAL_FEATURES:
            applicant[feature] = st.selectbox(
                FEATURE_LABELS[feature],
                options=category_options[feature],
                help=(
                    f"Choose a category code observed by the saved model "
                    f"for `{feature}`."
                ),
            )

    submitted = st.form_submit_button(
        "Estimate credit risk",
        type="primary",
        use_container_width=True,
    )

if submitted:
    invalid_numeric = [
        feature
        for feature in NUMERIC_FEATURES
        if isinstance(applicant[feature], bool)
        or not isinstance(applicant[feature], Real)
        or not math.isfinite(applicant[feature])
        or applicant[feature] < 0
    ]
    if invalid_numeric:
        st.error(
            "Numeric fields must contain finite, non-negative values. "
            f"Please check: {', '.join(invalid_numeric)}."
        )
    else:
        try:
            prediction = predict_applicant(applicant, DEFAULT_MODEL_PATH)
        except FileNotFoundError as error:
            st.error(
                f"{error} Train the models with `python -m src.train_model` "
                "and restart the app."
            )
        except ValueError as error:
            st.error(f"Please review the applicant information: {error}")
        else:
            is_bad_credit = prediction["predicted_credit_risk"] == "Bad"
            if is_bad_credit:
                st.error("### Bad Credit")
                st.write(
                    "The saved model predicts the **Bad** class for these inputs."
                )
            else:
                st.success("### Good Credit")
                st.write(
                    "The saved model predicts the **Good** class for these inputs."
                )

            probability = float(prediction["bad_risk_probability"])
            st.metric(
                "Predicted bad-credit probability",
                f"{probability:.1%}",
            )
            st.progress(probability)
            st.caption(
                "This is the model's estimated probability for class 1 "
                "(bad credit risk), not a guarantee or a real-world credit decision."
            )

st.divider()
st.caption(
    "Model: saved Random Forest · Target classes: 0 = Good, 1 = Bad · "
    "The app loads the existing model and does not train on startup."
)
