"""Predict the credit-risk class for a new applicant."""

import argparse
import json
import math
from numbers import Real
from pathlib import Path
from typing import Mapping

import joblib
import pandas as pd

from src.data_preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
)


DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "random_forest.joblib"


def predict_applicant(
    applicant: Mapping[str, object],
    model_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, object]:
    """Predict an applicant's class and estimated probability of bad risk."""
    missing_features = set(FEATURE_COLUMNS) - set(applicant)
    unexpected_features = set(applicant) - set(FEATURE_COLUMNS)
    if missing_features or unexpected_features:
        raise ValueError(
            "Applicant data must contain exactly the 20 dataset feature names. "
            f"Missing: {sorted(missing_features)}; "
            f"unexpected: {sorted(unexpected_features)}."
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run `python -m src.train_model` first."
        )

    model = joblib.load(model_path)
    invalid_numeric = [
        feature
        for feature in NUMERIC_FEATURES
        if isinstance(applicant[feature], bool)
        or not isinstance(applicant[feature], Real)
        or not math.isfinite(applicant[feature])
    ]
    if invalid_numeric:
        raise ValueError(
            "Numeric applicant features must be finite numbers. "
            f"Invalid: {sorted(invalid_numeric)}."
        )

    preprocessor = model.named_steps["preprocessor"]
    categorical_encoder = preprocessor.named_transformers_[
        "categorical"
    ].named_steps["one_hot_encoder"]
    invalid_categories = {}
    for feature, allowed_values in zip(
        CATEGORICAL_FEATURES, categorical_encoder.categories_
    ):
        value = applicant[feature]
        if not isinstance(value, str) or value not in allowed_values:
            invalid_categories[feature] = value
    if invalid_categories:
        raise ValueError(
            "Categorical values must be strings present in the model's training "
            f"data. Invalid: {invalid_categories}."
        )

    applicant_frame = pd.DataFrame(
        [{feature: applicant[feature] for feature in FEATURE_COLUMNS}],
        columns=FEATURE_COLUMNS,
    )
    predicted_class = int(model.predict(applicant_frame)[0])
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The loaded model does not contain positive class 1.")
    bad_risk_probability = float(
        model.predict_proba(applicant_frame)[0][classes.index(1)]
    )

    return {
        "predicted_credit_risk": "Bad" if predicted_class == 1 else "Good",
        "bad_risk_probability": bad_risk_probability,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict credit risk from an applicant JSON file."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to a JSON object containing all 20 feature values.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Saved model file (default: {DEFAULT_MODEL_PATH}).",
    )
    arguments = parser.parse_args()

    with arguments.input.open(encoding="utf-8") as input_file:
        applicant = json.load(input_file)
    if not isinstance(applicant, dict):
        raise ValueError("The input JSON must be an object of feature names/values.")

    prediction = predict_applicant(applicant, arguments.model)
    print(json.dumps(prediction, indent=2))


if __name__ == "__main__":
    main()
