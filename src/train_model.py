"""Train and save the project's three credit-risk classification models."""

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data_preprocessing import (
    PROJECT_ROOT,
    TARGET_COLUMN,
    build_preprocessor,
    load_dataset,
    make_train_test_split,
)


MODELS_DIRECTORY = PROJECT_ROOT / "models"


def create_models() -> dict[str, Pipeline]:
    """Build a preprocessing-and-model pipeline for each required algorithm."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=5, min_samples_leaf=5, random_state=42
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=2,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def train_models() -> list[Path]:
    """Fit the models on the training partition and save them in models/."""
    data = load_dataset()
    features = data.drop(columns=[TARGET_COLUMN])
    target = data[TARGET_COLUMN]
    X_train, _, y_train, _ = make_train_test_split(features, target)

    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    saved_paths = []
    for model_name, model in create_models().items():
        model.fit(X_train, y_train)
        model_path = MODELS_DIRECTORY / f"{model_name}.joblib"
        joblib.dump(model, model_path)
        saved_paths.append(model_path)
        print(f"Saved trained model: {model_path}")
    return saved_paths


def main() -> None:
    train_models()


if __name__ == "__main__":
    main()
