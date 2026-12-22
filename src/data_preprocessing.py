"""Download, load, and prepare the German Credit dataset."""

from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "german.data"
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "statlog/german/german.data"
)
TARGET_COLUMN = "credit_risk"

FEATURE_COLUMNS = (
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_since",
    "installment_rate",
    "personal_status_sex",
    "other_debtors",
    "residence_since",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "people_liable",
    "telephone",
    "foreign_worker",
)

NUMERIC_FEATURES = (
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age",
    "existing_credits",
    "people_liable",
)

CATEGORICAL_FEATURES = tuple(
    column for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES
)


def download_dataset(destination: Path = RAW_DATA_PATH) -> Path:
    """Download the original whitespace-separated dataset from UCI."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(DATASET_URL, timeout=30) as response:
        destination.write_bytes(response.read())
    return destination


def load_dataset(
    path: Path = RAW_DATA_PATH, download_if_missing: bool = True
) -> pd.DataFrame:
    """Load the original dataset and map good/bad labels to 0/1."""
    if not path.exists():
        if not download_if_missing:
            raise FileNotFoundError(
                f"Dataset not found at {path}. Download it from {DATASET_URL}."
            )
        download_dataset(path)

    column_names = [*FEATURE_COLUMNS, "original_class"]
    data = pd.read_csv(path, sep=r"\s+", header=None, names=column_names)
    if data.empty or data.shape[1] != len(column_names):
        raise ValueError(
            "The dataset must contain 20 applicant features and one class column."
        )

    original_labels = pd.to_numeric(data["original_class"], errors="raise")
    unexpected_labels = set(original_labels.unique()) - {1, 2}
    if unexpected_labels:
        raise ValueError(
            f"Unexpected original class labels: {sorted(unexpected_labels)}"
        )

    data[TARGET_COLUMN] = original_labels.map({1: 0, 2: 1}).astype("int8")
    return data.drop(columns=["original_class"])


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing steps to be fitted on training data only."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot_encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ]
    )


def make_train_test_split(features, target):
    """Create the reproducible stratified split shared by training/evaluation."""
    return train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )
