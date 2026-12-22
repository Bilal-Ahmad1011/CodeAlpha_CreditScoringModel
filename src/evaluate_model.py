"""Evaluate saved models and create comparison visualizations."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.data_preprocessing import (
    PROJECT_ROOT,
    TARGET_COLUMN,
    load_dataset,
    make_train_test_split,
)


MODEL_NAMES = ("logistic_regression", "decision_tree", "random_forest")
OUTPUTS_DIRECTORY = PROJECT_ROOT / "outputs"
METRICS_DIRECTORY = OUTPUTS_DIRECTORY / "metrics"
CONFUSION_MATRICES_DIRECTORY = OUTPUTS_DIRECTORY / "confusion_matrices"
ROC_CURVES_DIRECTORY = OUTPUTS_DIRECTORY / "roc_curves"
FEATURE_IMPORTANCE_DIRECTORY = OUTPUTS_DIRECTORY / "feature_importance"


def evaluate_models() -> pd.DataFrame:
    """Score each saved model against the same held-out test partition."""
    data = load_dataset()
    features = data.drop(columns=[TARGET_COLUMN])
    target = data[TARGET_COLUMN]
    _, X_test, _, y_test = make_train_test_split(features, target)

    for directory in (
        METRICS_DIRECTORY,
        CONFUSION_MATRICES_DIRECTORY,
        ROC_CURVES_DIRECTORY,
        FEATURE_IMPORTANCE_DIRECTORY,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    metrics_rows = []
    roc_plot, roc_axis = plt.subplots(figsize=(8, 6))

    for model_name in MODEL_NAMES:
        model_path = PROJECT_ROOT / "models" / f"{model_name}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found: {model_path}. "
                "Run `python -m src.train_model` first."
            )

        model = joblib.load(model_path)
        predictions = model.predict(X_test)
        class_labels = list(model.classes_)
        if 1 not in class_labels:
            raise ValueError(f"{model_name} does not contain positive class 1.")
        positive_class_index = class_labels.index(1)
        probabilities = model.predict_proba(X_test)[:, positive_class_index]

        metrics_rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1_score": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )

        matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
        matrix_plot, matrix_axis = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Good (0)", "Bad (1)"],
            yticklabels=["Good (0)", "Bad (1)"],
            ax=matrix_axis,
        )
        matrix_axis.set(
            title=f"{model_name.replace('_', ' ').title()} Confusion Matrix",
            xlabel="Predicted label",
            ylabel="Actual label",
        )
        matrix_plot.tight_layout()
        matrix_plot.savefig(
            CONFUSION_MATRICES_DIRECTORY / f"{model_name}.png", dpi=150
        )
        plt.close(matrix_plot)

        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, probabilities)
        roc_axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{model_name.replace('_', ' ').title()} "
            f"(AUC={metrics_rows[-1]['roc_auc']:.3f})",
        )

        if model_name in ("decision_tree", "random_forest"):
            save_feature_importance(model, model_name)

    roc_axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    roc_axis.set(
        title="ROC Curve Comparison",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    roc_axis.legend(loc="lower right")
    roc_plot.tight_layout()
    roc_plot.savefig(ROC_CURVES_DIRECTORY / "model_comparison.png", dpi=150)
    plt.close(roc_plot)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(METRICS_DIRECTORY / "model_metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nMetrics and plots saved under: {OUTPUTS_DIRECTORY}")
    return metrics


def save_feature_importance(model, model_name: str, top_n: int = 15) -> Path:
    """Plot the top encoded input features for a fitted tree-based pipeline."""
    classifier = model.named_steps["classifier"]
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = pd.Series(
        classifier.feature_importances_, index=feature_names
    ).sort_values(ascending=False)
    top_features = importances.head(top_n).sort_values()

    figure, axis = plt.subplots(figsize=(9, 7))
    sns.barplot(
        x=top_features.values,
        y=top_features.index,
        color="steelblue",
        ax=axis,
    )
    axis.set(
        title=f"Top Feature Importances: {model_name.replace('_', ' ').title()}",
        xlabel="Feature importance",
        ylabel="Encoded feature",
    )
    figure.tight_layout()
    output_path = FEATURE_IMPORTANCE_DIRECTORY / f"{model_name}.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def main() -> None:
    evaluate_models()


if __name__ == "__main__":
    main()
