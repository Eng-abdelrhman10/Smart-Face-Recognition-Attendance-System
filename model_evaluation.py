"""Evaluate the saved classifiers using the held-out test set."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "features_data.npz"
TRAINING_RESULTS_PATH = ROOT / "reports" / "training_results.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def save_confusion_matrix(cm, labels, title, output_path):
    """Save one model's confusion matrix as a labeled PNG."""
    fig_size = max(9, min(18, len(labels) * 0.22))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(title=title, xlabel="Predicted label", ylabel="True label")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test data not found: {DATA_PATH}. Run feature_extraction.py first."
        )

    data = np.load(DATA_PATH)
    X_test = data["X_test"]
    y_test = data["y_test"]
    class_names = data["class_names"] if "class_names" in data.files else None
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model_files = sorted(MODELS_DIR.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(
            f"No saved models found in {MODELS_DIR}. Run model_training.py first."
        )

    if not TRAINING_RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Cross-validation results not found: {TRAINING_RESULTS_PATH}. "
            "Run model_training.py first."
        )
    cv_results = pd.read_csv(TRAINING_RESULTS_PATH)
    if cv_results.empty or "Best CV F1-Macro" not in cv_results or "Model" not in cv_results:
        raise ValueError("training_results.csv does not contain model CV scores.")
    selected_model = str(
        cv_results.sort_values("Best CV F1-Macro", ascending=False).iloc[0]["Model"]
    )

    results = []
    report_sections = []
    confusion_matrices = {}

    for model_path in model_files:
        model_name = model_path.stem.replace("_", " ")
        model = joblib.load(model_path)
        y_pred = model.predict(X_test)

        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
            "F1-Score": f1_score(
                y_test, y_pred, average="macro", zero_division=0
            ),
        }
        results.append(metrics)

        labels = np.unique(np.concatenate((y_test, y_pred)))
        display_labels = [
            str(class_names[int(label)])
            if class_names is not None and 0 <= int(label) < len(class_names)
            else str(label)
            for label in labels
        ]
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        confusion_matrices[model_name] = (cm, display_labels)
        model_slug = model_path.stem.lower()
        save_confusion_matrix(
            cm,
            display_labels,
            f"Confusion Matrix - {model_name}",
            REPORTS_DIR / f"confusion_matrix_{model_slug}.png",
        )
        report_sections.append(
            f"{'=' * 72}\n{model_name}\n{'=' * 72}\n"
            + classification_report(
                y_test,
                y_pred,
                labels=labels,
                target_names=display_labels,
                zero_division=0,
            )
        )

    if selected_model not in confusion_matrices:
        raise ValueError(
            f"CV selected {selected_model!r}, but no matching saved model was found."
        )

    results_df = pd.DataFrame(results).sort_values(
        "F1-Score", ascending=False
    )
    results_df.to_csv(REPORTS_DIR / "evaluation_results.csv", index=False)
    (REPORTS_DIR / "classification_report.txt").write_text(
        "\n\n".join(report_sections), encoding="utf-8"
    )

    # Select the primary model from training CV, keeping the test set for evaluation.
    selected_cm, selected_labels = confusion_matrices[selected_model]
    save_confusion_matrix(
        selected_cm,
        selected_labels,
        f"Confusion Matrix - {selected_model}",
        REPORTS_DIR / "confusion_matrix.png",
    )

    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nModel selected by cross-validation: {selected_model}")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()
