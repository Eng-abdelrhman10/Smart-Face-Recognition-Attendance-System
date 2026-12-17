"""Tune, train, and save the five HOG/LBP classifiers."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent


def main():
    data_path = ROOT / "data" / "features_data.npz"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Feature data not found: {data_path}. Run feature_extraction.py first."
        )

    with np.load(data_path) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
    print("Training data:", X_train.shape, y_train.shape)

    models = {
        "KNN": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7],
                "weights": ["uniform", "distance"],
                "metric": ["euclidean", "manhattan"],
            },
        ),
        "SVM": (
            SVC(),
            {
                "C": [1, 10, 100],
                "kernel": ["rbf", "linear"],
                "gamma": ["scale", "auto"],
            },
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "criterion": ["gini", "entropy"],
                "max_depth": [None, 10, 20, 30],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 20, 30],
                "min_samples_split": [2, 5],
                "max_features": ["sqrt", "log2"],
            },
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, random_state=42),
            {
                "C": [0.1, 1, 10],
                "solver": ["lbfgs"],
                "class_weight": [None, "balanced"],
            },
        ),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    models_dir = ROOT / "models"
    reports_dir = ROOT / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    training_results = []
    for name, (estimator, parameters) in models.items():
        print(f"\nTraining {name}...")
        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameters,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            refit=True,
        )
        search.fit(X_train, y_train)
        model_path = models_dir / f"{name.replace(' ', '_')}.joblib"
        joblib.dump(search.best_estimator_, model_path)
        training_results.append(
            {
                "Model": name,
                "Best CV F1-Macro": search.best_score_,
                "Best Parameters": search.best_params_,
            }
        )
        print(f"Best CV F1-Macro: {search.best_score_:.4f}")
        print(f"Saved: {model_path}")

    results_df = pd.DataFrame(training_results).sort_values(
        "Best CV F1-Macro", ascending=False
    )
    results_df.to_csv(reports_dir / "training_results.csv", index=False)
    print("\nTraining results:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
