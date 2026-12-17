import os
import numpy as np
import joblib
import pandas as pd

# Machine Learning Models
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

# Model Evaluation
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Hyperparameter Tuning
from sklearn.model_selection import GridSearchCV


# Loading Extracted Features

data = np.load("data/features_data.npz")

X_train = data["X_train"]
X_test = data["X_test"]

y_train = data["y_train"]
y_test = data["y_test"]

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# Defining Models and Parameters

models = {
    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "n_neighbors": [3, 5, 7],
            "weights": ["uniform", "distance"],
            "metric": ["euclidean", "manhattan"]
        }
    },

    "SVM": {
        "model": SVC(),
        "params": {
            "C": [1, 10, 100],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"]
        }
    },

    "Decision Tree": {
        "model": DecisionTreeClassifier(random_state=42),
        "params": {
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42,
            n_jobs=-1
        ),
        "params": {
            "n_estimators": [100, 200],
            "max_depth": [None, 20, 30],
            "min_samples_split": [2, 5],
            "max_features": ["sqrt", "log2"]
        }
    },

    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=3000,
            random_state=42
        ),
        "params": {
            "C": [0.1, 1, 10],
            "solver": ["lbfgs"],
            "class_weight": [None, "balanced"]
        }
    }
}

print("Number of Models:", len(models))
print("Models are ready for training!")



# Train All Models using GridSearchCV

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

best_models = {}
training_results = []

for name, config in models.items():

    print("\n" + "=" * 50)
    print("Training:", name)
    print("=" * 50)

    grid_search = GridSearchCV(
        estimator=config["model"],
        param_grid=config["params"],
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True
    )

    grid_search.fit(X_train, y_train)

    best_models[name] = grid_search.best_estimator_

    training_results.append({
        "Model": name,
        "Best CV F1-Macro": grid_search.best_score_,
        "Best Parameters": grid_search.best_params_
    })

    print("Best Parameters:", grid_search.best_params_)
    print("Best CV F1-Macro:", grid_search.best_score_)

print("\nAll Models Training Completed!")



# Training Results

results_df = pd.DataFrame(training_results)

results_df = results_df.sort_values(
    by="Best CV F1-Macro",
    ascending=False
).reset_index(drop=True)

print(results_df)
results_df.to_csv(
    "reports/training_results.csv",
    index=False
)

print("Training results saved successfully!")


# Save All Trained Models

for name, model in best_models.items():

    filename = name.replace(" ", "_") + ".joblib"

    joblib.dump(
        model,
        "models/" + filename
    )

    print(name, "saved successfully!")



# Check Saved Files

files = [
    "models/KNN.joblib",
    "models/SVM.joblib",
    "models/Decision_Tree.joblib",
    "models/Random_Forest.joblib",
    "models/Logistic_Regression.joblib",
    "data/feature_transformers.joblib"
]

for file in files:
    print(file, ":", "Exists" if os.path.exists(file) else "Missing")

