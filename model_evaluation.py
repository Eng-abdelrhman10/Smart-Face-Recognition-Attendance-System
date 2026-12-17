import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# Load Test Data
data = np.load("data/features_data.npz")

X_test = data["X_test"]
y_test = data["y_test"]

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)



# Load Trained Models
models = {
    "KNN": joblib.load("models/KNN.joblib"),
    "SVM": joblib.load("models/SVM.joblib"),
    "Decision Tree": joblib.load("models/Decision_Tree.joblib"),
    "Random Forest": joblib.load("models/Random_Forest.joblib"),
    "Logistic Regression": joblib.load("models/Logistic_Regression.joblib")
}

print("All models loaded successfully!")




# Evaluate All Models
evaluation_results = []

for name, model in models.items():

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    evaluation_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    print(f"\n{name} Evaluation:")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1-Score:", f1)


# Create Evaluation Results Table
results_df = pd.DataFrame(evaluation_results)

results_df = results_df.sort_values(
    by="F1-Score",
    ascending=False
).reset_index(drop=True)

print("\nFinal Evaluation Results:")
print(results_df)


# Save Evaluation Results
results_df.to_csv("reports/evaluation_results.csv", index=False)

print("\nEvaluation results saved successfully!")



# Select Best Model
best_model_name = results_df.iloc[0]["Model"]
best_model = models[best_model_name]

print("\nBest Model:", best_model_name)



# Generate Confusion Matrix
y_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, cmap="Blues", fmt="d")

plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.tight_layout()
plt.savefig("reports/confusion_matrix.png")
plt.show()




# Classification Report
report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save Classification Report
with open("reports/classification_report.txt", "w") as file:
    file.write(report)


# Load Feature Transformers
transformers = joblib.load("data/feature_transformers.joblib")

scaler = transformers["scaler"]
pca = transformers["pca"]

print("\nFeature transformers loaded successfully!")