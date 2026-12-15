
import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve
)

# Create results folder if it does not exist
os.makedirs("results", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("data/winequality-red.csv", sep=";")

# 2. Create binary target
df["good_quality"] = (df["quality"] >= 7).astype(int)

X = df.drop(columns=["quality", "good_quality"])
y = df["good_quality"]

# 3. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Define models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42,
        n_jobs=-1
    )
}

results = []
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 5. Train and evaluate each model
plt.figure(figsize=(8, 6))

for index, (name, model) in enumerate(models.items()):

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    # Print evaluation results
    print("\n", name)
    print("=" * 45)
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")
    print(f"ROC-AUC:   {roc_auc:.3f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)

    print("Confusion Matrix:")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Good", "Good"]
    )
    display.plot(ax=axes[index], colorbar=False)
    axes[index].set_title(name)

    # ROC curve
    fpr, tpr, thresholds = roc_curve(
        y_test, probabilities
    )
    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {roc_auc:.3f})"
    )

# 6. Save confusion matrices
plt.figure(1)
plt.tight_layout()
plt.savefig("results/confusion_matrices.png")
plt.close(plt.figure(1))

# 7. Save ROC curve
plt.figure(2)
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("results/roc_curve_comparison.png")
plt.close(plt.figure(2))

# 8. Save evaluation metrics
evaluation = pd.DataFrame(results)
evaluation.to_csv(
    "results/model_evaluation_metrics.csv",
    index=False
)

print("\nFINAL MODEL EVALUATION")
print(evaluation.to_string(index=False))

print("\nAll evaluation results saved successfully!")
# Evaluation metrics comparison graph
evaluation.set_index("Model").plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Classification Model Evaluation Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(title="Metrics")
plt.tight_layout()

plt.savefig("results/evaluation_metrics_comparison.png")
plt.show()