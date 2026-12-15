
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Create results folder
os.makedirs("results", exist_ok=True)

# Load cleaned dataset
df = pd.read_csv("data/winequality_cleaned.csv")

# Separate features and target
X = df.drop("quality", axis=1)
y = df["quality"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

# Create and train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nLINEAR REGRESSION RESULTS")
print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# Actual vs Predicted graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Wine Quality")
plt.ylabel("Predicted Wine Quality")
plt.title("Linear Regression: Actual vs Predicted")
plt.savefig("results/linear_regression.png")
plt.show()

print("\nLinear Regression completed successfully!")

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Create binary classification target
y_class = (df["quality"] >= 7).astype(int)

# Split features and classification target
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_class,
    test_size=0.20,
    random_state=42,
    stratify=y_class
)

# Create Logistic Regression pipeline
log_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

# Train the model
log_model.fit(X_train, y_train)

# Make predictions
y_pred_class = log_model.predict(X_test)

# Evaluate model
print("\nLOGISTIC REGRESSION RESULTS")

print("Accuracy:", round(accuracy_score(y_test, y_pred_class), 3))
print("Precision:", round(precision_score(y_test, y_pred_class, zero_division=0), 3))
print("Recall:", round(recall_score(y_test, y_pred_class, zero_division=0), 3))
print("F1 Score:", round(f1_score(y_test, y_pred_class, zero_division=0), 3))

print("\nClassification Report:")
print(classification_report(y_test, y_pred_class, zero_division=0))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_class)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Good", "Good"],
    yticklabels=["Not Good", "Good"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Logistic Regression Confusion Matrix")
plt.tight_layout()
plt.savefig("results/logistic_regression.png")
plt.show()

print("\nLogistic Regression completed successfully!")

# =====================================
# MODEL COMPARISON
# =====================================

comparison = pd.DataFrame({
    "Model": ["Linear Regression", "Logistic Regression"],
    "Evaluation Metric": ["R2 Score", "Accuracy"],
    "Score": [
        r2,
        accuracy_score(y_test, y_pred_class)
    ]
})

print("\nMODEL COMPARISON")
print(comparison)

# Save comparison results
comparison.to_csv("results/model_comparison.csv", index=False)

print("\nModel comparison saved successfully!")
