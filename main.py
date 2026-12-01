
# AIML Assignment 8
# Breast Cancer Classification using Logistic Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# Step 1: Load the Breast Cancer dataset

data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)

# Convert target:
# 0 = Benign
# 1 = Malignant

y = (data.target == 0).astype(int)

print("FIRST FIVE RECORDS:")
print(X.head())

print("\nDataset Shape:", X.shape)

print("\nTarget Classes:")
print("0 = Benign")
print("1 = Malignant")

# Step 2: Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Step 3: Standardize and train Logistic Regression

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=10000)
)

model.fit(X_train, y_train)

print("\nLogistic Regression model trained successfully!")

# Step 4: Make predictions

y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

print("\nPREDICTED VALUES:")
print(y_pred[:10])

# Step 5: Calculate accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")

# Step 6: Display confusion matrix

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

print("\nCONFUSION MATRIX:")
print(cm)

cm_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Benign", "Malignant"]
)

cm_display.plot(cmap="Blues")
plt.title("Confusion Matrix - Logistic Regression")
plt.tight_layout()
plt.show()

# Step 7: Plot ROC Curve and calculate AUC

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc_score = roc_auc_score(y_test, y_prob)

print("\nROC AUC SCORE:")
print(f"{auc_score:.4f}")

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {auc_score:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Breast Cancer Classification")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Final result

print("\nASSIGNMENT COMPLETED SUCCESSFULLY!")
print("Model: Logistic Regression")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"AUC Score: {auc_score:.4f}")
