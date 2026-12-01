
# AIML Assignment 8 - Breast Cancer Classification using Logistic Regression

## Aim

To use the Breast Cancer dataset from Scikit-learn to build a binary classification model using Logistic Regression and evaluate it using accuracy, confusion matrix, ROC curve and AUC score.

## Problem Statement

Use the breast cancer dataset from UCI repository or Scikit-learn datasets to build a binary classifier with Logistic Regression. Evaluate using accuracy, confusion matrix and ROC curve.

## Theory

### 1. Logistic Regression (Binary Classification)

Logistic Regression is a statistical method used for binary classification problems.

It models the probability that an input belongs to a particular class, such as malignant or benign tumor, using the logistic sigmoid function.

The output probability lies between 0 and 1.

### 2. When to Use Logistic Regression?

- When the dependent variable is binary.
- When we want to predict the probability of a class.
- When dealing with linearly separable classes.

### 3. Mathematics Behind Logistic Regression

**Linear Function:**

z = w0 + w1x1 + w2x2 + ... + wnxn

**Sigmoid Activation Function:**

sigma(z) = 1 / (1 + e^(-z))

The sigmoid function converts any real number into a probability between 0 and 1.

### 4. Evaluation Metrics

**Accuracy:**

Accuracy = (TP + TN) / (TP + TN + FP + FN)

It measures the proportion of correctly classified instances.

**Confusion Matrix:**

A table showing:
- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

**ROC Curve and AUC:**

The ROC curve shows the relationship between True Positive Rate and False Positive Rate at different classification thresholds.

AUC stands for Area Under the Curve. A value closer to 1 indicates better classification performance.

## Dataset Information

**Dataset Name:** Breast Cancer Wisconsin Dataset

**Dataset Source:** Scikit-learn

**Dataset Loading Function:** load_breast_cancer()

The dataset contains:
- 569 records
- 30 numerical features
- Two classes: Benign and Malignant

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Workflow

1. Import necessary libraries.
2. Load the Breast Cancer dataset.
3. Separate input features and target labels.
4. Split data into training and testing sets.
5. Standardize numerical features.
6. Train the Logistic Regression model.
7. Make predictions.
8. Calculate accuracy.
9. Display confusion matrix.
10. Plot ROC curve and calculate AUC.

## Project Structure

```text
AIML_Assignment_8_Logistic_Regression/
|
|-- main.py
|-- README.md
```

## Installation

Install the required libraries using:

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

## Execution

Run the program in VS Code terminal:

```bash
python main.py
```

## Expected Output

- First five records of the dataset.
- Dataset shape.
- Training and testing data shapes.
- Model training confirmation.
- Predicted values.
- Accuracy score.
- Confusion matrix.
- ROC curve.
- AUC score.

## Viva Questions and Answers

### Q1. Define binary classification and explain its importance in machine learning.

Binary classification is a machine learning technique used to classify data into two different categories.

Examples:
- Yes or No
- Spam or Not Spam
- Benign or Malignant

It is important because it helps predict outcomes where only two possible classes exist.

### Q2. What is Logistic Regression, and why is it suitable for binary classification?

Logistic Regression is a supervised machine learning algorithm used for classification.

It uses the sigmoid function to calculate the probability of an input belonging to a particular class.

It is suitable for binary classification because it produces probabilities between 0 and 1.

### Q3. What is the difference between malignant and benign tumors?

**Malignant Tumor:**
- Cancerous tumor.
- Can grow and spread to other parts of the body.
- Requires medical attention.

**Benign Tumor:**
- Non-cancerous tumor.
- Generally does not spread to other body parts.
- Usually grows more slowly.

### Q4. Why is the dataset divided into training and testing sets?

The dataset is divided into two parts to evaluate model performance.

- Training data: Used to teach the model.
- Testing data: Used to check how well the model predicts unseen data.

This helps evaluate whether the model can generalize to new data.

### Q5. Explain the purpose of train_test_split() in Scikit-learn.

`train_test_split()` divides a dataset into training and testing subsets.

Example:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Here:
- 80% data is used for training.
- 20% data is used for testing.
- random_state=42 ensures reproducible splitting.

### Q6. Explain the difference between fit(), transform(), and fit_transform().

**fit():**

Learns the required information from the training data.

Example: Learning the mean and standard deviation for scaling.

**transform():**

Uses the learned information to transform the data.

Example: Scaling values using the learned mean and standard deviation.

**fit_transform():**

Performs both fit and transform in one step.

It is commonly used on training data.

In this assignment, the Scikit-learn Pipeline automatically fits the StandardScaler on training data and applies the same transformation to testing data.

### Q7. What is the sigmoid function in Logistic Regression? Write its mathematical formula.

The sigmoid function converts a linear output into a probability between 0 and 1.

Formula:

sigma(z) = 1 / (1 + e^(-z))

Where:
- z = Linear combination of input features and weights.
- e = Mathematical constant.

A probability of 0.5 is commonly used as the classification threshold.

### Q8. What is a confusion matrix? Explain TP, TN, FP, and FN.

A confusion matrix is a table used to evaluate the performance of a classification model.

**True Positive (TP):** Model correctly predicts a malignant tumor as malignant.

**True Negative (TN):** Model correctly predicts a benign tumor as benign.

**False Positive (FP):** Model predicts a benign tumor as malignant.

**False Negative (FN):** Model predicts a malignant tumor as benign.

## Conclusion

In this experiment, we successfully built a binary classification model using Logistic Regression on the Breast Cancer dataset.

We evaluated the model using:
- Accuracy score.
- Confusion matrix.
- ROC curve and AUC score.

This experiment demonstrates how Logistic Regression can be used for binary classification problems such as disease detection.

## Author

**Name:** Prabhav

**Branch:** B.Tech Computer Science and Engineering

**University:** MIT ADT University, Pune

**Assignment:** 8
