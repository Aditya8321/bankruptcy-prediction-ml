# Bankruptcy Prediction Using Machine Learning

## Overview

This project builds a bankruptcy prediction model using financial ratio data.  
The dataset contains 4,818 firms and 64 financial features (X1–X64), with a binary target variable:

- 0 → Non-bankrupt
- 1 → Bankrupt

The goal is to predict the probability of bankruptcy using supervised machine learning.

---

## Data Summary

- Observations: 4,818
- Features: 64 financial variables
- Target: Bankrupt (binary)
- Train/Test Split: 80% / 20%
- Class Imbalance Ratio (Non-Bankrupt : Bankrupt) ≈ 14.6 : 1

---

## Feature Engineering & Selection

The following preprocessing steps were applied:

1. Removed ID column
2. Converted all predictors to numeric
3. Median imputation for missing values
4. Standardization (center + scale)
5. Removed near-zero variance features
6. Removed highly correlated features (cutoff = 0.90)

Result:
- 30 correlated features removed
- Final feature count: 34

---

## Models Implemented

Three models were trained using 5-fold cross-validation:

1. Logistic Regression
2. LASSO (L1 Regularized Logistic Regression)
3. Random Forest

Evaluation metrics:
- AUC (Area Under ROC Curve)
- Accuracy
- Precision
- Recall
- F1 Score

---

## Model Performance (Test Set)

| Model          | AUC   | Accuracy | Precision | Recall | F1 Score |
|---------------|-------|----------|----------|--------|----------|
| Logistic      | 0.807 | 0.937    | 0.500    | 0.115  | 0.187    |
| LASSO         | 0.767 | 0.936    | 0.333    | 0.016  | 0.031    |
| Random Forest | 0.906 | 0.943    | 0.615    | 0.262  | 0.368    |

---

## Interpretation

### 1️⃣ Random Forest
- Best overall performer
- Highest AUC (0.906)
- Best recall and F1 score
- Strong nonlinear learning capability

### 2️⃣ Logistic Regression
- Good baseline model
- Strong AUC (0.807)
- Low recall due to class imbalance

### 3️⃣ LASSO
- Performs feature selection
- More conservative predictions
- Lowest recall among models

---

## Key Observations

- The dataset is highly imbalanced.
- Accuracy is high (~94%) but misleading due to imbalance.
- Recall is the most critical metric in bankruptcy prediction.
- Random Forest captures nonlinear relationships better than linear models.

---

## ROC Curve Analysis

The ROC curve shows:

- Random Forest dominates across most thresholds.
- Logistic regression performs moderately well.
- LASSO underperforms in discrimination ability.

ROC plot saved as:
Plots/ROC_Curves.png

---

## Business Interpretation

In bankruptcy prediction:

- False Negatives (missed bankruptcies) are costly.
- Recall is more important than accuracy.
- Random Forest provides the best trade-off.

This model can be used as a Probability of Default (PD) estimator.

---

## How to Run

From terminal:
Rscript main.R


Outputs:
- `model_comparison_results.csv`
- `Plots/ROC_Curves.png`

---

## Future Improvements

- Threshold optimization (maximize F1 or Recall)
- SMOTE or class-weight adjustment
- XGBoost with stabilized CV
- SHAP value interpretation
- Convert to credit scoring model
- Deploy as REST API

---

## Technologies Used

- R
- caret
- glmnet
- ranger
- pROC
- ggplot2

---

## Author

Aditya Amit Shah  
MS Financial Engineering  
NYU Tandon School of Engineering

---
