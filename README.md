# Fraud Detection & Credit Default Prediction

A modular Python machine learning pipeline that predicts loan defaults by comparing an interpretable baseline (**Logistic Regression**) against an ensemble model (**Random Forest**). It addresses severe class imbalance using **SMOTE** and incorporates domain-specific financial feature engineering.

## Research Objective & Hypotheses

To examine the influence of socio-economic, financial, and engineered variables on the likelihood of loan default (`Default`: `1 = Default`, `0 = No Default`).

- **Null Hypothesis ($H_0$):** There is no significant relationship between the independent variables and the likelihood of loan default.
- **Alternative Hypothesis ($H_1$):** At least one independent variable significantly affects the likelihood of loan default.

## Features Used

| Feature | Type | Description |
| :--- | :--- | :--- |
| `Client_Income` | Continuous | Client's reported income |
| `Employed_Days` | Continuous | Number of days employed |
| `Score_Source_2` | Continuous | Credit score metric from source 2 |
| `Debt_to_Income_Ratio` | Engineered | `Loan_Annuity / Client_Income` |
| `Employed_Years` | Engineered | `abs(Employed_Days) / 365` |
| `Age_Years` | Engineered | `Age_Days / 365` |

## Project Structure

```text
fraud_detection/
├── data/
│   └── Train_Dataset__.xlsx      # Local dataset (ignored in Git)
├── src/
│   ├── __init__.py               # Marks src as a Python package
│   ├── config.py                 # File paths, column lists, and hyperparameters
│   ├── data_ingestion.py         # Data loading and initial inspection
│   ├── preprocessing.py          # Cleaning, imputation, feature engineering, & SMOTE
│   ├── model_training.py         # Logistic Regression & Random Forest training
│   └── evaluation.py             # Classification metrics, ROC curves, & feature importance
├── main.py                       # Pipeline entry point
├── requirements.txt              # Project dependencies
├── .gitignore
└── README.md
