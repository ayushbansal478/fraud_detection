import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from src.config import DROP_COLS, NUMERIC_CONVERT_COLS, FEATURES, TARGET, TEST_SIZE, RANDOM_STATE


def preprocess_and_engineer(data: pd.DataFrame):
    """Cleans data, imputes missing values, engineers features, and returns X, y."""
    df = data.copy()
    df.drop(columns=DROP_COLS, inplace=True, errors="ignore")

    for col in NUMERIC_CONVERT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    # Feature Engineering
    df["Debt_to_Income_Ratio"] = df["Loan_Annuity"] / df["Client_Income"]
    df["Employed_Years"] = np.abs(df["Employed_Days"]) / 365
    df["Age_Years"] = df["Age_Days"] / 365

    X = df[FEATURES]
    y = df[TARGET]

    print("\nData after preprocessing and feature engineering:")
    print(X.head())
    print("\nFinal data shape:", X.shape)

    return X, y


def split_and_resample(X: pd.DataFrame, y: pd.Series):
    """Splits data into train/test sets and applies SMOTE to the training set."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print("\nShape of training data before SMOTE:", X_train.shape)

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print("Shape of training data after SMOTE:", X_train_smote.shape)

    return X_train_smote, X_test, y_train_smote, y_test
