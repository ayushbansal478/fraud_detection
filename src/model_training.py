from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from src.config import RANDOM_STATE


def train_logistic_regression(X_train, y_train):
    print("\n--- Training Logistic Regression Model ---")
    model = LogisticRegression(solver="liblinear", random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    print("\n--- Training Random Forest Model ---")
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    return model
