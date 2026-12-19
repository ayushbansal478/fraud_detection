from src.config import DATA_PATH
from src.data_ingestion import load_data, inspect_data
from src.preprocessing import preprocess_and_engineer, split_and_resample
from src.model_training import train_logistic_regression, train_random_forest
from src.evaluation import evaluate_model, plot_roc_comparison, print_feature_importance


def main():
    # 1. Data Ingestion
    data = load_data(DATA_PATH)
    inspect_data(data)

    # 2. Preprocessing & Feature Engineering
    X, y = preprocess_and_engineer(data)

    # 3. Split & SMOTE
    X_train_smote, X_test, y_train_smote, y_test = split_and_resample(X, y)

    # 4. Model Training
    logistic_model = train_logistic_regression(X_train_smote, y_train_smote)
    rf_model = train_random_forest(X_train_smote, y_train_smote)

    # 5. Evaluation
    logistic_probs, logistic_auc = evaluate_model("Logistic Regression", logistic_model, X_test, y_test)
    rf_probs, rf_auc = evaluate_model("Random Forest", rf_model, X_test, y_test)

    plot_roc_comparison(y_test, logistic_probs, logistic_auc, rf_probs, rf_auc)
    print_feature_importance(rf_model, X.columns)


if __name__ == "__main__":
    main()
