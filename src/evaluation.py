import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve


def evaluate_model(name: str, model, X_test, y_test):
    """Prints confusion matrix, classification report, and returns probabilities + AUC."""
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    print(f"\n{name} Confusion Matrix:")
    print(confusion_matrix(y_test, preds))
    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, preds))

    auc = roc_auc_score(y_test, probs)
    print(f"{name} AUC: {auc:.4f}")
    return probs, auc


def plot_roc_comparison(y_test, logistic_probs, logistic_auc, rf_probs, rf_auc):
    """Plots a side-by-side ROC curve comparison."""
    plt.figure(figsize=(10, 8))
    logistic_fpr, logistic_tpr, _ = roc_curve(y_test, logistic_probs)
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)

    plt.plot(logistic_fpr, logistic_tpr, color="darkgreen", label=f"Logistic Regression (AUC = {logistic_auc:.4f})")
    plt.plot(rf_fpr, rf_tpr, color="blue", label=f"Random Forest (AUC = {rf_auc:.4f})")
    plt.plot([0, 1], [0, 1], "r--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Model Comparison: ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.show()


def print_feature_importance(rf_model, feature_names):
    """Prints feature importances sorted descending."""
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": rf_model.feature_importances_,
    }).sort_values(by="importance", ascending=False)

    print("\n--- Feature Importances from Random Forest ---")
    print(importance_df)
