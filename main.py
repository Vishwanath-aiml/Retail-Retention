import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


MODEL_DIR = Path("models")


def print_metrics(name, model, X_test, y_test):
    scores = model.predict_proba(X_test)[:, 1]
    pred = (scores >= 0.5).astype(int)
    top = y_test.iloc[np.argsort(-scores)[:int(0.2 * len(y_test))]]
    capture = top.sum() / y_test.sum()

    print(f"--- {name}")
    print("ROC-AUC:", round(roc_auc_score(y_test, scores), 4))
    print("Average precision:", round(average_precision_score(y_test, scores), 4))
    print(
        "Precision:",
        round(precision_score(y_test, pred), 3),
        "Recall:",
        round(recall_score(y_test, pred), 3),
        "F1:",
        round(f1_score(y_test, pred), 3),
    )
    print(
        "Top 20% captures",
        round(capture, 3),
        "of leavers -> lift",
        round(capture / 0.2, 2),
    )


def main():
    lr_model = joblib.load(MODEL_DIR / "logistic_regression.joblib")
    rf_model = joblib.load(MODEL_DIR / "random_forest.joblib")
    X_test = pd.read_csv(MODEL_DIR / "test_features.csv")
    y_test = pd.read_csv(MODEL_DIR / "test_labels.csv").iloc[:, 0]

    print_metrics("Logistic Regression", lr_model, X_test, y_test)
    print_metrics("Random Forest", rf_model, X_test, y_test)

    with open(MODEL_DIR / "metrics.json", "r", encoding="utf-8") as file:
        metrics = json.load(file)
    print("Chosen model:", metrics["chosen_model"])


if __name__ == "__main__":
    main()
