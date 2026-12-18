from pathlib import Path

import kagglehub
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
ACTIVE_DAYS = 180


def make_features(df, pivot):
    end = pivot + pd.Timedelta(days=30)
    past = df[df["InvoiceDate"] < pivot].copy()
    future = df[(df["InvoiceDate"] >= pivot) & (df["InvoiceDate"] < end)]

    past["day"] = past["InvoiceDate"].dt.normalize()
    visits = past.groupby(["Customer ID", "day"], as_index=False).agg(
        items=("Quantity", "sum"),
        spend=("Revenue", "sum"),
    )
    visits = visits.sort_values(["Customer ID", "day"])
    visits["gap"] = visits.groupby("Customer ID")["day"].diff().dt.days

    features = visits.groupby("Customer ID").agg(
        trips=("day", "count"),
        med_gap=("gap", "median"),
        last_gap=("gap", "last"),
        med_items=("items", "median"),
        mid_spend=("spend", "median"),
        total_spend=("spend", "sum"),
        last_day=("day", "max"),
    )
    features["recency"] = (pivot - features["last_day"]).dt.days
    features = features[features["recency"] <= ACTIVE_DAYS].copy()
    features[["med_gap", "last_gap"]] = features[["med_gap", "last_gap"]].fillna(999)
    features["left"] = (~features.index.isin(future["Customer ID"])).astype(int)
    features["snap"] = pivot
    return features


def print_metrics(model, X_test, y_test):
    scores = model.predict_proba(X_test)[:, 1]
    pred = (scores >= 0.5).astype(int)
    top = y_test.iloc[np.argsort(-scores)[:int(0.2 * len(y_test))]]
    capture = top.sum() / y_test.sum()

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
        r"Top 20% captures",
        round(capture, 3),
        "of leavers -> lift",
        round(capture / 0.2, 2),
    )


def main():
    dataset_path = Path(kagglehub.dataset_download("mashlyn/online-retail-ii-uci"))
    csv_files = list(dataset_path.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("The Kaggle dataset did not contain a CSV file.")

    df = pd.read_csv(csv_files[0])
    df = df.dropna(subset=["Customer ID"])
    df["Invoice"] = df["Invoice"].astype("string")
    df = df[~df["Invoice"].str.startswith(("C", "c"), na=False)]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df.copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df["Revenue"] = df["Price"] * df["Quantity"]

    pivots = pd.date_range("2010-03-01", "2011-11-01", freq="MS")
    features = pd.concat([make_features(df, pivot) for pivot in pivots])

    train = features[features["snap"] <= "2011-09-01"].reset_index(drop=True)
    test = features[features["snap"] > "2011-09-01"].reset_index(drop=True)
    X_test = test.drop(["left", "last_day", "snap"], axis=1)
    y_test = test["left"]

    model = joblib.load(MODEL_DIR / "churn_model.joblib")
    print_metrics(model, X_test, y_test)


if __name__ == "__main__":
    main()
