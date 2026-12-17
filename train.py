import argparse
import json
import runpy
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


def metrics(model, X_test, y_test):
    scores = model.predict_proba(X_test)[:, 1]
    pred = (scores >= 0.5).astype(int)
    top = y_test.iloc[np.argsort(-scores)[:int(0.2 * len(y_test))]]
    capture = top.sum() / y_test.sum()

    return {
        "roc_auc": float(roc_auc_score(y_test, scores)),
        "average_precision": float(average_precision_score(y_test, scores)),
        "precision": float(precision_score(y_test, pred)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "top_20_capture": float(capture),
        "top_20_lift": float(capture / 0.2),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/Online Retail.xlsx"),
    )
    parser.add_argument("--sheet-name", default="0")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.input.is_file():
        raise FileNotFoundError(f"Dataset not found: {args.input}")

    sheet_name = int(args.sheet_name) if args.sheet_name.isdigit() else args.sheet_name
    df = pd.read_excel(args.input, sheet_name=sheet_name)
    df = df.rename(
        columns={
            "InvoiceNo": "Invoice",
            "UnitPrice": "Price",
            "CustomerID": "Customer ID",
        }
    )
    df["Invoice"] = df["Invoice"].astype("string")

    result = runpy.run_path(
        str(Path(__file__).with_name("retention_analysis.py")),
        init_globals={"df": df},
        run_name="__main__",
    )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    lr_model = result["lr_search"].best_estimator_
    rf_model = result["rf_search"].best_estimator_
    best_model = result["best"]
    X_test = result["X_test"]
    y_test = result["y_test"]

    joblib.dump(lr_model, args.model_dir / "logistic_regression.joblib")
    joblib.dump(rf_model, args.model_dir / "random_forest.joblib")
    joblib.dump(best_model, args.model_dir / "best_model.joblib")
    X_test.to_csv(args.model_dir / "test_features.csv", index=False)
    y_test.to_csv(args.model_dir / "test_labels.csv", index=False)

    lr_metrics = metrics(lr_model, X_test, y_test)
    rf_metrics = metrics(rf_model, X_test, y_test)
    output = {
        "logistic_regression": lr_metrics,
        "random_forest": rf_metrics,
        "chosen_model": "Random Forest" if rf_metrics["roc_auc"] >= lr_metrics["roc_auc"] else "Logistic Regression",
    }

    with open(args.model_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
