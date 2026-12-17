"""Temporal 30-day repeat-purchase risk analysis for Online Retail transactions."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


REQUIRED_COLUMNS = {"Invoice", "InvoiceDate", "Quantity", "Price", "Customer ID", "Country"}
NUMERIC_FEATURES = ["recency", "frequency", "monetary", "tenure_days", "basket_size"]
CATEGORICAL_FEATURES = ["country"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
ACTIVE_DAYS = 180
PREDICTION_DAYS = 30


def read_transactions(path: Path, sheet_name: str | int = 0) -> pd.DataFrame:
    """Read an Excel or CSV file and return cleaned, consistently named transactions."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        raw = pd.read_excel(path, sheet_name=sheet_name)
    elif suffix == ".csv":
        raw = pd.read_csv(path)
    else:
        raise ValueError("Input must be an .xlsx, .xls, or .csv file.")

    missing = REQUIRED_COLUMNS.difference(raw.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    clean = raw.dropna(subset=["Customer ID"]).copy()
    clean["Invoice"] = clean["Invoice"].astype("string")
    clean = clean[~clean["Invoice"].str.startswith(("C", "c"), na=False)].copy()
    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], errors="coerce")
    clean["Quantity"] = pd.to_numeric(clean["Quantity"], errors="coerce")
    clean["Price"] = pd.to_numeric(clean["Price"], errors="coerce")
    clean = clean.dropna(subset=["InvoiceDate", "Quantity", "Price"])
    clean = clean[(clean["Quantity"] > 0) & (clean["Price"] > 0)].copy()

    clean = clean.rename(
        columns={
            "Customer ID": "customer_id",
            "Invoice": "invoice",
            "InvoiceDate": "invoice_date",
            "Quantity": "quantity",
            "Price": "price",
            "Country": "country",
        }
    )
    clean["customer_id"] = clean["customer_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    clean["invoice"] = clean["invoice"].astype(str)
    clean["country"] = clean["country"].fillna("Unknown").astype(str)
    clean["revenue"] = clean["quantity"] * clean["price"]
    return clean[
        ["customer_id", "invoice", "invoice_date", "quantity", "revenue", "country"]
    ].reset_index(drop=True)


def write_transactions(connection: sqlite3.Connection, transactions: pd.DataFrame) -> None:
    """Replace the SQLite transaction table with the cleaned transaction rows."""
    stored = transactions.copy()
    stored["invoice_date"] = stored["invoice_date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    stored.to_sql("transactions", connection, if_exists="replace", index=False)
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_transactions_date_customer "
        "ON transactions(invoice_date, customer_id)"
    )
    connection.commit()


def make_snapshot(
    connection: sqlite3.Connection,
    pivot: pd.Timestamp,
    active_days: int = ACTIVE_DAYS,
    prediction_days: int = PREDICTION_DAYS,
) -> pd.DataFrame:
    """Build leakage-safe customer features and a future non-repeat label in SQLite."""
    start = pivot.strftime("%Y-%m-%d %H:%M:%S")
    end = (pivot + pd.Timedelta(days=prediction_days)).strftime("%Y-%m-%d %H:%M:%S")
    query = """
        WITH invoice_baskets AS (
            SELECT customer_id, invoice,
                   SUM(quantity) AS basket_size,
                   SUM(revenue) AS basket_revenue,
                   MAX(invoice_date) AS invoice_date
            FROM transactions
            WHERE invoice_date < ?
            GROUP BY customer_id, invoice
        ),
        customer_summary AS (
            SELECT customer_id,
                   COUNT(*) AS frequency,
                   SUM(basket_revenue) AS monetary,
                   AVG(basket_size) AS basket_size,
                   MIN(invoice_date) AS first_purchase,
                   MAX(invoice_date) AS last_purchase
            FROM invoice_baskets
            GROUP BY customer_id
        ),
        latest_country AS (
            SELECT customer_id, country,
                   ROW_NUMBER() OVER (
                       PARTITION BY customer_id
                       ORDER BY invoice_date DESC, invoice DESC
                   ) AS row_number
            FROM transactions
            WHERE invoice_date < ?
        ),
        future_customers AS (
            SELECT DISTINCT customer_id
            FROM transactions
            WHERE invoice_date >= ? AND invoice_date < ?
        )
        SELECT summary.customer_id,
               CAST(julianday(?) - julianday(date(summary.last_purchase)) AS INTEGER)
                   AS recency,
               summary.frequency,
               summary.monetary,
               CAST(julianday(date(summary.last_purchase))
                    - julianday(date(summary.first_purchase)) AS INTEGER) AS tenure_days,
               summary.basket_size,
               COALESCE(country.country, 'Unknown') AS country,
               CASE WHEN future.customer_id IS NULL THEN 1 ELSE 0 END AS non_repeat,
               ? AS snapshot
        FROM customer_summary AS summary
        JOIN latest_country AS country
          ON country.customer_id = summary.customer_id AND country.row_number = 1
        LEFT JOIN future_customers AS future
          ON future.customer_id = summary.customer_id
        WHERE julianday(?) - julianday(date(summary.last_purchase)) <= ?
    """
    rows = pd.read_sql_query(
        query,
        connection,
        params=(
            start,
            start,
            start,
            end,
            start,
            start,
            start,
            active_days,
        ),
    )
    if not rows.empty:
        rows["snapshot"] = pd.to_datetime(rows["snapshot"])
    return rows


def make_snapshots(
    connection: sqlite3.Connection,
    transactions: pd.DataFrame,
    active_days: int = ACTIVE_DAYS,
    prediction_days: int = PREDICTION_DAYS,
) -> pd.DataFrame:
    """Create monthly snapshots only where the full prediction window is observed."""
    first_month = transactions["invoice_date"].min().to_period("M").to_timestamp()
    last_observed = transactions["invoice_date"].max() - pd.Timedelta(days=prediction_days)
    last_month = last_observed.to_period("M").to_timestamp()
    pivots = pd.date_range(first_month + pd.offsets.MonthBegin(1), last_month, freq="MS")
    if len(pivots) < 8:
        raise ValueError(
            "At least 8 complete monthly snapshots are required for a temporal holdout "
            "and 5-fold temporal cross-validation."
        )

    frames = [
        make_snapshot(connection, pivot, active_days, prediction_days)
        for pivot in pivots
    ]
    features = pd.concat(frames, ignore_index=True)
    if features.empty:
        raise ValueError("No eligible customers were found in the generated snapshots.")
    return features


def temporal_folds(frame: pd.DataFrame, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return expanding-window folds, validating on one later snapshot per fold."""
    snapshots = np.sort(frame["snapshot"].unique())
    if len(snapshots) < n_splits + 1:
        raise ValueError(
            f"Need at least {n_splits + 1} training snapshots for {n_splits}-fold "
            "temporal cross-validation."
        )

    folds = []
    for validation_snapshot in snapshots[-n_splits:]:
        train_indices = np.flatnonzero(frame["snapshot"].to_numpy() < validation_snapshot)
        validation_indices = np.flatnonzero(
            frame["snapshot"].to_numpy() == validation_snapshot
        )
        folds.append((train_indices, validation_indices))
    return folds


def make_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_transformer = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        [
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("country", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def evaluate(name: str, model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    scores = model.predict_proba(X)[:, 1]
    predictions = (scores >= 0.5).astype(int)
    top_count = max(1, int(np.ceil(0.2 * len(y))))
    top_labels = y.iloc[np.argsort(-scores)[:top_count]]
    capture = float(top_labels.sum() / y.sum()) if y.sum() else float("nan")
    results = {
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "top_20_capture": capture,
        "top_20_lift": capture / 0.2,
    }
    print(f"\n--- {name} ---")
    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")
    return results


def run_analysis(
    transactions: pd.DataFrame,
    database_path: Path,
    output_dir: Path,
) -> dict[str, dict[str, float]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database_path) as connection:
        write_transactions(connection, transactions)
        features = make_snapshots(connection, transactions)

    snapshots = np.sort(features["snapshot"].unique())
    holdout_snapshots = snapshots[-2:]
    train = features[features["snapshot"] < holdout_snapshots[0]].reset_index(drop=True)
    test = features[features["snapshot"].isin(holdout_snapshots)].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Could not create non-empty temporal training and holdout sets.")

    X_train, y_train = train[FEATURE_COLUMNS], train["non_repeat"]
    X_test, y_test = test[FEATURE_COLUMNS], test["non_repeat"]
    folds = temporal_folds(train, n_splits=5)

    searches = {
        "Logistic Regression": GridSearchCV(
            Pipeline(
                [
                    ("preprocessor", make_preprocessor(scale_numeric=True)),
                    ("classifier", LogisticRegression(max_iter=1000)),
                ]
            ),
            {"classifier__C": [0.01, 0.1, 1, 10]},
            cv=folds,
            scoring="roc_auc",
            n_jobs=-1,
            error_score="raise",
        ),
        "Random Forest": GridSearchCV(
            Pipeline(
                [
                    ("preprocessor", make_preprocessor(scale_numeric=False)),
                    ("classifier", RandomForestClassifier(random_state=42)),
                ]
            ),
            {
                "classifier__max_depth": [4, 8, None],
                "classifier__min_samples_leaf": [5, 20, 50],
            },
            cv=folds,
            scoring="roc_auc",
            n_jobs=-1,
            error_score="raise",
        ),
    }

    results = {}
    for name, search in searches.items():
        search.fit(X_train, y_train)
        print(f"\n{name} best temporal CV ROC-AUC: {search.best_score_:.4f}")
        print(f"Best parameters: {search.best_params_}")
        results[name] = evaluate(name, search.best_estimator_, X_test, y_test)

    best_name = max(searches, key=lambda name: searches[name].best_score_)
    best_model = searches[best_name].best_estimator_
    print(f"\nChosen model by temporal CV ROC-AUC: {best_name}")

    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )
    importance_frame = pd.DataFrame(
        {"feature": FEATURE_COLUMNS, "importance_mean": importance.importances_mean}
    ).sort_values("importance_mean", ascending=False)
    importance_frame.to_csv(output_dir / "permutation_importance.csv", index=False)

    transformed_train = best_model.named_steps["preprocessor"].transform(X_train)
    transformed_test = best_model.named_steps["preprocessor"].transform(X_test)
    cluster_model = KMeans(n_clusters=4, n_init=10, random_state=42)
    cluster_model.fit(transformed_train)
    segment = cluster_model.predict(transformed_test)
    segment_summary = test[["non_repeat"]].assign(segment=segment).groupby("segment").agg(
        customers=("non_repeat", "size"),
        non_repeat_rate=("non_repeat", "mean"),
    )
    segment_summary.to_csv(output_dir / "segment_summary.csv")

    scores = best_model.predict_proba(X_test)[:, 1]
    scored = test[["customer_id", "snapshot", "non_repeat"]].copy()
    scored["non_repeat_risk"] = scores
    scored["segment"] = segment
    scored.sort_values("non_repeat_risk", ascending=False).to_csv(
        output_dir / "holdout_customer_scores.csv", index=False
    )
    pd.DataFrame(results).T.to_csv(output_dir / "holdout_metrics.csv")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Path to the source Excel or CSV file.")
    parser.add_argument(
        "--sheet-name",
        default="0",
        help="Excel worksheet name or zero-based index (default: first sheet).",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("output/retention.db"),
        help="SQLite database output path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory for metrics, scores, importance, and segments.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sheet_name: str | int = int(args.sheet_name) if args.sheet_name.isdigit() else args.sheet_name
    transactions = read_transactions(args.input, sheet_name=sheet_name)
    print(f"Usable transaction rows: {len(transactions):,}")
    print(f"Unique customers: {transactions['customer_id'].nunique():,}")
    run_analysis(transactions, args.database, args.output_dir)


if __name__ == "__main__":
    main()
