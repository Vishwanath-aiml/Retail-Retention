# Retention Analytics: 30-Day Repeat-Purchase Risk

A temporal customer-retention analysis using SQLite, pandas, and scikit-learn. It predicts whether a previously active customer will **not** make another purchase in the 30 days after a monthly snapshot. That outcome is a short-horizon non-repeat proxy, not a claim that the customer permanently churned.

## What it does

- Cleans transaction records by removing rows without a customer ID, credit-note invoices, and non-positive quantities or prices.
- Builds monthly customer snapshots in SQLite using only pre-snapshot data: recency, invoice frequency, monetary value, tenure, average basket size, and most recently observed country.
- Labels customers as non-repeaters when no purchase appears in the following 30 days. Customers must have purchased in the preceding 180 days; snapshots are kept only when the full prediction window is observable.
- Uses the latest two complete snapshots as a temporal holdout. Tunes Logistic Regression and Random Forest using five expanding-window temporal folds.
- Reports holdout ranking/classification metrics, scores customers by non-repeat risk, computes permutation importance, and adds four K-Means segments.

## Dataset

Use the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail). Place the downloaded `Online Retail.xlsx` file at `data/online_retail.xlsx`. The dataset is not included in this repository.

## Run locally (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py -m src.retention_analysis --input data\online_retail.xlsx
```

For a CSV export, pass its path with `--input`; for an Excel worksheet other than the first, add `--sheet-name "Online Retail"`.

The script writes a SQLite database and these generated files under `output\`:

- `holdout_metrics.csv` — temporal holdout model metrics
- `holdout_customer_scores.csv` — ranked customer non-repeat risk and segment
- `permutation_importance.csv` — holdout permutation feature importance
- `segment_summary.csv` — segment sizes and observed non-repeat rates

Generated data and results are excluded from Git by `.gitignore`.

## Reported results — reproduction pending

The project brief supplied with this code reports cleaning **541,909 source rows to 397,884 rows**, and **0.887 ROC-AUC**, **0.641 average precision**, **76.4% precision**, **72.8% recall**, **74.6% F1**, and **2.43× top-20% lift** for Random Forest. These are historical, user-provided figures; they have **not** been reproduced from the code in this repository. Do not present them as verified until you run the pipeline against the same dataset and evaluation setup and confirm the outputs.

The pasted Colab code and the written project brief were not fully aligned (for example, SQLite feature engineering and the stated metrics were not present in the snippet). This repository implements the brief's described workflow, but results may differ from those figures.

## Tests

```powershell
py -m unittest discover -s tests -v
```
