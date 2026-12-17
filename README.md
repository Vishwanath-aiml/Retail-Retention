# Retention Analytics: 30-Day Repeat-Purchase Risk

A temporal customer-retention analysis using pandas and scikit-learn. The original analysis logic remains in `retention_analysis.py`.

## Dataset

Use the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail). Place the downloaded `Online Retail.xlsx` file at `data/Online Retail.xlsx`. The dataset is not included in this repository.

## Run locally (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
py -3.12 -m pip install -r requirements.txt
py -3.12 main.py
```

`main.py` downloads the Kaggle dataset, rebuilds the held-out feature table, loads `models/churn_model.joblib`, and prints only the holdout metrics.

A TPU would not improve this implementation: Logistic Regression and Random Forest in scikit-learn run on CPU and do not use TPU execution. A CPU-based colab runtime is appropriate.

## Reproduced holdout metrics

- **ROC-AUC:** 0.7279
- **Average precision:** 0.813
- **Precision:** 0.721
- **Recall:** 0.932
- **F1:** 0.813
- **Top-20% lift:** 1.30x
