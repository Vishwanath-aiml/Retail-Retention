# Retention Analytics: 30-Day Repeat-Purchase Risk

A temporal customer-retention analysis using pandas and scikit-learn. The original analysis logic remains in `retention_analysis.py`.

## Dataset

Use the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail). Place the downloaded `Online Retail.xlsx` file at `data/Online Retail.xlsx`. The dataset is not included in this repository.

## Run locally (Windows)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py train.py --input "data\Online Retail.xlsx" --sheet-name "0"
py main.py
```

`train.py` trains the original Logistic Regression and Random Forest workflows and saves:

- `models/logistic_regression.joblib`
- `models/random_forest.joblib`
- `models/best_model.joblib`
- `models/test_features.csv`
- `models/test_labels.csv`
- `models/metrics.json`

`main.py` loads the saved models and test data and prints only the holdout metrics.

A TPU would not improve this implementation: Logistic Regression and Random Forest in scikit-learn run on CPU and do not use TPU execution. A CPU-based colab runtime is appropriate.

## Reproduced holdout metrics

- **Logistic Regression:** 0.7150 ROC-AUC, 0.7978 average precision, 0.731 precision, 0.881 recall, 0.799 F1
- **Random Forest:** 0.7155 ROC-AUC, 0.7973 average precision, 0.727 precision, 0.913 recall, 0.809 F1
- **Top-20% lift:** approximately 1.27x
- **Chosen model:** Random Forest
