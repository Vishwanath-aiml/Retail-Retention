import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             precision_score, recall_score, f1_score)


df = df.dropna(subset=["Customer ID"])
df = df[~df["Invoice"].str.startswith(("C", "c"))]
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
df = df.copy()
df["Revenue"] = df["Price"] * df["Quantity"]


ACTIVE_DAYS = 180

def make_features(pivot):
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


pivots = pd.date_range("2010-03-01", "2011-11-01", freq="MS")
features = pd.concat([make_features(p) for p in pivots])

train = features[features["snap"] <= "2011-09-01"].reset_index(drop=True)
test = features[features["snap"] > "2011-09-01"].reset_index(drop=True)

drop_cols = ["left", "last_day", "snap"]
X_train, y_train = train.drop(drop_cols, axis=1), train["left"]
X_test, y_test = test.drop(drop_cols, axis=1), test["left"]


snaps = np.sort(train["snap"].unique())
folds = []
for i in range(max(1, len(snaps) - 5), len(snaps)):
    train_snaps = snaps[:i]
    val_snaps = snaps[i:i + 1]
    folds.append((np.where(train["snap"].isin(train_snaps))[0],
                  np.where(train["snap"].isin(val_snaps))[0]))


lr_search = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    {"logisticregression__C": [0.01, 0.1, 1, 10]},
    cv=folds, scoring="roc_auc")
lr_search.fit(X_train, y_train)

rf_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    {"max_depth": [4, 8, None], "min_samples_leaf": [5, 20, 50]},
    cv=folds, scoring="roc_auc")
rf_search.fit(X_train, y_train)


def evaluate(name, model):
    scores = model.predict_proba(X_test)[:, 1]
    pred = (scores >= 0.5).astype(int)
    print("---", name)
    print("ROC-AUC:", round(roc_auc_score(y_test, scores), 4))
    print("Average precision:", round(average_precision_score(y_test, scores), 4))
    print("Precision:", round(precision_score(y_test, pred), 3),
          "Recall:", round(recall_score(y_test, pred), 3),
          "F1:", round(f1_score(y_test, pred), 3))
    top = y_test.iloc[np.argsort(-scores)[:int(0.2 * len(y_test))]]
    capture = top.sum() / y_test.sum()
    print("Top 20% captures", round(capture, 3), "of leavers -> lift", round(capture / 0.2, 2))

evaluate("Logistic Regression", lr_search.best_estimator_)
evaluate("Random Forest", rf_search.best_estimator_)


if rf_search.best_score_ > lr_search.best_score_:
    best = rf_search.best_estimator_
    print("Chosen model: Random Forest")
else:
    best = lr_search.best_estimator_
    print("Chosen model: Logistic Regression")


r = permutation_importance(best, X_test, y_test,
                           scoring="roc_auc", n_repeats=10, random_state=42)
print(pd.Series(r.importances_mean, index=X_test.columns).sort_values(ascending=False))


scaler = StandardScaler().fit(X_train)
km = KMeans(n_clusters=4, n_init=10, random_state=42).fit(scaler.transform(X_train))
segment = km.predict(scaler.transform(X_test))
print(X_test.assign(segment=segment, left=y_test).groupby("segment").mean().round(2).to_string())
