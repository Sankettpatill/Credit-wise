"""Training pipeline: compare models, tune, pick a threshold, test, save.

Run:  python -m ml.train
"""
import json

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ml import data

MODEL_FILE = data.ROOT / "artifacts" / "model.joblib"
METRICS_FILE = data.ROOT / "artifacts" / "metrics.json"
COST_MISS, COST_FALSE_ALARM = 5, 1  # assumption: a missed default hurts 5x more

MODEL_COLUMNS = [*data.NUMERIC, "foir", "loan_to_income", *data.CATEGORICAL]
SEGMENT_COLUMNS = ["income", "credit_score", "foir", "loan_to_income"]

CANDIDATES = {
    "Logistic Regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=1), {"model__max_depth": [4, 6, 8], "model__min_samples_leaf": [30, 80]}),
    "Random Forest": (RandomForestClassifier(n_estimators=150, random_state=1), {"model__min_samples_leaf": [5, 15]}),
    "Extra Trees": (ExtraTreesClassifier(n_estimators=150, random_state=1), {"model__min_samples_leaf": [3, 10]}),
    "Gradient Boosting": (HistGradientBoostingClassifier(random_state=1), {"model__learning_rate": [0.03, 0.08], "model__max_depth": [2, 4]}),
    "K-Nearest Neighbours": (KNeighborsClassifier(), {"model__n_neighbors": [25, 60]}),
}


def make_pipeline(estimator):
    prep = ColumnTransformer([
        ("num", StandardScaler(), [*data.NUMERIC, "foir", "loan_to_income"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(data.CATEGORICAL)),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def threshold_table(y, prob):
    rows = []
    for t in np.arange(0.05, 0.91, 0.01):
        pred = prob >= t
        tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
        fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
        rows.append({"t": round(float(t), 2), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "cost": fn * COST_MISS + fp * COST_FALSE_ALARM})
    return rows


def train(verbose=True):
    df = data.load()
    X, y = data.add_features(df[data.INPUTS])[MODEL_COLUMNS], df[data.TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=7)
    cv = StratifiedKFold(5, shuffle=True, random_state=7)

    fitted, results = {}, []
    for name, (estimator, grid) in CANDIDATES.items():
        search = GridSearchCV(make_pipeline(estimator), grid, cv=cv, scoring="roc_auc").fit(X_train, y_train)
        fitted[name] = search.best_estimator_
        results.append({"name": name, "cv_auc": float(search.best_score_),
                        "params": {k.split("__")[1]: v for k, v in search.best_params_.items()}})
        if verbose:
            print(f"{name:22s} CV AUC {search.best_score_:.4f}")

    # Model and threshold are chosen on training data only, so the test score stays honest.
    best_name = max(results, key=lambda r: r["cv_auc"])["name"]
    best = fitted[best_name]
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = min(threshold_table(y_train, oof), key=lambda r: r["cost"])["t"]

    for r in results:
        prob = fitted[r["name"]].predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, prob)
        idx = np.unique(np.linspace(0, len(fpr) - 1, 60).astype(int))
        r.update(test_auc=float(roc_auc_score(y_test, prob)), pr_auc=float(average_precision_score(y_test, prob)),
                 brier=float(brier_score_loss(y_test, prob)),
                 roc=[[round(float(fpr[i]), 3), round(float(tpr[i]), 3)] for i in idx])
    results.sort(key=lambda r: -r["cv_auc"])

    prob = best.predict_proba(X_test)[:, 1]
    pred = prob >= threshold
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=1)
    importance = sorted(((c, max(float(v), 0)) for c, v in zip(MODEL_COLUMNS, imp.importances_mean)), key=lambda t: -t[1])

    scaler = StandardScaler().fit(X_train[SEGMENT_COLUMNS])
    kmeans = KMeans(4, n_init=10, random_state=3).fit(scaler.transform(X_train[SEGMENT_COLUMNS]))
    segments = []
    for k in range(4):
        mask = kmeans.labels_ == k
        group = X_train[mask]
        segments.append({"id": k, "size": int(mask.sum()), "default_rate": float(y_train[mask].mean() * 100),
                         "income": float(group["income"].median()), "score": float(group["credit_score"].median()),
                         "foir": float(group["foir"].median() * 100)})
    for rank, seg in enumerate(sorted(segments, key=lambda s: s["default_rate"])):
        seg["name"] = ["Safest group", "Steady group", "Stretched group", "Riskiest group"][rank]

    metrics = {
        "rows": len(df), "default_rate": float(y.mean() * 100), "best": best_name, "threshold": threshold,
        "test": {"auc": float(roc_auc_score(y_test, prob)), "accuracy": float(accuracy_score(y_test, pred) * 100),
                 "recall": float(recall_score(y_test, pred) * 100), "precision": float(precision_score(y_test, pred) * 100),
                 "f1": float(f1_score(y_test, pred)), "baseline": float((1 - y_test.mean()) * 100)},
        "models": results, "thresholds": threshold_table(y_test, prob), "importance": importance, "segments": segments,
    }
    typical = {c: float(X_train[c].median()) for c in data.NUMERIC}
    typical.update({c: X_train[c].mode()[0] for c in data.CATEGORICAL})
    bundle = {"models": fitted, "best": best_name, "threshold": threshold, "typical": typical,
              "scaler": scaler, "kmeans": kmeans, "segments": segments, "metrics": metrics}

    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_FILE, compress=3)
    METRICS_FILE.write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(f"Best: {best_name} | threshold {threshold} | test AUC {metrics['test']['auc']:.3f} "
              f"| recall {metrics['test']['recall']:.1f}% | precision {metrics['test']['precision']:.1f}%")
    return bundle


if __name__ == "__main__":
    train()
