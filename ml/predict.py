"""Inference: load the saved model and answer questions about applicants."""
import joblib
import pandas as pd

from ml import data
from ml.train import MODEL_COLUMNS, MODEL_FILE, SEGMENT_COLUMNS, train

_bundle = None


def bundle():
    global _bundle
    if _bundle is None:
        try:  # only ever loads the file this project created itself
            _bundle = joblib.load(MODEL_FILE)
        except Exception:  # missing, or saved by another library version
            _bundle = train(verbose=False)
    return _bundle


def probabilities(df, model_name=None):
    b = bundle()
    X = data.add_features(df)[MODEL_COLUMNS]
    return b["models"][model_name or b["best"]].predict_proba(X)[:, 1]


def band(prob, foir):
    t = bundle()["threshold"]
    if prob >= t or foir > 0.65:
        return "High", "Likely to be declined"
    if prob >= t / 2 or foir > 0.5:
        return "Medium", "Needs manual review"
    return "Low", "Likely eligible"


def explain(row, prob):
    """How much the risk changes if one input is swapped for a typical value."""
    typical = bundle()["typical"]
    variants = pd.DataFrame([{**row, col: typical[col]} for col in data.INPUTS])
    others = probabilities(variants)
    labels = {**{k: v[2] for k, v in data.NUMERIC.items()}, **{k: v[1] for k, v in data.CATEGORICAL.items()}}
    factors = [{"name": labels[c], "impact": round(float(prob - p) * 100, 1)} for c, p in zip(data.INPUTS, others)]
    return sorted((f for f in factors if f["impact"]), key=lambda f: -abs(f["impact"]))[:5]


def suggestions(row, prob):
    """Try realistic changes and report the ones that lower the risk."""
    options = [
        ("Borrow 20% less", {"loan_amount": max(row["loan_amount"] * 0.8, 10000)}),
        ("Take 2 more years to repay (costs more interest)", {"tenure": min(row["tenure"] + 24, 360)}),
        ("Close your current EMIs first", {"existing_emi": 0}),
        ("Raise your credit score by 50 points", {"credit_score": min(row["credit_score"] + 50, 900)}),
        ("Clear your late payment record", {"late_payments": 0}),
    ]
    options = [(text, change) for text, change in options if any(row[k] != v for k, v in change.items())]
    if not options:
        return []
    new = probabilities(pd.DataFrame([{**row, **change} for _, change in options]))
    found = [{"text": text, "new_risk": round(float(p) * 100, 1)} for (text, _), p in zip(options, new) if prob - p >= 0.005]
    return sorted(found, key=lambda s: s["new_risk"])[:4]


def assess(row):
    b = bundle()
    df = data.validate(pd.DataFrame([row]))
    row = df.iloc[0].to_dict()
    feats = data.add_features(df)
    prob = float(probabilities(df)[0])
    foir = float(feats["foir"].iloc[0])
    monthly = float(data.emi(row["loan_amount"], row["rate"], row["tenure"]))
    risk, decision = band(prob, foir)
    cluster = int(b["kmeans"].predict(b["scaler"].transform(feats[SEGMENT_COLUMNS]))[0])
    return {
        "probability": round(prob * 100, 1), "band": risk, "decision": decision,
        "emi": round(monthly), "foir": round(foir * 100, 1),
        "total_interest": round(monthly * row["tenure"] - row["loan_amount"]),
        "factors": explain(row, prob), "suggestions": suggestions(row, prob),
        "segment": b["segments"][cluster],
        "all_models": [{"name": n, "probability": round(float(probabilities(df, n)[0]) * 100, 1),
                        "best": n == b["best"]} for n in b["models"]],
    }


def assess_batch(df):
    df = data.validate(df)
    prob = probabilities(df)
    foir = data.add_features(df)["foir"].to_numpy()
    rows = []
    for i, (p, f) in enumerate(zip(prob, foir), start=1):
        risk, decision = band(p, f)
        rows.append({"row": i, "probability": round(float(p) * 100, 1), "foir": round(float(f) * 100, 1),
                     "band": risk, "decision": decision})
    return rows
