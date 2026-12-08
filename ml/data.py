"""Data step: create (synthetic), load and validate the loan dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "loans.csv"

# column: (min, max, label)
NUMERIC = {
    "age": (18, 75, "Age"),
    "income": (5000, 10_000_000, "Monthly income"),
    "existing_emi": (0, 5_000_000, "Current EMIs"),
    "loan_amount": (10000, 100_000_000, "Loan amount"),
    "rate": (0, 40, "Interest rate"),
    "tenure": (3, 360, "Tenure (months)"),
    "employment_years": (0, 50, "Years employed"),
    "credit_score": (300, 900, "Credit score"),
    "late_payments": (0, 50, "Late payments"),
}
CATEGORICAL = {
    "employment_type": (["Salaried", "Self-employed"], "Employment type"),
    "home_ownership": (["Owned", "Rented"], "Home ownership"),
}
INPUTS = [*NUMERIC, *CATEGORICAL]
TARGET = "defaulted"


def emi(principal, annual_rate, months):
    """Monthly instalment. Works on single numbers and on arrays."""
    r = np.asarray(annual_rate, dtype=float) / 1200
    safe = np.where(r == 0, 1.0, r)
    f = (1 + safe) ** months
    return np.where(r == 0, principal / np.asarray(months), principal * safe * f / (f - 1))


def add_features(df):
    """Feature engineering, shared by training and prediction."""
    out = df.copy()
    new_emi = emi(out["loan_amount"].to_numpy(), out["rate"].to_numpy(), out["tenure"].to_numpy())
    out["foir"] = np.clip((new_emi + out["existing_emi"]) / out["income"], 0, 2)
    out["loan_to_income"] = np.clip(out["loan_amount"] / (out["income"] * 12), 0, 10)
    return out


def generate(n=8000, seed=42):
    rng = np.random.default_rng(seed)
    score = np.clip(rng.normal(710, 85, n), 300, 900).round()
    income = np.clip(rng.lognormal(10.9, 0.5, n), 12000, 800000).round(-2)
    df = pd.DataFrame({
        "age": rng.integers(21, 65, n),
        "income": income,
        "existing_emi": (income * rng.beta(1.2, 7, n)).round(-2),
        "loan_amount": np.clip(income * 12 * rng.gamma(2.0, 0.55, n), 20000, 50_000_000).round(-3),
        "rate": rng.uniform(8, 20, n).round(1),
        "tenure": rng.choice([12, 24, 36, 48, 60, 84, 120, 180], n),
        "employment_years": np.clip(rng.gamma(2.0, 3.0, n), 0, 35).round(1),
        "credit_score": score,
        "late_payments": np.minimum(rng.poisson(np.clip((750 - score) / 90, 0.15, 5)), 12),
        "employment_type": rng.choice(["Salaried", "Self-employed"], n, p=[0.72, 0.28]),
        "home_ownership": rng.choice(["Owned", "Rented"], n, p=[0.55, 0.45]),
    })
    f = add_features(df)
    z = (-2.5 - 0.012 * (score - 700) + 3.2 * (f["foir"] - 0.45) + 0.2 * (f["loan_to_income"] - 1.1)
         - 0.06 * (df["employment_years"] - 6) - 0.4 * np.log(income / 55000) + 0.3 * df["late_payments"]
         + 0.35 * (df["employment_type"] == "Self-employed") + 0.25 * (df["home_ownership"] == "Rented")
         + 1.1 * ((f["foir"] > 0.6) & (score < 680)))  # an interaction for tree models to find
    df[TARGET] = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return df


def validate(df, need_target=False):
    """Raise ValueError with a readable message if the data is unusable."""
    need = INPUTS + ([TARGET] if need_target else [])
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if df.empty:
        raise ValueError("The data has no rows.")
    out = df[need].copy()
    for col, (low, high, label) in NUMERIC.items():
        values = pd.to_numeric(out[col], errors="coerce")
        bad = ~values.between(low, high)
        if bad.any():
            raise ValueError(f"Row {int(np.argmax(bad.to_numpy())) + 1}: {label} must be a number from {low:,} to {high:,}.")
        out[col] = values.astype(float)
    for col, (options, label) in CATEGORICAL.items():
        bad = ~out[col].isin(options)
        if bad.any():
            raise ValueError(f"Row {int(np.argmax(bad.to_numpy())) + 1}: {label} must be one of {', '.join(options)}.")
    if need_target and not out[TARGET].isin([0, 1]).all():
        raise ValueError("The 'defaulted' column must contain only 0 or 1.")
    return out


def load():
    if not CSV.exists():
        CSV.parent.mkdir(exist_ok=True)
        generate().to_csv(CSV, index=False)
    return validate(pd.read_csv(CSV), need_target=True)
