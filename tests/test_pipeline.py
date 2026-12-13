"""Smoke test on a synthetic Telco-shaped table (same columns, random values).

Run:  python tests/test_pipeline.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")

CATS = {
    "gender": ["Male", "Female"], "Partner": ["Yes", "No"], "Dependents": ["Yes", "No"],
    "PhoneService": ["Yes", "No"], "MultipleLines": ["Yes", "No", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["Yes", "No", "No internet service"],
    "OnlineBackup": ["Yes", "No", "No internet service"],
    "DeviceProtection": ["Yes", "No", "No internet service"],
    "TechSupport": ["Yes", "No", "No internet service"],
    "StreamingTV": ["Yes", "No", "No internet service"],
    "StreamingMovies": ["Yes", "No", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["Yes", "No"],
    "PaymentMethod": ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                      "Credit card (automatic)"],
}


def synthetic(n=600, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"customerID": [f"{i:04d}-TEST" for i in range(n)],
                       "SeniorCitizen": rng.integers(0, 2, n)})
    for c, v in CATS.items():
        df[c] = rng.choice(v, n)
    df["tenure"] = rng.integers(0, 73, n)
    df["MonthlyCharges"] = rng.uniform(18, 119, n).round(2)
    df["TotalCharges"] = (df.tenure * df.MonthlyCharges).round(2).astype(str)
    df.loc[df.tenure == 0, "TotalCharges"] = " "
    logit = -1 + 1.5 * (df.Contract == "Month-to-month") - 0.04 * df.tenure + 0.01 * df.MonthlyCharges
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    cols = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure"] + \
        [c for c in CATS if c not in ("gender", "Partner", "Dependents")] + \
        ["MonthlyCharges", "TotalCharges", "Churn"]
    return df[cols]


def run(*cmd):
    r = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r.stdout


def main():
    with tempfile.TemporaryDirectory() as d:
        csv = os.path.join(d, "telco.csv")
        synthetic().to_csv(csv, index=False)
        run("scripts/eda.py", "--data", csv, "--out", os.path.join(d, "eda"))
        out = os.path.join(d, "res")
        run("scripts/benchmark.py", "--data", csv, "--out", out, "--seeds", "0", "--fast")
        s = pd.read_csv(os.path.join(out, "per_seed.csv"))
        assert set(s.model) == {"FT-Transformer", "TabNet", "RandomForest", "XGBoost", "LogisticRegression"}
        assert s.roc_auc.max() > 0.7, s[["model", "roc_auc"]]
        for f in ("roc.png", "confusion_matrices.png", "calibration.png"):
            assert os.path.exists(os.path.join(out, f)), f
        run("scripts/leakage_demo.py", "--data", csv, "--out", out, "--seeds", "0")
        assert os.path.exists(os.path.join(out, "leakage_demo.png"))
    print("eda + benchmark (5 models) + leakage demo ok")


if __name__ == "__main__":
    main()
