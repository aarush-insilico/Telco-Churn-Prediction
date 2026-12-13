"""Telco Customer Churn: cleaning, encoding and a leakage-free split."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
TARGET = "Churn"


def load_raw(path):
    return pd.read_csv(path)


def clean(df, blank_total="drop"):
    """Drop the ID, fix the 11 blank TotalCharges rows (all tenure 0), encode the target.

    blank_total="drop" removes those rows (as the paper describes);
    blank_total="zero" sets them to 0.0 (as the original notebooks did).
    """
    df = df.drop(columns=["customerID"]).copy()
    blank = df["TotalCharges"].astype(str).str.strip() == ""
    if blank_total == "drop":
        df = df[~blank].copy()
    else:
        df.loc[blank, "TotalCharges"] = "0.0"
    df["TotalCharges"] = df["TotalCharges"].astype(float)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)
    return df.reset_index(drop=True)


def encode(df):
    """Binary categoricals -> 0/1, multi-valued categoricals -> one-hot."""
    X = df.drop(columns=[TARGET]).copy()
    cats = [c for c in X.columns if c not in NUMERIC and c != "SeniorCitizen"]
    binary = [c for c in cats if X[c].nunique() == 2]
    multi = [c for c in cats if X[c].nunique() > 2]
    for c in binary:
        pos = sorted(X[c].unique())[-1]          # 'Yes', 'Male', ...
        X[c] = (X[c] == pos).astype(int)
    X = pd.get_dummies(X, columns=multi, dtype=int)
    return X, df[TARGET].values


def split(X, y, test_size=0.2, seed=42):
    """Stratified hold-out split on the ORIGINAL rows. Resampling, scaling and
    tuning all happen on the training part only."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


class NumericScaler:
    """z-score only the three continuous columns, fitted on training data."""

    def __init__(self):
        self.s = StandardScaler()

    def fit(self, X):
        self.s.fit(X[NUMERIC])
        return self

    def transform(self, X):
        X = X.copy()
        X[NUMERIC] = self.s.transform(X[NUMERIC])
        return X


def prepare(path, seed=42, blank_total="drop"):
    df = clean(load_raw(path), blank_total)
    X, y = encode(df)
    Xtr, Xte, ytr, yte = split(X, y, seed=seed)
    sc = NumericScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte, list(X.columns)


def churn_rate(df, col):
    return df.groupby(col)[TARGET].mean().sort_values(ascending=False)


def class_balance(y):
    y = np.asarray(y)
    return {"n": int(len(y)), "churn": int(y.sum()), "rate": float(y.mean())}
