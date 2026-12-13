#!/usr/bin/env python
"""How much does oversampling before the train/test split inflate test scores?

Protocol A (leaky): SMOTE on all customers, then split 80/20.
    The test set is balanced and contains synthetic churners interpolated
    between real ones, some of whose neighbours sit in the training set.
Protocol B (clean): split the real customers 80/20 first, SMOTE the training
    part only, test on real customers at their true 26.5% churn rate.

Same model, same hyperparameters, same seeds; only the order changes.

Example:
    python scripts/leakage_demo.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from churnlens.data import NUMERIC, clean, encode, load_raw
from churnlens.metrics import compute


def model(seed):
    return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                         colsample_bytree=0.8, eval_metric="logloss", random_state=seed, n_jobs=2)


def scale(Xtr, Xte):
    s = StandardScaler().fit(Xtr[NUMERIC])
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[NUMERIC], Xte[NUMERIC] = s.transform(Xtr[NUMERIC]), s.transform(Xte[NUMERIC])
    return Xtr, Xte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    X, y = encode(clean(load_raw(args.data)))
    rows = []
    for s in args.seeds:
        Xs, ys = SMOTE(random_state=s).fit_resample(X, y)
        a_tr, a_te, ay_tr, ay_te = train_test_split(Xs, ys, test_size=0.2, stratify=ys, random_state=s)
        a_tr, a_te = scale(a_tr, a_te)
        pa = model(s).fit(a_tr, ay_tr).predict_proba(a_te)[:, 1]
        rows.append({"protocol": "A: SMOTE before split", "seed": s, "test_n": len(ay_te),
                     "test_churn_rate": ay_te.mean(), **compute(ay_te, pa)})

        b_tr, b_te, by_tr, by_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=s)
        b_tr, b_te = scale(b_tr, b_te)
        b_trs, by_trs = SMOTE(random_state=s).fit_resample(b_tr, by_tr)
        pb = model(s).fit(b_trs, by_trs).predict_proba(b_te)[:, 1]
        rows.append({"protocol": "B: split, then SMOTE on train", "seed": s, "test_n": len(by_te),
                     "test_churn_rate": by_te.mean(), **compute(by_te, pb)})

    df = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, "leakage_demo.csv"), index=False)
    keys = ["test_n", "test_churn_rate", "accuracy", "f1", "mcc", "roc_auc", "pr_auc"]
    summ = df.groupby("protocol")[keys].mean()
    print(summ.round(4).to_string())

    show = ["accuracy", "f1", "mcc", "roc_auc", "pr_auc"]
    x = np.arange(len(show)); w = 0.38
    plt.figure(figsize=(8, 4.5))
    for k, (prot, col) in enumerate(zip(summ.index, ["#C0504D", "#2C3E6B"])):
        vals = summ.loc[prot, show].values
        plt.bar(x + (k - 0.5) * w, vals, w, label=prot, color=col)
        for i, v in enumerate(vals):
            plt.text(x[i] + (k - 0.5) * w, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    plt.xticks(x, ["Accuracy", "F1 (churn)", "MCC", "ROC-AUC", "PR-AUC"])
    plt.ylim(0, 1.08); plt.ylabel("Score (mean over seeds)")
    plt.title("Same XGBoost, same data: only the order of SMOTE and split differs", fontsize=10)
    plt.legend(fontsize=8, loc="lower right"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "leakage_demo.png"), dpi=200)
    print(f"saved {args.out}/leakage_demo.png")


if __name__ == "__main__":
    main()
