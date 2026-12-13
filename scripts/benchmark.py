#!/usr/bin/env python
"""Train and test every model over several seeds with a leakage-free protocol.

Per seed: stratified 80/20 split of the real customers, scaling fit on train,
tuning by 5-fold CV (RF, XGBoost) or an inner 15% validation split
(FT-Transformer, TabNet) inside train, one evaluation on the untouched test set.

Example:
    python scripts/benchmark.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --seeds 0 1 2 3 4
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_curve

from churnlens.data import prepare
from churnlens.metrics import compute
from churnlens.models import ALL

COLORS = {"FT-Transformer": "#2C3E6B", "TabNet": "#C0504D", "RandomForest": "#4E9A6A",
          "XGBoost": "#E0A030", "LogisticRegression": "#8C8C8C"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--models", nargs="+", default=list(ALL), choices=list(ALL))
    ap.add_argument("--smote", action="store_true", help="SMOTE inside the training data only")
    ap.add_argument("--fast", action="store_true", help="tiny budgets, for tests")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, first = [], {}
    for seed in args.seeds:
        Xtr, Xte, ytr, yte, feats = prepare(args.data, seed=seed)
        for name in args.models:
            model = ALL[name]()
            if args.fast:
                if hasattr(model, "cfg"):
                    model.cfg.update(epochs=3, patience=2)
                if hasattr(model, "n_iter"):
                    model.n_iter = 2
            t0 = time.time()
            model.fit(Xtr, ytr, seed=seed, smote=args.smote)
            p = model.predict_proba(Xte)
            m = compute(yte, p)
            m.update(model=name, seed=seed, fit_seconds=round(time.time() - t0, 1))
            rows.append(m)
            if seed == args.seeds[0]:
                first[name] = (yte, p, model, Xtr, feats)
            print(f"seed {seed} | {name:18s} | AUC {m['roc_auc']:.4f} | acc {m['accuracy']:.4f} "
                  f"| recall {m['recall']:.3f} | {m['fit_seconds']}s", flush=True)

    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(args.out, "per_seed.csv"), index=False)
    keys = ["accuracy", "precision", "recall", "specificity", "f1", "mcc", "kappa", "roc_auc", "pr_auc", "brier"]
    summ = per.groupby("model")[keys].agg(["mean", "std"])
    summ = summ.sort_values(("roc_auc", "mean"), ascending=False)
    summ.to_csv(os.path.join(args.out, "summary.csv"))
    print("\n" + summ.xs("mean", axis=1, level=1).round(4).to_string())

    order = list(summ.index)
    plt.figure(figsize=(7, 6))
    for name in order:
        y, p, *_ = first[name]
        fpr, tpr, _ = roc_curve(y, p)
        plt.plot(fpr, tpr, color=COLORS[name], lw=2,
                 label=f"{name} (AUC {summ.loc[name, ('roc_auc', 'mean')]:.3f} ± {summ.loc[name, ('roc_auc', 'std')]:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title(f"ROC on the held-out test set (curves: seed {args.seeds[0]}, AUC: mean ± sd over {len(args.seeds)} seeds)", fontsize=9)
    plt.legend(fontsize=8, loc="lower right"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "roc.png"), dpi=200); plt.close()

    fig, axes = plt.subplots(1, len(order), figsize=(3.4 * len(order), 3.2))
    for ax, name in zip(np.atleast_1d(axes), order):
        y, p, *_ = first[name]
        m = compute(y, p)
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Stay", "Churn"], yticklabels=["Stay", "Churn"])
        ax.set_title(name, fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "confusion_matrices.png"), dpi=200); plt.close()

    plt.figure(figsize=(6, 6))
    for name in order:
        y, p, *_ = first[name]
        pt, pp = calibration_curve(y, p, n_bins=10, strategy="quantile")
        plt.plot(pp, pt, "o-", color=COLORS[name], label=name, ms=4)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("Predicted churn probability"); plt.ylabel("Observed churn rate")
    plt.title("Calibration (test set)"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "calibration.png"), dpi=200); plt.close()

    if "XGBoost" in first:
        try:
            import shap
            _, _, model, Xtr, feats = first["XGBoost"]
            sv = shap.TreeExplainer(model.m).shap_values(np.asarray(Xtr, float))
            plt.figure()
            shap.summary_plot(sv, np.asarray(Xtr, float), feature_names=feats, max_display=15, show=False)
            plt.title("XGBoost: SHAP on training customers", fontsize=10)
            plt.savefig(os.path.join(args.out, "shap_xgboost.png"), dpi=200, bbox_inches="tight")
            plt.close()
        except ImportError:
            pass

    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"\nsaved to {args.out}")


if __name__ == "__main__":
    main()
