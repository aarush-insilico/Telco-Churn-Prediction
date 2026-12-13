#!/usr/bin/env python
"""Exploratory plots: churn rate by contract, internet and payment type,
tenure and monthly-charge distributions by churn, and numeric correlations.

Example:
    python scripts/eda.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --out eda
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from churnlens.data import NUMERIC, TARGET, churn_rate, clean, load_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="eda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = clean(load_raw(args.data))
    base = df[TARGET].mean()

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for ax, col in zip(axes[0], ["Contract", "InternetService", "PaymentMethod"]):
        r = churn_rate(df, col)
        ax.barh(r.index[::-1], r.values[::-1], color="#2C3E6B")
        ax.axvline(base, color="#C0504D", ls="--", lw=1, label=f"overall {base:.1%}")
        for i, v in enumerate(r.values[::-1]):
            ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=9)
        ax.set_title(f"Churn rate by {col}"); ax.set_xlim(0, max(r.values) * 1.25); ax.legend(fontsize=8)
    for ax, col in zip(axes[1][:2], ["tenure", "MonthlyCharges"]):
        sns.kdeplot(data=df, x=col, hue=TARGET, fill=True, common_norm=False, ax=ax,
                    palette={0: "#4C72B0", 1: "#DD8452"})
        ax.set_title(f"{col} by churn (1 = churned)")
    sns.heatmap(df[NUMERIC + [TARGET]].corr(), annot=True, fmt=".2f", cmap="coolwarm",
                vmin=-1, vmax=1, ax=axes[1][2])
    axes[1][2].set_title("Correlation")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "eda_overview.png"), dpi=170)
    print(f"{len(df)} customers, churn rate {base:.3f}; saved {args.out}/eda_overview.png")


if __name__ == "__main__":
    main()
