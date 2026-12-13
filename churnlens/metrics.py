"""Binary metrics for the churn class (positive = churned)."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)


def compute(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    yp = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, yp),
        "precision": precision_score(y, yp, zero_division=0),
        "recall": recall_score(y, yp),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y, yp),
        "mcc": matthews_corrcoef(y, yp),
        "kappa": cohen_kappa_score(y, yp),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
