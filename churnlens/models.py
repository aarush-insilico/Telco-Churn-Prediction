"""FT-Transformer, TabNet, Random Forest, XGBoost and a logistic-regression reference.

All models expose fit(X_train, y_train, seed) and predict_proba(X) -> P(churn).
Tuning and early stopping use the training data only (inner CV or an inner
validation split); the test set is touched once, at the end.
"""
import copy

import numpy as np
import torch
import torch.nn as nn
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier


def maybe_smote(X, y, use, seed):
    if not use:
        return X, y
    return SMOTE(random_state=seed).fit_resample(X, y)


# ── classical ───────────────────────────────────────────────────
class Logistic:
    name = "LogisticRegression"

    def fit(self, X, y, seed=42, smote=False):
        X, y = maybe_smote(np.asarray(X, float), y, smote, seed)
        self.m = LogisticRegression(max_iter=5000, C=1.0).fit(X, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))[:, 1]


class _Searched:
    n_iter = 20

    def fit(self, X, y, seed=42, smote=False):
        X, y = maybe_smote(np.asarray(X, float), y, smote, seed)
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        self.search = RandomizedSearchCV(self.base(seed), self.grid, n_iter=self.n_iter,
                                         scoring="roc_auc", cv=cv, random_state=seed, n_jobs=-1)
        self.search.fit(X, y)
        self.m = self.search.best_estimator_
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, float))[:, 1]


class RandomForest(_Searched):
    name = "RandomForest"
    grid = {"n_estimators": [200, 400, 600], "max_depth": [None, 6, 10, 14],
            "min_samples_leaf": [1, 3, 5, 10], "max_features": ["sqrt", "log2", 0.5]}

    def base(self, seed):
        return RandomForestClassifier(random_state=seed, n_jobs=-1)


class XGBoost(_Searched):
    name = "XGBoost"
    grid = {"n_estimators": [200, 400, 800], "max_depth": [2, 3, 4, 6],
            "learning_rate": [0.01, 0.03, 0.1], "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5],
            "reg_lambda": [1, 5, 10]}

    def base(self, seed):
        return XGBClassifier(random_state=seed, eval_metric="logloss", n_jobs=2, tree_method="hist")


# ── deep ────────────────────────────────────────────────────────
class _FTNet(nn.Module):
    """FT-Transformer (Gorishniy et al., 2021) for numeric inputs: every feature
    gets its own linear tokenizer, a [CLS] token is prepended, and the
    prediction is read from the [CLS] output."""

    def __init__(self, n_features, d=64, layers=3, heads=8, dropout=0.15):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_features, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_features, d))
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.w + self.b                   # (B, F, d)
        tok = torch.cat([self.cls.expand(len(x), -1, -1), tok], 1)
        return self.head(self.enc(tok)[:, 0]).squeeze(-1)


class FTTransformer:
    name = "FT-Transformer"

    def __init__(self, d=64, layers=3, lr=3e-4, epochs=150, patience=15, batch=128):
        self.cfg = dict(d=d, layers=layers, lr=lr, epochs=epochs, patience=patience, batch=batch)

    def fit(self, X, y, seed=42, smote=False):
        torch.manual_seed(seed); np.random.seed(seed)
        X = np.asarray(X, np.float32); y = np.asarray(y)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
        Xtr, ytr = maybe_smote(Xtr, ytr, smote, seed)
        c = self.cfg
        self.net = _FTNet(X.shape[1], c["d"], c["layers"])
        opt = torch.optim.AdamW(self.net.parameters(), lr=c["lr"], weight_decay=1e-5)
        pos_w = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w if not smote else None)
        Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
        best, wait, best_state = -1, 0, None
        for _ in range(c["epochs"]):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), c["batch"]):
                b = perm[i:i + c["batch"]]
                opt.zero_grad()
                loss_fn(self.net(Xt[b]), yt[b]).backward()
                opt.step()
            auc = roc_auc_score(yva, self.predict_proba(Xva))
            if auc > best:
                best, wait, best_state = auc, 0, copy.deepcopy(self.net.state_dict())
            else:
                wait += 1
                if wait >= c["patience"]:
                    break
        self.net.load_state_dict(best_state)
        self.val_auc = best
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        self.net.eval()
        return torch.sigmoid(self.net(torch.tensor(np.asarray(X, np.float32)))).numpy()


class TabNet:
    name = "TabNet"

    def __init__(self, n_d=16, n_a=16, n_steps=4, lr=2e-2, epochs=200, patience=20):
        self.cfg = dict(n_d=n_d, n_a=n_a, n_steps=n_steps, lr=lr, epochs=epochs, patience=patience)

    def fit(self, X, y, seed=42, smote=False):
        from pytorch_tabnet.tab_model import TabNetClassifier
        X = np.asarray(X, np.float32); y = np.asarray(y)
        Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
        Xtr, ytr = maybe_smote(Xtr, ytr, smote, seed)
        c = self.cfg
        self.m = TabNetClassifier(n_d=c["n_d"], n_a=c["n_a"], n_steps=c["n_steps"], seed=seed,
                                  optimizer_params=dict(lr=c["lr"]), mask_type="entmax",
                                  verbose=0, device_name="cpu")
        self.m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric=["auc"],
                   max_epochs=c["epochs"], patience=c["patience"], batch_size=256,
                   virtual_batch_size=128, weights=0 if smote else 1)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X, np.float32))[:, 1]


ALL = {"FT-Transformer": FTTransformer, "TabNet": TabNet, "RandomForest": RandomForest,
       "XGBoost": XGBoost, "LogisticRegression": Logistic}
