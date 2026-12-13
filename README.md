<div align="center">

# Telco-Churn-Prediction

### Predicting telecom customer churn with FT-Transformer, TabNet, Random Forest and XGBoost, evaluated without leakage

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-FT--Transformer-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-tuned-E0A030)](https://xgboost.ai/)
[![Data: IBM Telco](https://img.shields.io/badge/data-IBM%20Telco%20Churn-1f6feb)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CI](https://github.com/aarush-insilico/Telco-Churn-Prediction/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

7,032 customers &nbsp;|&nbsp; 5 models &nbsp;|&nbsp; 5 seeds &nbsp;|&nbsp; every number on real, untouched test customers

<img src="assets/methodology.png" width="55%" alt="Methodology"/>

</div>

---

## The problem

Losing a subscriber costs a telecom operator far more than keeping one, so the useful question is which customers are about to leave while there is still time to act. The IBM Telco Customer Churn sample has 7,043 customers, 19 attributes (demographics, services, contract, billing) and a yes/no churn label; about 26.5% churned.

<div align="center">
<img src="assets/eda_overview.png" width="95%" alt="Exploratory analysis"/>
</div>

Month-to-month contracts, fibre-optic internet and electronic-cheque payment carry the highest churn rates, and churners cluster at short tenure and high monthly charges.

## Protocol

For each of 5 seeds:

1. Drop `customerID`; drop the 11 customers with blank `TotalCharges` (all have tenure 0).
2. Binary categoricals to 0/1, multi-valued ones one-hot.
3. Stratified 80/20 split of the real customers. The test set keeps the true 26.5% churn rate.
4. z-score `tenure`, `MonthlyCharges` and `TotalCharges` with statistics from the training part.
5. Tune inside the training part only: 5-fold CV random search (20 draws, ROC-AUC) for RF and XGBoost; an inner 15% validation split for early stopping of FT-Transformer and TabNet.
6. Score the test set once.

| Model | Configuration |
|---|---|
| FT-Transformer | per-feature linear tokenizer + [CLS], 3 pre-norm transformer layers, d = 64, 8 heads, AdamW 3e-4, class-weighted BCE, early stopping on validation AUC |
| TabNet | n_d = n_a = 16, 4 steps, entmax masks, class weights, early stopping on validation AUC |
| Random Forest | 200 to 600 trees, depth / leaf size / max_features searched |
| XGBoost | 200 to 800 trees, depth 2 to 6, learning rate, subsampling and L2 searched |
| Logistic regression | reference baseline |

## Results

Held-out test set (1,407 real customers), mean ± sd over 5 seeds, decision threshold 0.5:

| Model | Accuracy | Precision | Recall | Specificity | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.800 ± 0.005 | 0.655 ± 0.011 | 0.524 ± 0.015 | 0.900 ± 0.004 | 0.582 ± 0.012 | 0.457 ± 0.014 | 0.846 ± 0.010 | 0.671 ± 0.007 |
| Logistic regression | 0.797 ± 0.008 | 0.637 ± 0.021 | 0.549 ± 0.008 | 0.887 ± 0.009 | 0.590 ± 0.012 | 0.458 ± 0.018 | 0.842 ± 0.011 | 0.656 ± 0.014 |
| Random Forest | 0.797 ± 0.003 | 0.658 ± 0.009 | 0.497 ± 0.023 | 0.906 ± 0.007 | 0.566 ± 0.013 | 0.445 ± 0.010 | 0.842 ± 0.009 | 0.661 ± 0.011 |
| FT-Transformer | 0.747 ± 0.018 | 0.516 ± 0.022 | 0.785 ± 0.028 | 0.733 ± 0.029 | 0.623 ± 0.016 | 0.467 ± 0.023 | 0.840 ± 0.010 | 0.653 ± 0.008 |
| TabNet | 0.740 ± 0.014 | 0.508 ± 0.017 | 0.772 ± 0.032 | 0.728 ± 0.022 | 0.612 ± 0.016 | 0.451 ± 0.024 | 0.829 ± 0.008 | 0.638 ± 0.011 |

All five models land within about 0.02 ROC-AUC of each other, and a plain logistic regression is as good as anything else. On this dataset the ranking signal is mostly in contract type, tenure and charges, which every model can pick up. The deep models trade accuracy for recall because they were trained with class weights; move the threshold and the trees can do the same. For a retention campaign, recall on churners is usually what matters, so pick the threshold from the cost of a missed churner against the cost of a wasted offer.

<div align="center">
<img src="assets/roc.png" width="46%" alt="ROC"/>
<img src="assets/calibration.png" width="40%" alt="Calibration"/>
</div>

<div align="center">
<img src="assets/confusion_matrices.png" width="95%" alt="Confusion matrices"/>
</div>

<div align="center">
<img src="assets/shap_xgboost.png" width="60%" alt="SHAP for XGBoost"/>
</div>

## Why these numbers are lower than the paper's

The conference paper reported 84.49% accuracy and 0.9242 ROC-AUC for the FT-Transformer, ahead of TabNet (81.55% / 0.8903), XGBoost (79.47% / 0.8742) and Random Forest (78.94% / 0.8732). Those runs differed from the protocol above in four ways:

1. SMOTE was applied to the full dataset before the 80/20 split, so the test set was balanced 50/50 and included synthetic churners interpolated from customers in the training set.
2. The FT-Transformer's hyperparameter grid and best epoch, and TabNet's early stopping, were selected on the test set.
3. Random Forest and XGBoost used small fixed grids (5 to 15 trees, depth 2 to 5).
4. The network called FT-Transformer embedded the whole feature vector as a single token, so self-attention had only one position to attend over.

`scripts/leakage_demo.py` isolates the first point with one fixed XGBoost over 5 seeds:

| Protocol | Test customers | Test churn rate | Accuracy | F1 | MCC | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| SMOTE on all data, then split | 2,066 | 50.0% | 0.854 | 0.853 | 0.708 | 0.940 | 0.949 |
| Split, then SMOTE on training only | 1,407 | 26.6% | 0.775 | 0.610 | 0.456 | 0.833 | 0.649 |

<div align="center">
<img src="assets/leakage_demo.png" width="70%" alt="Leakage demo"/>
</div>

The numbers in the Results table are the ones to compare against other work.

## Quick start

```bash
git clone https://github.com/aarush-insilico/Telco-Churn-Prediction.git
cd Telco-Churn-Prediction
pip install -r requirements.txt
```

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) into `data/`, then:

```bash
export OMP_NUM_THREADS=1        # stops PyTorch, XGBoost and joblib fighting over a small CPU
python scripts/eda.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
python scripts/benchmark.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --seeds 0 1 2 3 4
python scripts/benchmark.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv --smote    # SMOTE inside train only
python scripts/leakage_demo.py --data data/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The full 5-seed benchmark takes about 25 minutes on a 2-core CPU, most of it the FT-Transformer and the Random Forest search. `python tests/test_pipeline.py` runs everything on a synthetic table in about 20 seconds.

## Repository layout

```
Telco-Churn-Prediction/
├── churnlens/
│   ├── data.py       cleaning, encoding, stratified split, train-only scaling
│   ├── models.py     FT-Transformer, TabNet, Random Forest, XGBoost, logistic regression
│   └── metrics.py    accuracy to Brier score for the churn class
├── scripts/          eda, benchmark, leakage_demo
├── tests/
└── assets/           figures from the runs above and the paper's methodology diagram
```

## Authors

Aarush Aggarwal, Piyush Taneja, Kashyap Seth and Husanbir Singh Pannu, Thapar Institute of Engineering & Technology, Patiala.

## Citation

```bibtex
@inproceedings{aggarwal2025churn,
  author    = {Aggarwal, Aarush and Taneja, Piyush and Seth, Kashyap and Pannu, Husanbir Singh},
  title     = {Predicting Telecom Customer Churn Utilising Machine Learning Models},
  booktitle = {World Skill Conference of Universal Data Analytics and Sciences (WorldSUAS)},
  publisher = {IEEE},
  year      = {2025}
}
```

## License

Code under MIT, see [LICENSE](LICENSE). The Telco dataset is an IBM sample and is not redistributed here.
