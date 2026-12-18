# SupplyChainIQ — Supply Chain Late Delivery Risk Prediction

**SupplyChainIQ** is an end-to-end machine learning project that predicts whether a supply-chain order will be delivered late **at the moment of order placement** (before shipment begins), using the DataCo Smart Supply Chain dataset (`180,519` order-item records across `65,752` unique orders from Jan 2015 to Jan 2018).

---

## Problem Statement & Leakage-Free Design

A common pitfall in delivery-delay modeling is **target leakage** — accidentally including post-order or post-shipment columns in the feature matrix. SupplyChainIQ enforces strict pre-shipment feature auditing:

- **Excluded post-order / leakage columns**:
  - `Delivery Status` (directly reveals `Late delivery`)
  - `Days for shipping (real)` (actual shipping duration, unavailable at order placement)
  - `shipping date (DateOrders)` (post-order timestamp)
  - `Order Status` (post-order lifecycle status)
  - `calculated_delay` (derived from `Days for shipping (real) > Days for shipment (scheduled)`)
- **Excluded identifiers & redundant columns**: `Order Id` (retained only for grouped splitting), `Customer Id`, `Order Item Id`, PII, constant columns, and exact duplicate financial columns.
- **Excluded uncertain financial columns**: `Benefit per order` and `Order Item Profit Ratio` (pre-shipment availability unverified), leaving **22 conservative pre-shipment features** (10 categorical, 12 numerical).

---

## Chronological Validation Results (Jan 2015–Dec 2017 Train → Jan 2018 Holdout)

- **Training set**: `178,396` records (`63,629` unique orders)
- **Testing set**: `2,123` records (`2,123` unique orders)

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** (Best ROC-AUC) | 69.76% | 82.80% | 58.41% | 68.50% | **0.7500** |
| **Random Forest** (`max_depth=16, min_samples_leaf=10`) | 69.57% | 81.73% | **59.16%** | 68.64% | 0.7439 |
| **XGBoost** (`n_estimators=200, max_depth=6`) | **69.95%** | **83.04%** | 58.58% | **68.69%** | 0.7436 |

### Threshold Tuning (Logistic Regression)

| Threshold | Accuracy | Precision | Recall | F1 Score |
|---:|---:|---:|---:|---:|
| 0.35 | 61.38% | 60.26% | **92.13%** | **72.87%** |
| 0.40 | 62.69% | 61.76% | 88.54% | 72.76% |
| 0.45 | 69.10% | 78.34% | 62.34% | 69.43% |
| 0.50 | 69.76% | 82.80% | 58.41% | 68.50% |
| 0.55 | 69.76% | 85.59% | 55.65% | 67.44% |
| 0.60 | 69.90% | **86.01%** | 55.56% | 67.51% |

---

## Key Visuals

- [ROC Curve Comparison](docs/figures/roc_comparison.png)
- [Threshold Trade-off](docs/figures/threshold_tradeoff.png)
- [SHAP Top Features (XGBoost)](docs/figures/shap_top_features.png)

---

## Project Structure

```text
supplychain/
├── data/
│   ├── raw/                  # DataCoSupplyChainDataset.csv & DescriptionDataCoSupplyChain.csv
│   └── processed/            # supplychain_candidate_dataset.csv & supplychain_modeling_dataset.csv
├── docs/
│   ├── eda summaey           # Iterative EDA & modeling notes
│   └── figures/              # ROC, threshold, and SHAP plots
├── models/                   # Saved pipelines (best_model.pkl, logistic_regression, random_forest, xgboost)
├── notebooks/
│   └── 01_data_exploration.ipynb
├── src/
│   ├── data/                 # inspect_dataset.py, load_data.py
│   ├── features/             # feature_config.py (leakage guards + ColumnTransformer)
│   ├── models/               # train.py, predict.py
│   └── evaluation/           # metrics.py, explain.py
├── tests/
│   └── test_supplychainiq.py
└── requirements.txt
```

---

## Quickstart

```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Train & evaluate all models chronologically
python -m src.models.train

# 3. Generate ROC, threshold, and SHAP plots
python -m src.evaluation.explain

# 4. Run automated leakage & pipeline tests
python -m unittest discover -s tests -v
```
