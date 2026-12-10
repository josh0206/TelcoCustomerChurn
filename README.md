# Telco Customer Churn Prediction

Binary classification of customer churn on the **Telco Customer Churn** dataset
([Kaggle: blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)),
using **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest** (scikit-learn).

## Contents

| Path | Description |
|------|-------------|
| `telco_churn_classification.ipynb` | Main notebook: EDA (Task 1), preprocessing, models, tuning and evaluation (Task 2) |
| `telco_churn_classification.py` | Same code exported as a plain Python script (for the report appendix) |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset (7,043 customers, 21 columns) |
| `figures/` | All charts produced by the notebook |
| `results/model_comparison.csv` | Test-set metrics for every model in both experimental settings |
| `results/best_hyperparameters.csv` | Best GridSearchCV hyperparameters per model |

## Method summary

1. **Data cleaning**: `TotalCharges` converted to numeric; its 11 blank values all belong to new customers with `tenure = 0`, so they are set to 0. `customerID` dropped. No duplicates.
2. **EDA**: class distribution, numeric distributions and box plots, churn rate per categorical feature, tenure/contract analysis, correlation heatmap.
3. **Preprocessing**: stratified 80/20 train/test split; `StandardScaler` on numeric features and `OneHotEncoder` on categorical features inside a `Pipeline`, so nothing is fitted on test data.
4. **Experimental settings**: (1) default hyperparameters, (2) `GridSearchCV` with stratified 5-fold CV, scoring = F1 of the churn class.
5. **Evaluation**: accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves, feature importance.

## Results (test set, 1,409 customers)

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|---------|---------:|----------:|-------:|---:|--------:|
| KNN | Baseline | 0.762 | 0.554 | 0.532 | 0.543 | 0.777 |
| KNN | Tuned | 0.773 | 0.573 | 0.564 | 0.569 | 0.826 |
| Logistic Regression | Baseline | 0.806 | 0.657 | 0.559 | 0.604 | 0.842 |
| Logistic Regression | Tuned | 0.742 | 0.510 | 0.786 | 0.618 | 0.841 |
| Random Forest | Baseline | 0.781 | 0.612 | 0.481 | 0.539 | 0.821 |
| Random Forest | Tuned | 0.757 | 0.529 | 0.778 | **0.630** | 0.840 |

Best hyperparameters:
* KNN: `n_neighbors=33`, `weights="uniform"`, `metric="manhattan"`
* Logistic Regression: `C=0.1`, `penalty="l2"`, `class_weight="balanced"`
* Random Forest: `n_estimators=100`, `max_depth=10`, `min_samples_split=2`, `min_samples_leaf=4`, `class_weight="balanced"`

## How to run

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook telco_churn_classification.ipynb
```

Run all cells from the repository root (the notebook reads `data/` and writes to `figures/` and `results/`).
The full run takes about 3 minutes; the random seed is fixed (`RANDOM_STATE = 42`), so results are reproducible.
