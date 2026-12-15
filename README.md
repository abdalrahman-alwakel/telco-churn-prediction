# Telco Customer Churn Prediction

End-to-end churn prediction on the IBM Telco Customer Churn dataset: 7,043 telecom customers, 19 account features, nine classifiers compared, and a soft-voting ensemble that catches 71% of the customers who actually leave.

The whole workflow lives in one executed notebook, so every table, chart and score below can be checked without running anything.

## The business question

Which customers are about to cancel, and which parts of their account actually predict it?

Churn is rare here (26.5% of customers) and the two mistakes are not equally expensive: a missed churner costs the customer's whole lifetime value, while a wasted retention offer costs a discount. That is why the models are judged on **recall on churners and ROC AUC**, not on accuracy alone. A model that predicts "nobody churns" would score 73.5% accuracy and be useless.

## Dataset

| | |
|---|---|
| Source | IBM sample dataset, published on Kaggle as [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Rows | 7,043 customers |
| Columns | 21 (19 features after dropping the ID, plus the target) |
| Target | `Churn`: 1,869 churned (26.5%), 5,174 stayed |
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv`, included in this repo so the results are reproducible |

Each row is one customer snapshot: services subscribed, contract type, payment method, monthly and total charges, and tenure.

## Approach

1. **Inspect** the data: shape, dtypes, unique values per column, summary statistics.
2. **Clean**: drop `customerID`; map `Churn` from Yes/No to 1/0; convert `TotalCharges` to numeric, which exposes 11 blanks (all customers with `tenure = 0`, i.e. brand new accounts). Duplicate rows were checked and kept: they are different customers on identical plans. IQR fences on `tenure`, `MonthlyCharges` and `TotalCharges` found no outliers, so nothing was removed.
3. **Split before transforming**: 80/20 stratified split with `random_state=42` gives 5,634 training rows and 1,409 test rows, both at a 26.54% churn rate.
4. **Transform using training statistics only**: fill the 11 missing `TotalCharges` with the training median (1,398.12), one-hot encode the categorical columns (`drop="first"`, `handle_unknown="ignore"`) to 30 features, then standardize the three numeric columns.
5. **Handle imbalance on the training set only**: SMOTE takes the training data from 5,634 rows to 8,278, balanced 4,139 / 4,139. The test set is left untouched, so the scores below are measured on real class proportions.
6. **Train and compare** seven classifiers: logistic regression, decision tree, KNN, Gaussian naive Bayes, random forest, gradient boosting and a calibrated RBF SVM.
7. **Ensembles**: a soft-voting classifier and a stacking classifier over logistic regression, random forest and gradient boosting.
8. **Evaluate** on the held-out test set with accuracy, precision, recall, F1 and ROC AUC, plus a confusion matrix, a classification report and ROC curves.

The split, the imputation, the encoding, the scaling and SMOTE are all fitted on training data only, so no information from the test set leaks into the models.

## Results

Test set: 1,409 customers (374 churners, 1,035 non-churners). Sorted by ROC AUC.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Voting (soft)** | 0.7644 | 0.5432 | **0.7059** | 0.6140 | **0.8409** |
| Gradient Boosting | **0.7743** | 0.5603 | 0.6952 | **0.6205** | 0.8390 |
| Logistic Regression | 0.7317 | 0.4966 | 0.7861 | 0.6087 | 0.8360 |
| Random Forest | 0.7715 | 0.5695 | 0.5695 | 0.5695 | 0.8265 |
| Stacking | 0.7807 | **0.5931** | 0.5535 | 0.5726 | 0.8246 |
| SVM (calibrated RBF) | 0.7530 | 0.5250 | 0.7299 | 0.6107 | 0.8208 |
| Gaussian NB | 0.6615 | 0.4314 | **0.8663** | 0.5760 | 0.8083 |
| KNN (k=5) | 0.6991 | 0.4576 | 0.7219 | 0.5602 | 0.7687 |
| Decision Tree | 0.7218 | 0.4800 | 0.5775 | 0.5243 | 0.6755 |

**The soft-voting ensemble wins on the metric that matters**: it ranks first on ROC AUC (0.8409) and catches 70.6% of the churners in the test set. Gradient Boosting is a close second with slightly higher accuracy and precision, and Stacking has the best precision and accuracy of all (0.5931 / 0.7807) but misses far more churners, which is the wrong trade here.

The confusion matrix for the ensemble, on the 1,409 test customers (derived from the notebook's classification report, not printed by it):

| | Predicted stay | Predicted churn |
|---|---|---|
| **Actually stayed** | 813 | 222 |
| **Actually churned** | 110 | 264 |

So 264 of the 374 real churners are flagged, at the cost of 222 false alarms: fewer false alarms than churners caught, which is what makes this model usable. Naive Bayes and logistic regression push recall higher still (0.87 and 0.79) but with precision near 0.43-0.50, and their AUC is lower.

## What predicts churn

Feature importances from Gradient Boosting, the best tree-based model (the ensemble itself has no importances to read):

| Feature | Importance |
|---|---|
| `Contract_Two year` | 0.2104 |
| `tenure` | 0.1463 |
| `Contract_One year` | 0.1452 |
| `InternetService_Fiber optic` | 0.0918 |
| `PaymentMethod_Electronic check` | 0.0856 |
| `PaperlessBilling_Yes` | 0.0446 |
| `OnlineSecurity_Yes` | 0.0354 |
| `Dependents_Yes` | 0.0299 |
| `TechSupport_Yes` | 0.0292 |
| `StreamingMovies_Yes` | 0.0278 |

Contract type is the dominant signal: being on a one- or two-year contract is what separates stayers from leavers, which means month-to-month customers are the population to work on. Tenure, fiber optic internet and paying by electronic check come next, and the smaller negative signals (online security, tech support, dependents) all point the same way: customers with more of the account locked in stay longer.

## What it is useful for, and what it cannot do

**Useful for:** ranking an existing customer base by churn risk so a retention team can spend offers on the customers most likely to leave; explaining which account attributes drive that risk; and setting a decision threshold that matches the real cost of a missed churner versus a wasted offer.

**Limits, stated plainly:**

- The data is a single snapshot. There is no time dimension, so the model cannot see a customer's recent behaviour change, which is usually the strongest early warning.
- With these 19 fields the ceiling is roughly 78-80% accuracy. More gains would come from better features (recent contract or payment changes, usage trends) rather than from another model on the same table.
- At the default 0.5 threshold, 54% precision means about half of the customers flagged would not have churned. The threshold should be tuned to the actual cost of a retention offer before anyone acts on the output.
- The test set is 1,409 rows, so differences below roughly 0.01 ROC AUC between models are not meaningful.
- No probability calibration or cost analysis is included; the scores are ranking signals, not money.

## Repository contents

```
.
├── README.md
├── telco_churn_prediction.ipynb                      # the full workflow, executed with outputs
├── WA_Fn-UseC_-Telco-Customer-Churn.csv              # the dataset
├── requirements.txt
├── .gitignore
└── LICENSE                                           # MIT
```

## How to run it

1. Python 3.10 (the notebook was run on 3.10.12). The pinned versions in `requirements.txt` are the ones it ran with; `numpy` and `jupyter` are unpinned because their versions were not recorded.
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. `WA_Fn-UseC_-Telco-Customer-Churn.csv` must sit in the same folder as the notebook; it already does in this repo.
4. Open `telco_churn_prediction.ipynb` and run all cells top to bottom. The notebook reads the CSV by relative path, so run it from this folder. Everything is deterministic (`random_state=42` throughout), so the scores should reproduce exactly.
5. A full run takes a couple of minutes; SMOTE, the SVM and the ensembles are the slow parts.

## Author

[Abdelrahman Fathallah](https://github.com/abdalrahman-alwakel) — business administration and finance student at Alexandria University, learning machine learning with Python.
