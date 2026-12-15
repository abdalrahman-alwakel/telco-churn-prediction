# Telco Customer Churn Prediction

Nine classifiers compared on 7,043 telecom customers, with a soft-voting ensemble catching **71% of the customers who actually churn** at 0.84 ROC AUC.

![Python](https://img.shields.io/badge/python-3.10-3776ab?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-f7931e?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-2f855a)
![Status](https://img.shields.io/badge/status-complete-2b6cb0)

## Contents

- [Key findings](#key-findings)
- [The business question](#the-business-question)
- [Dataset](#dataset)
- [Results](#results)
- [What predicts churn](#what-predicts-churn)
- [Approach](#approach)
- [Repository layout](#repository-layout)
- [How to run it](#how-to-run-it)
- [What I would do next](#what-i-would-do-next)

## Key findings

- **The soft-voting ensemble is the best model on the metric that matters.** ROC AUC **0.8409** and recall **0.7059**: it flags 264 of the 374 real churners in the test set, at the cost of 222 false alarms.
- **Gradient Boosting is a near-tie with the better precision.** ROC AUC 0.8390, accuracy **0.7743**, precision 0.5603, F1 0.6205. If a wasted retention offer costs more than a missed churner, this is the model to ship.
- **Contract length carries most of the signal.** In the best tree model, `Contract_Two year` (0.2104) and `Contract_One year` (0.1452) outrank every other feature, with `tenure` (0.1463) alongside them. Month-to-month customers are the population to work on.
- **The top six models sit within 0.02 ROC AUC of each other.** On these 19 snapshot fields the ceiling is roughly 78-80% accuracy, so the next real gain comes from better features and a tuned decision threshold, not from another model on the same table.

## The business question

Which customers are about to cancel, and which parts of their account actually predict it?

Churn is rare here (26.5% of customers), so accuracy alone is misleading: a model that predicts "nobody churns" would score 73.5% and be useless. The two mistakes are also not equally expensive. A missed churner costs the customer's whole lifetime value; a wasted retention offer costs a discount. That is why the models are judged on **recall on churners and ROC AUC**.

## Dataset

| | |
|---|---|
| Source | IBM sample dataset, published on Kaggle as [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) |
| Rows | 7,043 customers |
| Columns | 21 (19 features after dropping the ID, plus the target) |
| Target | `Churn`: 1,869 churned (26.5%), 5,174 stayed |
| File | `WA_Fn-UseC_-Telco-Customer-Churn.csv`, included in this repo so every number is reproducible |

Each row is one customer snapshot: subscribed services, contract type, payment method, monthly and total charges, and tenure.

## Results

Every model is trained on the SMOTE-balanced training set and scored once on the untouched 1,409-customer test set (374 churners, 1,035 non-churners).

![ROC AUC of all nine models](figures/model_comparison.png)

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

Stacking has the best accuracy and precision of all (0.7807 / 0.5931) but misses far more churners, which is the wrong trade here. Naive Bayes and logistic regression push recall higher still (0.87 and 0.79) with precision near 0.43-0.50, so most of what they flag is noise.

The confusion matrix of the selected model, on the 1,409 test customers:

![Confusion matrix of the voting ensemble](figures/confusion_matrix.png)

264 of 374 real churners are caught for 222 false alarms, so the model is usable as a ranking for a retention team. At the default 0.5 threshold, though, about half the customers it flags would not have churned.

![ROC curves of the four best models](figures/roc_curves.png)

The four best models trace almost the same curve, which is the honest picture: on this table, model choice moves ROC AUC by hundredths, not tenths.

## What predicts churn

Feature importances from Gradient Boosting, the best tree-based model (the ensemble itself has no importances to read):

![Top 10 feature importances](figures/feature_importances.png)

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

Contract type is the dominant signal: being on a one- or two-year contract is what separates stayers from leavers. Tenure, fiber optic internet and paying by electronic check come next, and the smaller signals (online security, tech support, dependents) all point the same way. Customers with more of the account locked in stay longer.

## Approach

1. **Inspect** the data: shape, dtypes, unique values per column, summary statistics.
2. **Clean**: drop `customerID`; map `Churn` from Yes/No to 1/0; convert `TotalCharges` to numeric, which exposes 11 blanks (all customers with `tenure = 0`, i.e. brand new accounts). Duplicate rows were checked and kept: they are different customers on identical plans. IQR fences on `tenure`, `MonthlyCharges` and `TotalCharges` found no outliers, so nothing was removed.
3. **Split before transforming**: 80/20 stratified split with `random_state=42` gives 5,634 training rows and 1,409 test rows, both at a 26.54% churn rate.
4. **Transform using training statistics only**: fill the 11 missing `TotalCharges` with the training median (1,398.12), one-hot encode the categorical columns (`drop="first"`, `handle_unknown="ignore"`) to 30 features, then standardize the three numeric columns.
5. **Handle imbalance on the training set only**: SMOTE takes the training data from 5,634 rows to 8,278, balanced 4,139 / 4,139. The test set is left untouched, so the scores above are measured on real class proportions.
6. **Train and compare** seven classifiers: logistic regression, decision tree, KNN, Gaussian naive Bayes, random forest, gradient boosting and a calibrated RBF SVM.
7. **Ensembles**: a soft-voting classifier and a stacking classifier over logistic regression, random forest and gradient boosting.
8. **Evaluate** on the held-out test set with accuracy, precision, recall, F1 and ROC AUC, plus a confusion matrix, a classification report and ROC curves.

The split, the imputation, the encoding, the scaling and SMOTE are all fitted on training data only, so no information from the test set leaks into the models.

## Repository layout

```
.
├── README.md
├── telco_churn_prediction.ipynb                      # the full workflow, executed with outputs
├── WA_Fn-UseC_-Telco-Customer-Churn.csv              # the dataset
├── requirements.txt
├── .gitignore
├── LICENSE                                           # MIT
└── figures/
    ├── make_figures.py                               # rebuilds every PNG below
    ├── model_comparison.png
    ├── roc_curves.png
    ├── confusion_matrix.png
    └── feature_importances.png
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
6. To regenerate the README figures on their own, from the repository root:
   ```bash
   python figures/make_figures.py
   ```
   The script runs the same pipeline as the notebook and prints the results table, so the numbers in the images can be checked against the numbers above.

## What I would do next

- **Tune the decision threshold** against the real cost of a retention offer instead of using 0.5. At 0.5 the model catches 71% of churners with about half of its flags wrong; the right cut depends on what an offer costs versus what a lost customer costs.
- **Add features that carry time**: recent contract or payment changes, drops in usage, support tickets in the last 30 days. The current table is one snapshot per customer, which is why every model plateaus near 0.84 ROC AUC.
- **Calibrate the probabilities** (isotonic or Platt scaling) so a predicted 0.8 can be read as an 80% chance, which is what a retention team needs to rank and budget.
- **Test the ensemble against a cost-sensitive single model** (class weights or scale_pos_weight) rather than SMOTE, which often generalizes better when the deployment population keeps its real churn rate.
- **Validate on a later cohort.** The test set is 1,409 rows from the same snapshot, so differences below roughly 0.01 ROC AUC between models are not meaningful.

## Author

[Abdelrahman Fathallah](https://github.com/abdalrahman-alwakel), business administration and finance student at Alexandria University, learning machine learning with Python.

Dataset: IBM Telco Customer Churn, released for public use. Code and figures: MIT license.
