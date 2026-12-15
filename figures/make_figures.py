"""Rebuild the figures used in the README.

This runs exactly the pipeline from telco_churn_prediction.ipynb (same split,
same transformations, same models, same random_state) and writes four PNGs
next to this file:

    model_comparison.png     ROC AUC for all nine models
    roc_curves.png           ROC curves for the four best models
    confusion_matrix.png     Confusion matrix of the best model (Voting)
    feature_importances.png  Top 10 features from Gradient Boosting

Run it from the repository root:

    python figures/make_figures.py

It prints the results table so the numbers can be checked against the notebook
and the README.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

REPO = Path(__file__).resolve().parent.parent
FIGURES = Path(__file__).resolve().parent
DATA = REPO / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

ACCENT = "#2b6cb0"
MUTED = "#a8b6c4"
TEXT = "#1a202c"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#cbd5e0",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 13,
    "axes.titleweight": "semibold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "text.color": TEXT,
    "font.size": 11,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})


def load_and_prepare():
    """Clean, split, encode, scale and resample, in the notebook's order."""
    df = pd.read_csv(DATA)
    df = df.drop(columns=["customerID"])
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    x = df.drop(columns=["Churn"])
    y = df["Churn"]

    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    median_total = xtrain["TotalCharges"].median()
    xtrain["TotalCharges"] = xtrain["TotalCharges"].fillna(median_total)
    xtest["TotalCharges"] = xtest["TotalCharges"].fillna(median_total)

    cat_cols = xtrain.select_dtypes(include="object").columns.tolist()
    ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
    ohe.fit(xtrain[cat_cols])

    train_encoded = pd.DataFrame(
        ohe.transform(xtrain[cat_cols]), columns=ohe.get_feature_names_out(), index=xtrain.index
    )
    test_encoded = pd.DataFrame(
        ohe.transform(xtest[cat_cols]), columns=ohe.get_feature_names_out(), index=xtest.index
    )

    xtrain = pd.concat([xtrain.drop(columns=cat_cols), train_encoded], axis=1)
    xtest = pd.concat([xtest.drop(columns=cat_cols), test_encoded], axis=1)

    scaler = StandardScaler()
    xtrain[num_cols] = scaler.fit_transform(xtrain[num_cols])
    xtest[num_cols] = scaler.transform(xtest[num_cols])

    sampler = SMOTE(random_state=42)
    xtrain_res, ytrain_res = sampler.fit_resample(xtrain, ytrain)

    return xtrain_res, xtest, ytrain_res, ytest


def evaluate(name, model, xtest, ytest):
    pred = model.predict(xtest)
    prob = model.predict_proba(xtest)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(ytest, pred), 4),
        "Precision": round(precision_score(ytest, pred), 4),
        "Recall": round(recall_score(ytest, pred), 4),
        "F1": round(f1_score(ytest, pred), 4),
        "ROC_AUC": round(roc_auc_score(ytest, prob), 4),
    }


def fit_all(xtrain_res, ytrain_res, xtest, ytest):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Gaussian NB": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
        "SVM": CalibratedClassifierCV(SVC(kernel="rbf", C=1, gamma="scale", random_state=42),
                                      ensemble=False),
    }

    fitted = {}
    rows = []

    for name, model in models.items():
        model.fit(xtrain_res, ytrain_res)
        fitted[name] = model
        rows.append(evaluate(name, model, xtest, ytest))

    results = pd.DataFrame(rows).sort_values("ROC_AUC", ascending=False).reset_index(drop=True)

    base = [
        ("lr", LogisticRegression(max_iter=1000)),
        ("rf", RandomForestClassifier(n_estimators=300, random_state=42)),
        ("gb", GradientBoostingClassifier(random_state=42)),
    ]
    voting = VotingClassifier(estimators=base, voting="soft")
    stacking = StackingClassifier(estimators=base,
                                  final_estimator=LogisticRegression(max_iter=1000), cv=5)

    ensemble_rows = []
    for name, model in [("Voting", voting), ("Stacking", stacking)]:
        model.fit(xtrain_res, ytrain_res)
        fitted[name] = model
        ensemble_rows.append(evaluate(name, model, xtest, ytest))

    results = pd.concat([results, pd.DataFrame(ensemble_rows)], ignore_index=True)
    results = results.sort_values("ROC_AUC", ascending=False).reset_index(drop=True)

    return results, fitted


LABELS = {
    "Voting": "Voting (soft)",
    "SVM": "SVM (calibrated RBF)",
    "KNN": "KNN (k=5)",
}


def plot_model_comparison(results):
    data = results.sort_values("ROC_AUC")
    colors = [ACCENT if m == "Voting" else MUTED for m in data["Model"]]
    labels = [LABELS.get(m, m) for m in data["Model"]]

    fig, ax = plt.subplots(figsize=(9, 5.4))
    bars = ax.barh(labels, data["ROC_AUC"], color=colors, height=0.62)
    for bar, value in zip(bars, data["ROC_AUC"]):
        ax.text(value + 0.004, bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
                va="center", ha="left", fontsize=10, color=TEXT)

    ax.set_xlim(0.5, 0.9)
    ax.set_xlabel("ROC AUC on the held-out test set")
    ax.set_title("Nine models, ranked by ROC AUC")
    ax.xaxis.grid(True, color="#e2e8f0", linewidth=0.9)
    ax.set_axisbelow(True)
    fig.text(0.01, -0.02,
             "Blue bar = the selected model. Bars start at 0.5, the ROC AUC of random guessing. "
             "Test set: 1,409 customers, 26.5% churn.",
             fontsize=9, color="#4a5568")
    fig.savefig(FIGURES / "model_comparison.png")
    plt.close(fig)


def plot_roc_curves(results, fitted, xtest, ytest):
    top = list(results["Model"].head(4))
    colors = ["#1a365d", ACCENT, "#4a90c2", "#90cdf4"]

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, color in zip(top, colors):
        prob = fitted[name].predict_proba(xtest)[:, 1]
        fpr, tpr, _ = roc_curve(ytest, prob)
        ax.plot(fpr, tpr, color=color, linewidth=2.2,
                label=f"{name}  (AUC {roc_auc_score(ytest, prob):.4f})")

    ax.plot([0, 1], [0, 1], color="#a0aec0", linewidth=1.2, linestyle="--",
            label="Random guess  (AUC 0.5000)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves, four best models")
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax.grid(True, color="#e2e8f0", linewidth=0.9)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "roc_curves.png")
    plt.close(fig)


def plot_confusion_matrix(best_name, best_model, xtest, ytest):
    y_pred = best_model.predict(xtest)

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ConfusionMatrixDisplay.from_predictions(
        ytest, y_pred, display_labels=["Stayed", "Churned"],
        cmap="Blues", colorbar=False, ax=ax, values_format="d"
    )
    ax.grid(False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{best_name}: confusion matrix")
    fig.text(0.01, -0.02,
             "264 of 374 churners caught, with 222 false alarms. "
             "Accuracy 0.7644, recall 0.7059.",
             fontsize=9, color="#4a5568")
    fig.savefig(FIGURES / "confusion_matrix.png")
    plt.close(fig)


def plot_feature_importances(results, fitted, xtrain_res):
    tree_models = ["Decision Tree", "Random Forest", "Gradient Boosting"]
    tree_name = (results[results["Model"].isin(tree_models)]
                 .sort_values("ROC_AUC", ascending=False).iloc[0]["Model"])

    importance = pd.Series(fitted[tree_name].feature_importances_,
                           index=xtrain_res.columns).sort_values(ascending=False)
    top10 = importance.head(10)[::-1]

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    bars = ax.barh(top10.index, top10.values, color=ACCENT, height=0.62)
    for bar, value in zip(bars, top10.values):
        ax.text(value + 0.003, bar.get_y() + bar.get_height() / 2, f"{value:.4f}",
                va="center", ha="left", fontsize=9.5, color=TEXT)

    ax.set_xlim(0, top10.max() * 1.18)
    ax.set_xlabel("Importance")
    ax.set_title(f"Top 10 features, {tree_name}")
    ax.xaxis.grid(True, color="#e2e8f0", linewidth=0.9)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "feature_importances.png")
    plt.close(fig)

    return tree_name, importance


def main():
    xtrain_res, xtest, ytrain_res, ytest = load_and_prepare()
    results, fitted = fit_all(xtrain_res, ytrain_res, xtest, ytest)

    best_name = results.iloc[0]["Model"]
    best_model = fitted[best_name]

    plot_model_comparison(results)
    plot_roc_curves(results, fitted, xtest, ytest)
    plot_confusion_matrix(best_name, best_model, xtest, ytest)
    tree_name, importance = plot_feature_importances(results, fitted, xtrain_res)

    print(results.to_string(index=False))
    print()
    print(f"Best model: {best_name}")
    print(f"Feature importances from {tree_name}:")
    print(importance.head(10).round(4).to_string())
    print()
    print("Wrote model_comparison.png, roc_curves.png, "
          "confusion_matrix.png, feature_importances.png")


if __name__ == "__main__":
    main()
