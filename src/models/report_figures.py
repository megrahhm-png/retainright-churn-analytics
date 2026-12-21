"""Validation figures and tables for the Module 4 Model Validation Report (test split, scored once).

Run after training:  python -m src.models.report_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve  # noqa: E402

FIG = Path("reports/figures")
NAMES = {"logistic_regression": "Logistic regression", "random_forest": "Random forest", "xgboost": "XGBoost",
         "catboost": "CatBoost",
         "champion_calibrated": "Champion (calibrated)", "baseline_majority_class": "Majority-class baseline"}
COLORS = {"logistic_regression": "#7A7A7A", "random_forest": "#B59B00", "xgboost": "#000000", "catboost": "#E0C200",
          "baseline_majority_class": "#C8C8C8"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False})


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    res = json.loads(Path("reports/model_results.json").read_text())
    te = pd.read_parquet("reports/predictions_test.parquet")
    y = te["Churn"].astype(int).to_numpy()
    thr = res["threshold"]

    # Comparison table
    rows = []
    for key in ["baseline_majority_class", "logistic_regression", "random_forest", "xgboost", "catboost",
                "champion_calibrated"]:
        r = res["results"][key]
        t = r["test"]
        rows.append({"Model": NAMES[key], "CV ROC-AUC": r.get("cv_roc_auc"), "Val ROC-AUC": r["validation"]["roc_auc"],
                     "Test ROC-AUC": t["roc_auc"], "PR-AUC": t["pr_auc"], "Top-decile lift": t["top_decile_lift"],
                     "Accuracy": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"], "F1": t["f1"],
                     "Brier": t["brier"]})
    pd.DataFrame(rows).round(3).to_csv("reports/model_comparison.csv", index=False)

    # ROC curves
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for key in ["logistic_regression", "random_forest", "xgboost", "catboost"]:
        fpr, tpr, _ = roc_curve(y, te[f"score_{key}"])
        ax.plot(fpr, tpr, color=COLORS[key], lw=2,
                label=f"{NAMES[key]} (AUC {res['results'][key]['test']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", label="Baseline / random (AUC 0.500)")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "roc_curves.png", dpi=200)
    plt.close(fig)

    # Precision-recall curves
    fig, ax = plt.subplots(figsize=(6.2, 5))
    for key in ["logistic_regression", "random_forest", "xgboost", "catboost"]:
        p, r, _ = precision_recall_curve(y, te[f"score_{key}"])
        ax.plot(r, p, color=COLORS[key], lw=2,
                label=f"{NAMES[key]} (PR-AUC {res['results'][key]['test']['pr_auc']:.3f})")
    ax.axhline(y.mean(), ls="--", color="#BBBBBB", label=f"Base rate {y.mean():.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "pr_curves.png", dpi=200)
    plt.close(fig)

    # Confusion matrix (champion, calibrated, operating threshold)
    pred = (te["score_champion_calibrated"] >= thr).astype(int)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Stays", "Churns"], cmap="Greys",
                                            colorbar=False, ax=ax, values_format=",")
    ax.set_xlabel("Predicted (flagged = top 20%)")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Calibration (reliability) plot - the classification analogue of a residual plot
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for key, lab, col in [(res["champion"], f"{NAMES[res['champion']]} (uncalibrated)", "#B59B00"),
                          ("champion_calibrated", "Champion (calibrated)", "#000000")]:
        fp, mp = calibration_curve(y, np.clip(te[f"score_{key}"], 0, 1), n_bins=10, strategy="quantile")
        ax.plot(mp, fp, marker="o", lw=2, color=col, label=lab)
    ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed churn rate")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "calibration.png", dpi=200)
    plt.close(fig)

    # Cumulative gains / lift by decile
    order = np.argsort(-te["score_champion_calibrated"].to_numpy(), kind="mergesort")
    deciles = np.array_split(y[order], 10)
    lift = [d.mean() / y.mean() for d in deciles]
    pd.DataFrame({"decile": range(1, 11), "churn_rate": [d.mean() for d in deciles], "lift": lift}).round(3).to_csv(
        "reports/lift_by_decile.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    bars = ax.bar(range(1, 11), lift, color=["#FEF323" if i < 2 else "#BDBDBD" for i in range(10)],
                  edgecolor="#000000", lw=0.6)
    for b, v in zip(bars, lift, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=9)
    ax.axhline(1, color="#000000", lw=0.8, ls="--")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Risk decile (1 = highest score)")
    ax.set_ylabel("Lift over base churn rate")
    fig.tight_layout()
    fig.savefig(FIG / "lift_by_decile.png", dpi=200)
    plt.close(fig)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
