"""Module 5 diagnostics for the instructor's "reduce test error" feedback.

1. Learning curve: refit the champion's pipeline on 10-100% of the training split and score validation. A large,
   shrinking train-validation gap with a flattening validation curve means the error is mostly irreducible noise
   in the available fields, not under-tuning.
2. Threshold scan (test): accuracy and flag rate across probability cut-offs, showing why accuracy at the 20% call
   budget sits near the majority-class rate even though the model ranks customers well above chance.

Run: python -m src.models.learning_curve
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402

from src.models.features import split_frame  # noqa: E402
from src.models.train import DATA, MODEL_PATH  # noqa: E402

OUT = Path("reports/learning_curve_threshold.json")
FIG = Path("reports/figures")


def main() -> dict:
    df = pd.read_parquet(DATA)
    X_tr, y_tr = split_frame(df, "train")
    X_va, y_va = split_frame(df, "validation")
    X_te, y_te = split_frame(df, "test")
    bundle = joblib.load(MODEL_PATH)
    base = bundle["model"].calibrated_classifiers_[0].estimator

    curve = {}
    for frac in [0.1, 0.25, 0.5, 0.75, 1.0]:
        scores = []
        for seed in ([0, 1, 2] if frac < 1 else [0]):
            idx = X_tr.sample(frac=frac, random_state=seed).index
            m = clone(base).fit(X_tr.loc[idx], y_tr.loc[idx])
            scores.append((roc_auc_score(y_tr.loc[idx], m.predict_proba(X_tr.loc[idx])[:, 1]),
                           roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])))
        a = np.array(scores)
        curve[str(frac)] = {"rows": int(len(idx)), "train_auc": round(float(a[:, 0].mean()), 4),
                            "validation_auc": round(float(a[:, 1].mean()), 4)}
        print(frac, curve[str(frac)], flush=True)

    p_va = bundle["model"].predict_proba(X_va)[:, 1]
    p_te = bundle["model"].predict_proba(X_te)[:, 1]
    grid = [round(t, 2) for t in np.arange(0.20, 0.71, 0.05)]
    scan = {str(t): {"flag_rate": round(float((p_te >= t).mean()), 4),
                     "accuracy": round(float(accuracy_score(y_te, p_te >= t)), 4)} for t in grid}
    t_acc = max(grid, key=lambda t: accuracy_score(y_va, p_va >= t))   # chosen on validation, not test
    out = {"learning_curve": curve, "threshold_scan_test": scan,
           "budget_threshold": bundle["threshold"],
           "budget_flag_rate_test": round(float((p_te >= bundle["threshold"]).mean()), 4),
           "accuracy_max_threshold_from_validation": t_acc,
           "test_accuracy_at_accuracy_max_threshold": round(float(accuracy_score(y_te, p_te >= t_acc)), 4),
           "majority_class_accuracy_test": round(float(1 - y_te.mean()), 4)}
    OUT.write_text(json.dumps(out, indent=2))

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    rows = [v["rows"] for v in curve.values()]
    ax[0].plot(rows, [v["train_auc"] for v in curve.values()], "o-", color="#000000", label="Training AUC")
    ax[0].plot(rows, [v["validation_auc"] for v in curve.values()], "o-", color="#C9A800", label="Validation AUC")
    ax[0].set_xlabel("Training rows")
    ax[0].set_ylabel("ROC-AUC")
    ax[0].set_title("A. Learning curve (champion pipeline)")
    ax[0].grid(alpha=0.3)
    ax[0].legend()
    ts = [float(t) for t in scan]
    ax[1].plot(ts, [v["accuracy"] for v in scan.values()], "o-", color="#000000", label="Model accuracy")
    ax[1].axhline(out["majority_class_accuracy_test"], ls="--", color="grey", label="Majority-class accuracy")
    ax[1].axvline(bundle["threshold"], ls=":", color="#C9A800", label="20% call-budget threshold")
    ax[1].set_xlabel("Probability threshold")
    ax[1].set_ylabel("Test accuracy")
    ax[1].set_title("B. Accuracy depends on the cut-off")
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "learning_curve_threshold.png", dpi=200, bbox_inches="tight")
    print(json.dumps({k: v for k, v in out.items() if k not in ("learning_curve", "threshold_scan_test")}, indent=2))
    return out


if __name__ == "__main__":
    main()
