"""Fairness figures for the Module 4 report: group selection rate and recall, and the mitigation comparison table."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

NICE = {"hh_age_band": "Age band", "income_band": "Income band", "CreditRating": "Credit rating",
        "area_type": "Area type"}


def main() -> None:
    r = json.loads(Path("reports/fairness_report.json").read_text())
    groups = r["champion"]["groups"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.2), sharey=True)
    for ax, (attr, g) in zip(axes, groups.items(), strict=True):
        t = pd.DataFrame(g).T
        x = range(len(t))
        ax.bar([i - 0.2 for i in x], t["selection_rate"], 0.4, color="#FEF323", edgecolor="#000", lw=0.5,
               label="Selection rate")
        ax.bar([i + 0.2 for i in x], t["recall"], 0.4, color="#555555", label="Recall")
        ax.set_xticks(list(x))
        ax.set_xticklabels(t.index, rotation=45, ha="right", fontsize=9)
        f = r["champion"]["fairness"][attr]
        ax.set_title(f"{NICE[attr]}\nDP ratio {f['demographic_parity_ratio']:.2f} | "
                     f"recall ratio {f['recall_ratio']:.2f}",
                     fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Rate (test split)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig("reports/figures/fairness_by_group.png", dpi=200)
    rows = []
    for name, v in r.items():
        f = v["fairness"]
        rows.append({"Option": name, "Flag rate": v["performance"].get("flag_rate"),
                     "Recall": v["performance"].get("recall"), "Precision": v["performance"].get("precision"),
                     **{f"{NICE[a]} DP / recall": f"{m['demographic_parity_ratio']:.2f} / {m['recall_ratio']:.2f}"
                        for a, m in f.items()},
                     "Passes gate": v["passes_gate"], "Needs attribute at scoring": v["needs_attribute_at_scoring"]})
    pd.DataFrame(rows).to_csv("reports/fairness_mitigation_comparison.csv", index=False)
    print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
