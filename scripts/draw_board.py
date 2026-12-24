"""Draw docs/project_board.png from docs/PROJECT_BOARD.md, so the picture cannot disagree with the text."""
import re
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

matplotlib.use("Agg")
DOCS = Path(__file__).resolve().parents[1] / "docs"
HEADS = {"1": "Sprint 1 (M2): Dec 9", "2": "Sprint 2 (M3): Dec 11", "3": "Sprint 3 (M4): Dec 16-21",
         "4": "Sprint 4 (M5-Final): Dec 21-24"}


def main():
    rows = re.findall(r"^\| (RR-\d+) \| (.+?) \| (\d) \| (.+?) \|$", (DOCS / "PROJECT_BOARD.md").read_text(), re.M)
    done = sum(r[3].startswith("Done") for r in rows)
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=200)
    ax.set(xlim=(0, 12), ylim=(0, 6.2))
    ax.axis("off")
    ax.add_patch(Rectangle((0, 5.6), 12, 0.6, color="#111111"))
    ax.text(0.2, 5.9, "RetainRight project board at final release", color="#FEF323", fontsize=13, weight="bold",
            va="center")
    ax.text(11.8, 5.9, f"{done} of {len(rows)} tickets done", color="white", fontsize=11, ha="right", va="center")
    for i, sprint in enumerate("1234"):
        x = 0.12 + i * 2.97
        ax.add_patch(Rectangle((x, 0.1), 2.85, 5.35, facecolor="#F4F4F2", edgecolor="#BBBBBB"))
        ax.add_patch(Rectangle((x, 5.02), 2.85, 0.43, color="#FEF323"))
        ax.text(x + 0.1, 5.23, HEADS[sprint], fontsize=8.8, weight="bold", va="center")
        for j, (tid, title, _, status) in enumerate(r for r in rows if r[2] == sprint):
            y = 3.84 - j * 1.22
            ok = status.startswith("Done")
            ax.add_patch(FancyBboxPatch((x + 0.12, y), 2.6, 1.02, boxstyle="round,pad=0.02", facecolor="white",
                                        edgecolor="#2E7D32" if ok else "#C62828", lw=1.4))
            ax.text(x + 0.2, y + 0.85, tid, fontsize=8, color="#555555", va="center")
            ax.text(x + 0.2, y + 0.6, title, fontsize=7.9, weight="bold", va="center")
            ax.text(x + 0.2, y + 0.24, textwrap.fill(status, 36), fontsize=8.2, va="center",
                    color="#2E7D32" if ok else "#C62828")
    fig.savefig(DOCS / "project_board.png", bbox_inches="tight", pad_inches=0.05)


if __name__ == "__main__":
    main()
