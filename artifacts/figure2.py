"""Figure 2 of the short paper: the label-free check -> paper_short/figures/f_check.{pdf,png}.

Top-10 overlap of each quantized configuration with its own 16-bit run (87 calibration and 133 unseen configurations on
the DL19-23 lists), marked by the equivalence verdict on deep judgments, with the threshold fitted on the calibration
set. Reads results/check.json (pipeline/check.py).

usage: uv run --with numpy --with matplotlib==3.11.2 python artifacts/figure2.py [--check ...] [--out paper_short/figures]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from stats import auc  # noqa: E402

SAFE, UNSAFE = "#1B7837", "#B2182B"


def summary(rows, th):
    """Share right, number of safe calls and of wrong safe calls at threshold th."""
    called = [y for x, y in rows if x >= th]
    right = sum((x >= th) == y for x, y in rows) / len(rows)
    return right, len(called), sum(not y for y in called)


def figure(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False, "axes.linewidth": 0.5,
                         "pdf.fonttype": 42, "xtick.major.size": 2, "xtick.major.width": 0.5, "legend.frameon": False})
    th = d["threshold"]
    train = [(c["ov10"], c["safe"]) for c in d["calibration"]]
    unseen = [(c["ov10"], c["safe"]) for c in d["unseen"]]
    fig, ax = plt.subplots(figsize=(3.33, 1.05))
    rng = np.random.default_rng(55)   # vertical jitter
    groups = [(1, train, f"calibration\n({len(train)} configs)"), (0, unseen, f"unseen\n({len(unseen)} configs)")]
    for y0, rows, _ in groups:
        for x, safe in rows:
            ax.plot(max(x, 0.6), y0 + rng.uniform(-0.25, 0.25), "o", ms=2.6, mew=0.6, zorder=3,
                    color=SAFE if safe else UNSAFE, mfc=SAFE if safe else "none", alpha=0.85)
        right, called, wrong = summary(rows, th)
        a = auc([x for x, _ in rows], [y for _, y in rows])
        lab = (f"AUC {a:.2f}; threshold fitted here" if rows is train
               else f"AUC {a:.2f}; {100 * right:.0f}% right; {wrong}/{called} safe calls wrong")
        ax.text(0.603, y0 + 0.36, lab, fontsize=5.8, color="#444444", va="bottom")
    ax.axvline(th, color="#333333", lw=0.7, ls="--", zorder=2)
    ax.text(th + 0.004, 1.62, "call safe →", fontsize=6, color="#333333", va="top")
    ax.set_yticks([g[0] for g in groups], [g[2] for g in groups])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.45, 1.7)
    ax.set_xlim(0.6, 1.005)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0], ["≤0.6", "0.7", "0.8", "0.9", "1.0"])
    ax.set_xlabel("top-10 overlap with the model's own 16-bit run (no relevance judgments)", fontsize=6.3)
    hs = [Line2D([], [], marker="o", lw=0, ms=3, color=SAFE, label="safe: equivalent on both DL lists"),
          Line2D([], [], marker="o", lw=0, ms=3, color=UNSAFE, mfc="none", label="not safe")]
    ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=5.8, handletextpad=0.2,
              columnspacing=1.0, borderaxespad=0.1)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default=str(REPO / "results/check.json"))
    ap.add_argument("--out", default=str(REPO / "paper_short/figures"))
    a = ap.parse_args()
    fig = figure(json.loads(Path(a.check).read_text(encoding="utf-8")))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"f_check.{ext}", bbox_inches="tight", dpi=220, facecolor="white")
    print("figure f_check ->", out)


if __name__ == "__main__":
    main()
