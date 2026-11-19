"""Figure 1 of the short paper: repairs against memory -> paper_short/figures/f_fixes.{pdf,png}.

2 rows (embedders, rerankers) x 3 beds (DL judged pools, DL BM25 lists, BEIR mean of three); x = GGUF file + adapter in
MB (log), y = delta nDCG@10 vs the model's own 16-bit weights. Faint lines: plain levels Q3_K_M .. Q8_0; markers: the
repairs (imatrix, cov adapter, both) linked to their plain level; losses below -0.034 drawn on the floor with their
value. Every point that is not TOST-equivalent to 16 bits (+-0.01) on its panel's benchmark is drawn open and faded (as in
Figure 2: filled = equivalent); the grey band marks the ±0.01 margin;
BEIR verdicts as pipeline/cells.py `ci_from` gives them. Reads results/cells.json only.

x positions: plain levels are drawn at their measured file size (configs/models.yaml `bytes`, copied into cells.json
`models`), repairs at the bytes of their cell (GGUF file + adapter). --stored-sizes draws every point at its cell's
`bytes` instead, as the first submitted figure did: there the Q8_0/Q6_K points of eight models on the judged pools (and
the BEIR copies) sat at a size-ratio estimate (lb-reranker, mxbai-base and KaLM-mini Q6_K 19% too far left, left of
their Q5_K_M), and Qwen3-Embedding-8B Q5_K_M was missing from the BEIR panel (no size when the cell was filled).

usage: uv run --with numpy --with matplotlib==3.11.2 python artifacts/figure1.py [--cells ...] [--out paper_short/figures]
       [--stored-sizes]
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rules import Cells  # noqa: E402

LEVELS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")
MARK = {"imatrix": ("s", "+ imatrix"), "cov": ("^", "+ cov adapter"), "imatrix+cov": ("D", "+ imatrix + cov")}
LOW = -0.034   # y-axis floor; points below are drawn at the floor with their value
BEDS = [("J", "DL19–23 judged pools"), ("B", "DL19–23 BM25 top-100"), ("BEIR", "BEIR, mean of SciFact, NFCorpus, ArguAna")]


def method(cfg):
    fx = cfg.partition("+")[2]
    if not fx:
        return "plain"
    if fx == "distill":
        return "distill"
    return "imatrix+cov" if fx.startswith("imatrix+cov") else ("cov" if fx.startswith("cov") else "imatrix")


MEASURED = True    # False with --stored-sizes


def panel_data(C, m, bed):
    """Points of one model in one panel: plain ladder (by bytes) and repairs with the plain point they link to."""
    if C.listwise(m) and bed == "J":
        return None
    bed_eff = "B" if (C.listwise(m) and bed == "J") else bed
    ps = [(c["config"], c) for c in C.cells.values() if c["model"] == m and c["bed"] == bed_eff]
    if MEASURED:
        ps = [(cfg, dict(c, bytes=C.models[m]["bytes"].get(cfg) if "+" not in cfg else c["bytes"])) for cfg, c in ps]
    ps = [(cfg, c) for cfg, c in ps if c.get("bytes")]
    if not ps:
        return None
    plain = sorted([(cfg, c) for cfg, c in ps if "+" not in cfg and cfg in LEVELS], key=lambda t: t[1]["bytes"])
    reps = []
    for cfg, c in ps:
        mt = method(cfg)
        if mt in ("plain", "distill") or cfg.split("+")[0] not in LEVELS:
            continue   # distillation is a PyTorch-path result; repairs of Q2_K are not drawn
        a = next((cc for cf, cc in plain if cf == c["level"]), None)
        reps.append((cfg, c, a, mt))
    return plain, reps


FADE = 0.6   # opacity of the (open) markers of points that are not equivalent to 16 bits


def sty(c, col, ms, repair):
    """Marker style: filled if equivalent to 16 bits on the panel's benchmark, else open (white face, slightly larger
    so the ring stays visible) and faded."""
    if c.get("tost"):
        return dict(ms=ms, color=col, mew=0.3 if repair else 0, mec="white" if repair else col)
    return dict(ms=ms * (1.15 if repair else 1.25), color=col, mfc="white", mec=col, mew=0.6, alpha=FADE)


def draw_panel(ax, C, fam, m, bed, show_label):
    d = panel_data(C, m, bed)
    if d is None:
        return False
    plain, reps = d
    col = fam[C.models[m]["family"]]["colour"]
    x_of = lambda b: b / 1e6   # noqa: E731  (MB, as in the text)
    xs, ys = [x_of(c["bytes"]) for _, c in plain], [max(c["delta"], LOW) for _, c in plain]
    ax.plot(xs, ys, color=col, lw=0.7, alpha=0.45, zorder=2)
    for (_, c), x, y in zip(plain, xs, ys):
        ax.plot(x, y, "o", zorder=3, **sty(c, col, 2.4, False))
    for (_, c), x in zip(plain, xs):
        if c["delta"] < LOW:
            ax.plot(x, LOW, marker="v", zorder=4, **sty(c, col, 3.6, False))
            ax.text(x * 1.12, LOW + 0.0012, f"{c['delta']:+.3f}".replace("-", "−"), fontsize=6.5, color=col,
                    ha="left", va="bottom", zorder=5)
    for cfg, c, a, mt in reps:
        x, y = x_of(c["bytes"]), max(c["delta"], LOW)
        if a:
            ax.annotate("", xy=(x, y), xytext=(x_of(a["bytes"]), max(a["delta"], LOW)),
                        arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.4, shrinkA=1.2, shrinkB=1.2), zorder=2)
        ax.plot(x, y, marker=MARK[mt][0], lw=0, zorder=4, **sty(c, col, 3.4, True))
    M = C.models[m]
    if show_label and "size_label" in M:
        lo = min(plain, key=lambda t: t[1]["delta"])[1]
        right = M.get("label_right", False)
        ax.text(x_of(lo["bytes"]) * (1.12 if right else 0.88), max(lo["delta"], LOW) + M.get("label_dy", 0.0),
                M["size_label"], ha="left" if right else "right", va="center", fontsize=6.5, color=col, zorder=5)
    return True


def yaxis(ax, lo=None):
    import matplotlib.ticker
    ax.axhspan(-0.01, 0.01, color="#EDEDED", lw=0, zorder=0)
    ax.axhline(0, color="#888888", lw=0.5, zorder=1)
    ax.set_ylim((LOW - 0.002) if lo is None else lo, 0.013)
    ax.set_yticks([t for t in (-0.03, -0.02, -0.01, 0, 0.01) if t >= ax.get_ylim()[0]])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.2f}".replace("-", "−") if v else "0"))


def figure(C, fam):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.5, "pdf.fonttype": 42, "xtick.major.size": 2,
                         "ytick.major.size": 2, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False})
    q3 = sorted((c["delta"], m) for m in C.order if (c := C.get(m, "Q3_K_M", "B" if C.listwise(m) else "J")))
    rows = [m for _, m in q3]   # worst Q3_K_M loss first (drawing order)
    groups = [("embedders", [m for m in rows if not C.models[m]["reranker"]]),
              ("rerankers", [m for m in rows if C.models[m]["reranker"]])]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.3), sharex=True, sharey="row", gridspec_kw=dict(wspace=0.05, hspace=0.12))
    for i, (gname, ms) in enumerate(groups):
        for j, (bed, title) in enumerate(BEDS):
            ax = axes[i, j]
            if bed == "BEIR" and gname == "rerankers":   # the empty panel holds the legends
                ax.axis("off")
                fams = list(dict.fromkeys(C.models[m]["family"] for _, g in groups for m in g))
                leg1 = ax.legend(handles=[Line2D([], [], color=fam[f]["colour"], lw=1.4, label=fam[f]["label"]) for f in fams],
                                 loc="upper left", bbox_to_anchor=(0.06, 1.02), ncol=2, fontsize=6, handlelength=1.0,
                                 handletextpad=0.4, labelspacing=0.25, columnspacing=0.7, frameon=False, borderaxespad=0)
                ax.add_artist(leg1)
                hs = [Line2D([], [], color="#555555", marker="o", mew=0, lw=0.7, ms=2.4, label="plain Q3_K_M … Q8_0")]
                hs += [Line2D([], [], color="#555555", marker=mk, lw=0, ms=3.4, label=lab) for mk, lab in MARK.values()]
                hs += [Line2D([], [], color="#555555", marker="v", lw=0, ms=3.6, label="off scale\n(value printed)")]
                hs += [Line2D([], [], lw=0, marker="o", label="not equivalent", **sty({}, "#555555", 3.0, False))]
                ax.legend(handles=hs, loc="lower left", bbox_to_anchor=(0.06, -0.02), ncol=2, fontsize=6, handlelength=1.2,
                          handletextpad=0.4, labelspacing=0.25, columnspacing=0.7, frameon=False, borderaxespad=0)
                continue
            yaxis(ax, lo=-0.025 if gname == "rerankers" else None)
            drawn = [m for m in ms if draw_panel(ax, C, fam, m, bed, show_label=(j == 0))]
            ax.set_xscale("log")
            ax.set_xlim(120, 9000)
            ax.set_xticks([200, 500, 1000, 2000, 5000])
            ax.set_xticklabels(["200", "500", "1k", "2k", "5k"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(title, fontsize=7, pad=3)
            if j == 0:
                ax.set_ylabel(f"{gname}\nΔ nDCG@10 vs own 16-bit", fontsize=6.5)
            if bed == "BEIR":
                miss = [C.models[m]["label"] for m in ms if m not in drawn]
                if miss:
                    ax.text(0.97, 0.20, "not run in llama.cpp:\n" + ", ".join(miss), transform=ax.transAxes, ha="right",
                            va="bottom", fontsize=6, color="#888888", style="italic", linespacing=1.1)
    axes[1, 2].set_xlabel("")
    fig.text(0.40, 0.025, "weights, MB (GGUF file + adapter; log scale);   grey band ±0.01;   open: not equivalent to 16 bits", ha="center", fontsize=6.5)
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(REPO / "results/cells.json"))
    ap.add_argument("--out", default=str(REPO / "paper_short/figures"))
    ap.add_argument("--stored-sizes", action="store_true", help="plain levels at their cell's bytes (first submission)")
    a = ap.parse_args()
    global MEASURED
    MEASURED = not a.stored_sizes
    d = json.loads(Path(a.cells).read_text(encoding="utf-8"))
    fig = figure(Cells(d), d["families"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"f_fixes.{ext}", bbox_inches="tight", dpi=220, facecolor="white")
    print("figure f_fixes ->", out)


if __name__ == "__main__":
    main()
