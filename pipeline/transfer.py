"""Table 2 of the short paper: the label-free check outside its calibration set -> results/transfer.json.

For the top-10 overlap and the score error, a threshold is fitted on the 87 DL calibration configurations (maximum accuracy,
pipeline/check.py fit_acc) and applied to every other set; a model's own calibration configurations are left out when its
threshold is fitted. Per set: configurations, right calls, safe calls and how many of those are wrong, against the set's own
equivalence verdicts (BEIR top-30: the DL verdict of the same configuration).

Inputs: the features and verdicts E55 stored per configuration (data/stored/.../b55c_pad.json; the overlaps of the DL sets are
recomputed from scores in pipeline/check.py) and results/neuclir.json. The 50-query row (thresholds fitted to DL verdicts on
50 random queries, mean of 200 draws) is copied from E55's resampling (b55e_recal_pad.json).

usage: uv run --no-project --with numpy --with pyyaml python pipeline/transfer.py [--out results/transfer.json]
"""
import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import numpy as np  # noqa: E402

from check import fit_acc  # noqa: E402

E55 = "experiments/E55_cpu_checks/results/"
FEATS = {"ov10": 1, "err": -1}   # sign: safe if sign * value >= threshold
SETS = (("DL unseen", "dl"), ("TREC-COVID", "cov"), ("BEIR top-30", "beir"), ("NeuCLIR", "neuclir"), ("MIRACL-de", "mir"))
P50 = ["power_matched", "res", "ov10 (J+B mean)", "subsample_tost"]


def model_of(name):
    """The underlying model, whatever the engine: 'Qwen3-Reranker-4B (vLLM)' -> 'Qwen3-Reranker-4B'."""
    return re.sub(r" \(.*\)$", "", name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "results/transfer.json")
    a = ap.parse_args()
    stored = REPO / "data/stored" / E55
    b55 = json.loads((stored / "b55c_pad.json").read_text())["cells"]
    train = [dict(model=c["model"], y=c["y"], **{f: c["JB"][f] for f in FEATS}) for c in b55["train"]]
    cells = {d: [dict(model=c["model"], y=c["y"], **{f: c["X"][f] for f in FEATS}) for c in b55["transfer"] if c["dom"] == d]
             for _, d in SETS if d != "neuclir"}
    nf = json.loads((REPO / "results/neuclir.json").read_text())["configurations"]
    cells["neuclir"] = [dict(model=c["model"], y=c["safe"], **{f: c[f] for f in FEATS}) for c in nf]

    y, g = np.array([bool(c["y"]) for c in train]), np.array([model_of(c["model"]) for c in train])
    v = {f: s * np.array([c[f] for c in train]) for f, s in FEATS.items()}

    def rule(cs):
        r = {}
        for f, s in FEATS.items():
            pred = np.array([s * c[f] >= fit_acc(v[f][g != model_of(c["model"])], y[g != model_of(c["model"])]) for c in cs])
            lab = np.array([bool(c["y"]) for c in cs])
            r[f] = dict(right=float((pred == lab).mean()), safe_calls=int(pred.sum()), wrong_safe_calls=int((pred & ~lab).sum()))
        return dict(configurations=len(cs), safe=int(sum(bool(c["y"]) for c in cs)), **r)

    rows = {"DL calibration": rule(train), **{name: rule(cells[d]) for name, d in SETS}}
    x = json.loads((stored / "b55e_recal_pad.json").read_text())
    for k in P50:
        x = x[k]
    rows["50-query"] = dict(configurations=len(cells["cov"]), ov10=dict(
        right=x["acc"]["mean"], safe_calls=x["pred_safe"]["mean"], wrong_safe_calls=x["false_safe"]["mean"]),
        source=E55 + "b55e_recal_pad.json " + "/".join(P50))
    th = {f: s * fit_acc(v[f], y) for f, s in FEATS.items()}
    a.out.write_text(json.dumps(dict(meta=dict(generator="pipeline/transfer.py"), thresholds=th, rows=rows), indent=1) + "\n")
    for k, r in rows.items():
        print(f"{k:16s}{r['configurations']:4d}  " + "  ".join(
            f"{f} {100 * r[f]['right']:.0f}% ({r[f]['wrong_safe_calls']:.3g}/{r[f]['safe_calls']:.3g})" for f in FEATS if f in r))


if __name__ == "__main__":
    main()
