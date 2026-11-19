"""One-off conversion of the two E55 pickle caches the pipeline reads into plain JSON under data/e55/.

  experiments/E55_cpu_checks/data/e55e_perquery_pad.pkl  ["dl"]  -> data/e55/perquery_dl.json
      87 calibration configurations: model, cfg, and per bed (J, B) the per-query nDCG@10 deltas [[set, qid, d10], ...]
      in E55's order (read by pipeline/cells.py for the 24 Qwen3-Embedding cells whose scores came from vectors)
  experiments/E55_cpu_checks/data/c55_cells_pad.pkl      [1]     -> data/e55/transfer_dl.json
      the DL entries of E55's transfer cell list: set, model, cfg, prob, base/arm score locations per bed
      (read by pipeline/check.py to recompute the overlaps of the unseen configurations)

Floats are written with Python's repr (round-trip exact), so the pipeline's outputs do not change. Needs the per-query
archive extracted under --root (the pickles are in it) and numpy (the pickles hold numpy scalars).

usage: uv run --with numpy python tools/e55_cache_to_json.py --root DIR
"""
import argparse
import json
import pickle
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def num(x):
    return float(x) if x is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--out", default=str(REPO / "data/e55"))
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    with open(root / "experiments/E55_cpu_checks/data/e55e_perquery_pad.pkl", "rb") as f:
        d = pickle.load(f)
    rows = [dict(model=c["model"], cfg=c["cfg"],
                 rows={bed: [[k[0], k[1], num(v)] for k, v in r] for bed, r in c["rows"].items()}) for c in d["dl"]]
    (out / "perquery_dl.json").write_text(json.dumps(dict(
        source="experiments/E55_cpu_checks/data/e55e_perquery_pad.pkl ['dl'] (E55 ana55e_recal_pad.py)",
        fields="per bed: [set, qid, delta nDCG@10 of the configuration vs the model's 16-bit arm]",
        cells=rows)) + "\n", encoding="utf-8")

    with open(root / "experiments/E55_cpu_checks/data/c55_cells_pad.pkl", "rb") as f:
        t = pickle.load(f)[1]

    def loc(x):
        """score location as stored (tuples -> lists, paths -> str); kind 'j' = per-set JSON score directories"""
        if isinstance(x, (tuple, list)):
            return [loc(v) for v in x]
        if isinstance(x, dict):
            return {k: loc(v) for k, v in x.items()}
        return x if x is None or isinstance(x, (bool, int, float, str)) else str(x)
    cells = [dict(set=c["tset"], model=c["model"], cfg=c["cfg"], prob=bool(c["prob"]), base=loc(c["base"]),
                  arm=loc(c["arm"])) for c in t if c["dom"] == "dl"]
    (out / "transfer_dl.json").write_text(json.dumps(dict(
        source="experiments/E55_cpu_checks/data/c55_cells_pad.pkl [1], entries with dom == 'dl' (E55 ana55c_pad.py)",
        fields="base/arm: [kind, ...] as E55 stored them; kind 'j' = ['j', {bed: score directory of per-set JSON files}]",
        cells=cells), indent=0) + "\n", encoding="utf-8")
    print(f"{len(rows)} per-query cells, {len(cells)} transfer cells -> {out}")


if __name__ == "__main__":
    main()
