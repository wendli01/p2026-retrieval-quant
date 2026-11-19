"""Inputs of Figure 2 (the label-free check) -> results/check.json.

Per configuration: the top-10 overlap with the model's own 16-bit run (mean over queries, averaged over the DL judged
pools and BM25 lists) and whether it is safe (TOST-equivalent on both DL lists); 87 calibration configurations (plain
and imatrix levels, Table 1 models except RankZephyr) and 133 unseen ones on the same lists (E55 ana55c_pad.py), plus
the threshold fitted on the calibration set (maximum accuracy, ties toward fewer false-safe calls, then the stricter
threshold, placed midway to the next lower value; E55 ana55b2.py fit_acc).

Overlap definition (E55 ana55c_pad.py qf): per query, the candidates scored by both arms, ordered by the 16-bit score
(stable), against the arm's order (stable argsort; llama.cpp P(yes) scores of the Qwen3 rerankers on the logit scale,
clipped at 1e-9); |top-10 of both| / 10 for lists longer than 10; every query of every set (no relevance filter);
mean per bed, then the mean of the beds.

The overlap is recomputed from per-candidate scores wherever they are distributed (calibration cells: the score pairs
of pipeline/sources.py; unseen cells: the score directories E55 recorded); where the scores came from embedding vectors
that are not distributed, the value stored in E55's results (results/b55c_pad.json) is used. Labels (safe) are E55's:
Table 1's verdicts for Table 1 cells, E55's own TOST verdict (same statistics) for the others.

usage: uv run --with numpy --with pyyaml python pipeline/check.py [--root DIR] [--out results/check.json]
"""
import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import data as D  # noqa: E402
from sources import registry  # noqa: E402

E55RES = "experiments/E55_cpu_checks/results/b55c_pad.json"
E55CACHE = REPO / "data/e55/transfer_dl.json"   # E55 c55_cells_pad.pkl [1], DL entries (tools/e55_cache_to_json.py)
# Section 6 numbers that come from E55's further analyses (resampling over models, McNemar, score-gap features,
# other collections, list depth); copied with their source so artifacts/paper_numbers.py can print and check them
E55 = "experiments/E55_cpu_checks/results/"
STORED = {
    "auc_ci_models": ("b55b2_pad.json", ["scopes", "JB", "auc", "ov10", "auc_ci_model"]),
    "auc_level_order": ("b55b2_pad.json", ["scopes", "JB", "auc", "level_order", "auc"]),
    "mcnemar_p_vs_q4_and_up": ("b55b2_pad.json", ["scopes", "JB", "rule_vs_baseline", "ov10_acc vs Q4_K_M_and_up", "p"]),
    "auc_score_gap_calibration": ("b55d_gap_pad.json", ["calibration", "auc", "zh_sep", "auc"]),
    "auc_score_gap_unseen": ("b55d_gap_pad.json", ["transfer", "unseen DL cells", "auc", "zh_sep", "auc"]),
    "dauc_score_gap_minus_overlap_unseen_ci": ("b55d_gap_pad.json", ["transfer", "unseen DL cells", "auc", "zh_sep", "dauc_ci"]),
    "trec_covid_acc": ("b55c_pad.json", ["transfer", "cov|TREC-COVID", "ov10", "acc_lomo", "acc"]),
    "beir_top30_safe_calls": ("b55d_gap_pad.json", ["transfer", "BEIR top-30 (DL verdict)", "rule", "ov10", "acc_lomo", "pred_safe"]),
    "beir_top30_false_safe": ("b55d_gap_pad.json", ["transfer", "BEIR top-30 (DL verdict)", "rule", "ov10", "acc_lomo", "false_safe"]),
    "dl_b30_false_safe": ("b55c_pad.json", ["transfer", "dl|DL BM25 top-30 (training cells, in-sample labels)", "ov10", "acc_lomo", "false_safe"]),
    "dl_b100_false_safe": ("b55c_pad.json", ["transfer", "dl|DL BM25 top-100 (training cells, reference)", "ov10", "acc_lomo", "false_safe"]),
}
PROB = {"Qwen3-Reranker-0.6B (llama.cpp)", "Qwen3-Reranker-4B"}   # llama.cpp P(yes) scores (E54 registry prob=True)


def _logit(v):
    v = np.clip(v, 1e-9, 1 - 1e-9)
    return np.log(v) - np.log1p(-v)


def ov10_query(bs, qs, prob):
    docs = [d for d in bs if d in qs]
    n = len(docs)
    if n < 3:
        return None
    docs.sort(key=lambda d: -bs[d])
    y = np.array([qs[d] for d in docs], dtype=np.float64)
    if prob:
        y = _logit(y)
    if n <= 10:
        return np.nan
    ty = np.argsort(-y, kind="stable")[:10]
    return len(set(range(10)) & set(ty.tolist())) / 10


def ov10_bed(B, Q, prob):
    """B, Q: {set: {q: {d: s}}} -> mean top-10 overlap over every query (nanmean, as E55)."""
    v = []
    for sn in B:
        if sn not in Q:
            continue
        for q, bs in B[sn].items():
            qs = Q[sn].get(q)
            if not qs:
                continue
            r = ov10_query(bs, qs, prob)
            if r is not None:
                v.append(r)
    return float(np.nanmean(v))


def load_bed(S, spec, bed):
    """spec: (dir, fmt) -> {set: scores} over the bed's DL sets, or None."""
    d, fmt = spec
    out = {}
    for sn in D.SETS[bed]:
        s = S.scores(d, sn, fmt)
        if s is None:
            return None
        out[sn] = s
    return out


def fit_acc(v, y):
    best = None
    for t in np.concatenate([np.unique(v), [np.inf]]):
        p = v >= t
        key = (float((p == y).mean()), -int((p & ~y).sum()), -t)
        if best is None or key > best[0]:
            best = (key, t)
    t = best[1]
    lower = v[v < t]
    return float((t + lower.max()) / 2) if len(lower) and np.isfinite(t) else float(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--out", default=str(REPO / "results/check.json"))
    a = ap.parse_args()
    S = D.Store(a.root)
    res = S.json(E55RES)
    pairs = {(e["model"], e["config"], e["bed"]): e for e in registry() if e["kind"] == "pair"}

    calib = []
    for c in res["cells"]["train"]:
        m, cfg = c["model"], c["cfg"]
        stored = c["JB"]["ov10"]
        ej, eb = pairs.get((m, cfg, "J")), pairs.get((m, cfg, "B"))
        rec = dict(model=m, config=cfg, group=c["group"], safe=bool(c["y"]), ov10_stored=stored)
        if ej and eb:
            ov = {}
            for bed, e in (("J", ej), ("B", eb)):
                B = load_bed(S, (e["base"], e["fb"]), bed)
                Q = load_bed(S, (e["arm"], e["fa"]), bed)
                ov[bed] = ov10_bed(B, Q, m in PROB)
            rec.update(ov10=(ov["J"] + ov["B"]) / 2, ov10_J=ov["J"], ov10_B=ov["B"], source="scores",
                       inputs=[ej["base"], ej["arm"], eb["base"], eb["arm"]])
        else:
            rec.update(ov10=stored, source="stored (scores from embedding vectors, not distributed)")
        calib.append(rec)

    tcache = json.loads(E55CACHE.read_text(encoding="utf-8"))["cells"]
    spec = {(t["set"], t["model"], t["cfg"]): t for t in tcache}
    unseen = []
    for c in res["cells"]["transfer"]:
        if c["dom"] != "dl" or c["y"] is None:
            continue
        stored = c["X"]["ov10"]
        rec = dict(model=c["model"], config=c["cfg"], set=c["tset"], group=c["group"], safe=bool(c["y"]),
                   label_source=c.get("y_src"), ov10_stored=stored)
        t = spec.get((c["tset"], c["model"], c["cfg"]))
        ok = t is not None and t["base"][0] == "j" and t["arm"][0] == "j"
        if ok:
            beds = [b for b in ("J", "B") if t["arm"][1].get(b)]
            ok = beds and all(t["base"][1].get(b) for b in beds)
        if ok:
            ov = {}
            for b in beds:
                B = load_bed(S, (str(t["base"][1][b]), "dir"), b)
                Q = load_bed(S, (str(t["arm"][1][b]), "dir"), b)
                ov[b] = None if (B is None or Q is None) else ov10_bed(B, Q, t["prob"])
            ok = all(v is not None for v in ov.values())
        if ok:
            rec.update(ov10=float(np.mean([ov[b] for b in beds])), beds=beds, source="scores",
                       inputs=[str(t["base"][1][b]) for b in beds] + [str(t["arm"][1][b]) for b in beds])
        else:
            rec.update(ov10=stored, source="stored (vector or other non-JSON scores)")
        unseen.append(rec)

    v = np.array([c["ov10"] for c in calib])
    y = np.array([c["safe"] for c in calib])
    th = fit_acc(v, y)
    stored = {}
    for k, (f, path) in STORED.items():
        x = S.json(E55 + f)
        for p in path:
            x = x[p]
        stored[k] = dict(value=x, source=E55 + f + " " + "/".join(path))
    out = dict(meta=dict(description=__doc__.split("\n\n")[0], generator="pipeline/check.py",
                         threshold_rule="max accuracy on the calibration set (E55 ana55b2.py fit_acc)",
                         threshold_stored=res["thresholds"]["ov10"]["acc"]),
               threshold=th, calibration=calib, unseen=unseen, e55_stored=stored)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for name, rows in (("calibration", calib), ("unseen", unseen)):
        rc = [r for r in rows if r["source"] == "scores"]
        mx = max((abs(r["ov10"] - r["ov10_stored"]) for r in rc), default=0.0)
        print(f"{name}: {len(rows)} configs, {len(rc)} recomputed from scores (max |diff| vs E55 {mx:.2e}), "
              f"{len(rows) - len(rc)} stored")
    print(f"threshold {th!r} (E55 stored {res['thresholds']['ov10']['acc']!r})")


if __name__ == "__main__":
    main()
