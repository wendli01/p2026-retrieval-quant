"""Probe queries: can a client tell which weight level a hosted ranker serves? (E62; Ethical Considerations)

Paper: "A few probe queries reveal a hosted ranker's level if it returns scores." (no number). Replaces E62 data62.py,
ref62.py, noref62.py, noref62_cal.py, tab62.py (emb62.py for the embedders' vectors).

With a reference (the client knows the 16-bit outputs for its probe queries), per probe query and served list S vs the
reference list R over the same candidates (E62 ref62.py):
  d_ov   1 - |top10(S) & top10(R)| / 10            d_abs  median_c |S_c - R_c| / sd(R)   (P(yes) scores as logits)
  exact  any S_c != R_c
llama.cpp reruns of the 16-bit file are bit-identical for the /v1/rerank and embedding runners (Qwen3 rerankers,
KaLM, GME, e5, harrier: F16 vs F16-rerun identical on all 308 queries), so there the null of `exact` is zero and one
probe query whose scores differ already shows a non-16-bit file. NOT for the logit rerankers lb / mxbai base / large
(ll21b at -np 8 with 8 client threads: the F16 rerun differs on 200-246 of 308 queries), where only the size of the
difference (d_abs, d_ov against the rerun's) separates levels; the level is identified by the nearest centroid of mean log d_abs over the probe queries (half-split cross-validation, E62).
Without a reference (noref62.py): features of the served score list alone (tie share, float16 representability,
mantissa trailing zeros, grid, shape statistics) with leave-one-model-out classifiers; see E62's results.

  report   from the per-candidate score files of the cells pipeline (Table 1 plain-level pairs on the judged pools,
           pipeline/sources.py), per model and level: share of queries whose scores differ from F16 (exact), mean
           d_ov and median d_abs, and the probe count n at which a single-query `exact` test detects the level with
           probability >= 0.95 (1 - (1 - share)^n). Vector-scored embedders (no score files) are skipped.

usage: python side/probes.py report [--root DIR] [--out results/side_probes.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "pipeline"))

LOGIT = {"Qwen3-Reranker-0.6B (llama.cpp)", "Qwen3-Reranker-4B"}
NONDET = {"lb-reranker-0.5B", "mxbai-rerank-base-v2", "mxbai-rerank-large-v2"}   # F16 reruns not bit-identical


def _logit(v):
    v = np.clip(np.asarray(v, float), 1e-9, 1 - 1e-9)
    return np.log(v) - np.log1p(-v)


def report(a):
    import data as D
    from sources import registry
    S = D.Store(a.root)
    out = {}
    for e in registry():
        if e["kind"] != "pair" or e["bed"] != "J" or "+" in e["config"]:
            continue
        ex, dov, dabs = [], [], []
        for sn in D.SETS["J"]:
            B, Q = S.scores(e["base"], sn, e["fb"]), S.scores(e["arm"], sn, e["fa"])
            if B is None or Q is None:
                break
            for q, bs in B.items():
                qs = Q.get(q)
                if not qs:
                    continue
                ds = [d for d in bs if d in qs]
                b, s = np.array([bs[d] for d in ds], float), np.array([qs[d] for d in ds], float)
                ex.append(bool((b != s).any()))
                ob, oa = np.argsort(-b, kind="stable")[:10], np.argsort(-s, kind="stable")[:10]
                dov.append(1 - len(set(ob) & set(oa)) / min(10, len(ds)))
                if e["model"] in LOGIT:
                    b, s = _logit(b), _logit(s)
                sd = b.std()
                dabs.append(float(np.median(np.abs(s - b)) / sd) if sd > 0 else 0.0)
        if not ex:
            continue
        share = float(np.mean(ex))
        n = None if share == 0 else (1 if share == 1 else math.ceil(math.log(0.05) / math.log(1 - share)))
        if e["model"] in NONDET:
            n = None   # the exact test has no zero null here
        out[f"{e['model']}|{e['config']}"] = dict(queries=len(ex), exact_share=share, n_probe_95=n,
                                                  d_ov=float(np.mean(dov)), d_abs_median=float(np.median(dabs)))
        print(f"{e['model'][:30]:30s} {e['config']:8s} differs on {share:6.1%} of {len(ex)} queries, n95={n}, "
              f"d_ov {np.mean(dov):.3f}, d_abs {np.median(dabs):.4f}", flush=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--root", default=str(REPO))
    r.add_argument("--out", default=str(REPO / "results/side_probes.json"))
    a = ap.parse_args()
    report(a)


if __name__ == "__main__":
    main()
