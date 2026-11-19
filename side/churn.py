"""Side check: top-10 churn of quantizing a validated model vs switching to another model (stored scores, CPU).

On both DL19-23 candidate lists (BM25 top-100 "B" and judged pools "J"), where every model ranks the same candidates:
  within  each plain level vs the model's own F16 arm (the `pair` cells of pipeline/sources.py)
  across  the F16 arms of two different models, all pairs
Per query (human queries with a relevant candidate): top-10 overlap and whether the top-10 sets are identical
(src/stats.per_query `ov10`), nDCG@10 of both sides. Summaries per level, at each model's own safe level (Table 1's
underlined level, from results/cells.json via src/rules) and for model pairs whose mean nDCG@10 differs by <= 0.01.
Models whose scores come from embedding vectors (Qwen3-Embedding) are not covered: the vectors are not distributed.

usage: uv run --no-project --with numpy --with pyyaml python side/churn.py [--root <extracted archive>] [--out results/churn.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO / "pipeline")]
import data as D  # noqa: E402
import sources  # noqa: E402
from rules import Cells, headline  # noqa: E402

LEVELS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")


def summ(rows):
    return dict(n=len(rows), ov10=st.mean(r["ov10"] for r in rows), identical=st.mean(r["ov10"] >= 0.999 for r in rows),
                ndcg_a=st.mean(r["b10"] for r in rows), ndcg_b=st.mean(r["a10"] for r in rows),
                d_ndcg=st.mean(r["d10"] for r in rows))


def spread(v, key):
    return dict(median=st.median(x[key] for x in v), min=min(x[key] for x in v), max=max(x[key] for x in v), n=len(v)) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO))
    ap.add_argument("--out", default=str(REPO / "results/churn.json"))
    a = ap.parse_args()
    S = D.Store(a.root)
    C = Cells(json.loads((REPO / "results/cells.json").read_text()))
    safe = {r["model"]: r["plain"]["config"] for r in headline(C)["models"]}
    out = {}
    for bed in ("B", "J"):
        f16, within = {}, {}
        for e in sources.registry():
            if e["kind"] != "pair" or e["bed"] != bed or e["config"] not in LEVELS:
                continue
            f16.setdefault(e["model"], (e["base"], e["fb"]))
            r = S.pair_rows(e["base"], e["arm"], bed, e["fb"], e["fa"])
            if r:
                within[f"{e['model']}|{e['config']}"] = summ(r)
        across = {}
        for m1, m2 in itertools.combinations(sorted(f16), 2):
            r = S.pair_rows(f16[m1][0], f16[m2][0], bed, f16[m1][1], f16[m2][1])
            if r:
                across[f"{m1}|{m2}"] = summ(r)
        at_safe = [within[f"{m}|{lv}"] for m, lv in safe.items() if f"{m}|{lv}" in within]
        same_q = {k: v for k, v in across.items() if abs(v["d_ndcg"]) <= 0.01}
        out[bed] = dict(
            by_level={lv: {k: spread([v for kk, v in within.items() if kk.endswith("|" + lv)], k) for k in ("ov10", "identical")}
                      for lv in LEVELS},
            at_safe_level={k: spread(at_safe, k) for k in ("ov10", "identical")},
            same_quality_other_model={k: spread(list(same_q.values()), k) for k in ("ov10", "identical")},
            any_other_model_best=max(v["ov10"] for v in across.values()),
            within=within, across=across, not_covered=sorted(set(safe) - set(f16)))
    Path(a.out).write_text(json.dumps(out, indent=1))
    for bed in ("B", "J"):
        o = out[bed]
        print(f"{bed}: safe level {o['at_safe_level']['ov10']}; same-quality other model {o['same_quality_other_model']['ov10']}")


if __name__ == "__main__":
    main()
