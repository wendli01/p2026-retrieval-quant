"""Run-to-run noise of an arm: rerun a configuration (the F16 reference, as every experiment did with its `f16_b` arm)
and compare two stored runs score by score and by per-query nDCG@10.

  rerun    pipeline/run.py with --config <config>_b (same GGUF, argv, sets, order); this script calls it
  compare  identical scores / max |diff| per set, and the paired delta of nDCG@10 (src/stats.py: bootstrap 10k, seed 0,
           TOST +-0.01) over the bed's sets, human queries (DL23 synthetic dropped), on the shipped pools
           (experiments/E9_dl21_23_dense/data/pools.json of the per-query archive)

The experiments' noise arms: Qwen3-Reranker E18 raw/{l06,l4b}/f16_b, logit rerankers and token-id embedders E21/E30
raw/<k>_ll/f16_b, Qwen3-Embedding E16 ll_f16_b, EmbeddingGemma E42 eg1_f16_b, RankZephyr E70 (F16 rerun at -np 4:
identical on 35 of 43 DL19 queries; -np 1 runs are bit-identical). llama.cpp at -np 1 and sequential requests gave
bit-identical reruns for every pointwise model checked (E18 l06 f16 vs f16_b: 9,260 / 9,260 DL19 scores).

usage:
  tools/with_gpu.sh python pipeline/noise.py rerun --model q06r --config F16 --dataset JB --gguf ...   (passes through to run.py)
  python pipeline/noise.py compare A_DIR B_DIR [--bed J|B] [--root DIR]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

import sets as SETS  # noqa: E402
import stats as ST  # noqa: E402

POOLS = "experiments/E9_dl21_23_dense/data/pools.json"


def compare_sets(a: Path, b: Path, names: list[str]) -> dict:
    out = {}
    for sn in names:
        fa, fb = a / f"{sn}.json", b / f"{sn}.json"
        if not (fa.exists() and fb.exists()):
            continue
        x, y = json.loads(fa.read_text())["scores"], json.loads(fb.read_text())["scores"]
        n = same = 0
        mx = 0.0
        missing = 0
        for q, s in x.items():
            for d, v in s.items():
                w = y.get(q, {}).get(d)
                if w is None:
                    missing += 1
                    continue
                n += 1
                same += v == w
                mx = max(mx, abs(v - w))
        qa = sum(1 for q in x if x[q] == y.get(q))
        out[sn] = dict(scores=n, identical=same, max_abs_diff=mx, missing=missing, queries=len(x), queries_identical=qa)
    return out


def paired(a: Path, b: Path, bed: str, root: Path) -> dict | None:
    pools = json.loads((root / POOLS).read_text())
    rows = []
    for sn in SETS.BEDS[bed]:
        fa, fb = a / f"{sn}.json", b / f"{sn}.json"
        if not (fa.exists() and fb.exists()):
            return None
        rows += ST.per_query(pools, sn, json.loads(fa.read_text())["scores"], json.loads(fb.read_text())["scores"])
    rows = [r for r in rows if r["human"]]
    return ST.boot(np.array([r["d10"] for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rerun")
    r.add_argument("--config", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--sets", default="JB")
    c.add_argument("--bed", default=None)
    c.add_argument("--root", default=str(REPO), help="where the per-query archive (pools.json) is extracted")
    a, rest = ap.parse_known_args()
    if a.cmd == "rerun":
        sys.exit(subprocess.call([sys.executable, str(HERE / "run.py"), "--config", a.config + "_b", *rest]))
    res = dict(sets=compare_sets(Path(a.a), Path(a.b), SETS.expand(a.sets)))
    for bed in ([a.bed] if a.bed else ["J", "B"]):
        p = paired(Path(a.a), Path(a.b), bed, Path(a.root))
        if p is not None:
            res[f"ndcg10_{bed}"] = p
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
