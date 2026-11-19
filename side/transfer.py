"""The label-free check's unseen configurations (Figure 2 right panel, Sec. 6 "Transfer"): what they are and how each
group is reproduced (E36 new llama.cpp models, E57 ONNX int8 and harrier-0.6b IQ2, E60 Fisher imatrix, E27 W4A16,
E14/E21/E26 FP8, E31/E44/E48/E18 other llama.cpp recipes, E49/E51/E45 low-rank repairs, E52/E45/E67 paper cells not in
the calibration set).

Paper (Sec. 6): "the threshold carries over to 133 unseen configurations on the same lists: vLLM models with FP8 or
4-bit (GPTQ, AWQ) weights, other llama.cpp recipes (IQ4_XS, Q4_K_S, Q2_K, other imatrices), five models outside
Table 1, and the low-rank repairs (AUC 0.96, 89% right)". The overlaps and the AUC / accuracy are computed by
pipeline/check.py (results/check.json `unseen`, 117 of 133 recomputed from per-candidate scores); this script lists the
groups and prints the run-side recipe of each (the scores themselves are in the per-query archive).

Groups (check.json `set`) and how to regenerate their scores:
  FP8 W8A8 (vLLM), W4A16 RTN/GPTQ/AWQ (vLLM)    side/vllm_formats.py quantize + run (E14/E21/E26 FP8, E27 W4A16)
  llama.cpp: other recipes                      pipeline/build.py quantize --types IQ4_XS / Q4_K_S / Q2_K [--imatrix ...]
                                                (E18, E31 Q4_K_S and community i1 imatrix, E44/E48 imatrix variants,
                                                E60 Fisher-weighted "ranking" imatrix: E60 rimat60.py writes the imatrix
                                                GGUF from per-row Fisher scores of the reranker head, not vendored) +
                                                pipeline/run.py
  llama.cpp: new models                         E36 (bge-reranker-base/large, granite-97m, jina-v5-text-small: convert +
                                                quantize as in pipeline/build.py with the E36 recipes gguf36*.sh; runners
                                                ll36.py = the logit-reranker client, emb36j.py = jina_text) and E57
                                                (harrier-oss-v1-0.6b incl. IQ2_S / IQ2_M + imatrix, quant57.sh) - these
                                                five models are not in configs/models.yaml
  ONNX Runtime int8 (E57)                       E57 onnx57.py (CPU onnxruntime dynamic int8 of the HF export; not
                                                vendored), eval57.py scoring
  repairs: low-rank adapters                    pipeline/adapter.py + pipeline/run.py --lora (E49, E51, E45 cells
                                                outside Table 1: r8 variants, zero adapters, other bases)
  llama.cpp: paper cells not in training        Table 1 cells that are not plain/imatrix calibration cells (E52, E45, E67)

usage: python side/transfer.py list [--check results/check.json]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def list_(a):
    c = json.loads(Path(a.check).read_text())
    un = c["unseen"]
    th = c["threshold"]
    by = defaultdict(list)
    for x in un:
        by[x["set"]].append(x)
    for s, xs in sorted(by.items(), key=lambda t: -len(t[1])):
        right = sum((x["ov10"] >= th) == x["safe"] for x in xs)
        src = Counter(x["source"].split(" ")[0] for x in xs)
        print(f"{s:42s} {len(xs):3d} configurations, {right} called right, sources {dict(src)}")
        print("    models: " + ", ".join(sorted({x['model'] for x in xs})))
    print(f"total {len(un)}; right {sum((x['ov10'] >= th) == x['safe'] for x in un) / len(un):.0%} at threshold {th:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--check", default=str(REPO / "results/check.json"))
    a = ap.parse_args()
    list_(a)


if __name__ == "__main__":
    main()
