"""llama.cpp throughput per weight level (E8 tp_llama.py on E5's load generator; Sec. 4).

Paper (Sec. 4): "Weight-only formats leave llama.cpp throughput flat (+-5%), because scoring is a compute-bound prefill:
the saving is memory, not speed." Replaces E8 tp_llama.py (+ E5 tp.py: closed-loop load generator, startup-log
parsing, VRAM polling), bench.sh (llama-bench), analyze_tp.py.

  run     one server config and level (src/llamacpp.Server), workload = SciFact top-30 pools (300 queries, P1 set
          qwen3_scifact30), 13 documents per /v1/rerank request, closed loop with `conc` clients (E5: max(4, 2 * np);
          1 for the latency config), warm-up 20 requests, then N measured pairs (E8: 1,800); records pairs/s, tokens/s,
          p50 / p95 latency, peak VRAM -> results/throughput/runs.jsonl. Configs as E8 (tag <level>__<config>):
            prod_np0_ub1024_c4096   the production argv (-c 4096 -b/-ub 1024, default slots), conc 4
            prod_conc1              same server, one client
            np1_ub640_c768 / np1_ub768_c768 / np2_ub1536_c1536 / np4_ub1024_c3072   -np, -ub, -c as named (conc 4, 8)
  report  relative pairs/s of each level vs F16 in the same config, computed by pipeline/cells.py from E8's stored
          runs (results/side.json `throughput|...`)

usage:
  python side/throughput.py run --gguf models/gguf/Qwen3-Reranker-0.6B-Q4_K_M.gguf --level q4_k_m --config prod_np0_ub1024_c4096 [--execute]
  python side/throughput.py report
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "side"))
from _common import side  # noqa: E402

CONFIGS = {  # tag: (server flags after -m, as recorded in E8 tp_llama/runs.jsonl `args`; client concurrency)
    "prod_np0_ub1024_c4096": ("--reranking --pooling rank -c 4096 -ub 1024 -b 1024 -fa on -ngl 99 --cache-ram 0 -lv 4", 4),
    "prod_conc1": ("--reranking --pooling rank -c 4096 -ub 1024 -b 1024 -fa on -ngl 99 --cache-ram 0 -lv 4", 1),
    "np1_ub640_c768": ("--reranking --pooling rank -c 768 -ub 640 -b 640 -fa on -ngl 99 --cache-ram 0 -lv 4 -np 1", 4),
    "np1_ub768_c768": ("--reranking --pooling rank -c 768 -ub 768 -b 768 -fa on -ngl 99 --cache-ram 0 -lv 4 -np 1", 4),
    "np2_ub1536_c1536": ("--reranking --pooling rank -c 1536 -ub 1536 -b 1536 -fa on -ngl 99 --cache-ram 0 -lv 4 -np 2", 4),
    "np4_ub1024_c3072": ("--reranking --pooling rank -c 3072 -ub 1024 -b 1024 -fa on -ngl 99 --cache-ram 0 -lv 4 -np 4", 8),
}


def run(a):
    from llamacpp import Server
    flags, conc = CONFIGS[a.config]
    s = json.loads((Path(a.sets_dir) / "qwen3_scifact30.json").read_text())
    reqs = [(s["queries"][q], [s["docs"][d] for d in s["cands"][q][i:i + 13]])
            for q in s["qids"] for i in range(0, len(s["cands"][q]), 13)]
    print(f"{a.level} {a.config}: {flags} conc {conc}, {len(reqs)} requests in the pool")
    if not a.execute:
        return
    with Server(f"tp-{a.level}-{a.config}", a.gguf, flags, need_mib=a.need_mib, cap_mib=a.need_mib + 2000) as srv:
        def one(r):
            t0 = time.time()
            srv.post("/v1/rerank", {"query": r[0], "documents": r[1], "top_n": len(r[1])})
            return time.time() - t0, len(r[1])
        for r in reqs[:20]:
            one(r)
        todo, n, i = [], 0, 20
        while n < a.pairs:
            r = reqs[i % len(reqs)]
            todo.append(r)
            n += len(r[1])
            i += 1
        t0 = time.time()
        with ThreadPoolExecutor(conc) as ex:
            res = list(ex.map(one, todo))
        wall = time.time() - t0
    lat = np.array([x[0] for x in res]) * 1000
    rec = dict(tag=f"{a.level}__{a.config}", pairs=n, wall_s=wall, pairs_per_s=n / wall, lat_p50_ms=float(np.median(lat)),
               lat_p95_ms=float(np.percentile(lat, 95)), **{k: srv.record.get(k) for k in ("vram_peak_mib", "weights_mib")})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(rec)


def report(a):
    r = side("throughput")["throughput|llama.cpp rerankers"]
    for k, v in sorted(r["relative"].items()):
        print(f"{k:45s} {v:+.1%}")
    print("range per model (levels incl. Q2_K / IQ, all configs):", {m: f"{x['min']:+.1%} .. {x['max']:+.1%}"
                                                                    for m, x in r["value"].items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--gguf", required=True)
    r.add_argument("--level", required=True)
    r.add_argument("--config", default="prod_np0_ub1024_c4096", choices=sorted(CONFIGS))
    r.add_argument("--pairs", type=int, default=1800)
    r.add_argument("--need-mib", type=int, default=4000)
    r.add_argument("--sets-dir", default=str(REPO / "data/sets"))
    r.add_argument("--out", default=str(REPO / "results/throughput/runs.jsonl"))
    r.add_argument("--execute", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
