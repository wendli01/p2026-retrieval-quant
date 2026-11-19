"""Full-corpus search: Qwen3-Embedding-0.6B over all 8,841,823 MS MARCO v1 passages, 97 DL19/20 queries (E17).

Paper (Sec. 4): "searching all 8.8M MS MARCO passages (97 queries), Qwen3-Embedding-0.6B at Q5_K_M, safe on the lists,
loses 0.009, and only Q6_K stays equivalent." Replaces E17 embed_shard.py / embed_shard2.py (llama.cpp shards),
vembed.py (vLLM bf16 / FP8 index), analyze17.py stage_exact + analyze17e.py (exact search, report).

  embed   one index arm = 36 shards of 250,000 passages (passage id = shard * 250,000 + row) + the 97 queries:
          llama.cpp GGUF levels through src/llamacpp.Server (image b9246-pr27715 for the index, as E17 addendum E; the
          query arms ran on the stock b9246 image, E19: identical vectors) with E17's flags
          (--embedding --pooling last -c 8192 -np 4 -b 2048 -ub 2048 -fa on -ngl 99 --cache-ram 0 -ctk f16 -ctv f16,
          16 inputs per request), token path qwen3emb (src/clients/embed.py: ids[:512] + <|endoftext|>, queries with
          the instruction); the bf16 reference index and FP8 index with vLLM (src/vllm.Job, side/vllm_worker.py kind
          emb_corpus, eager off). Vectors float16, unit length: data/emb17/<arm>/d_<shard>.npy, q.npy, q_ids.json
  search  exact inner-product top-1000 of every query arm on every complete index at 100k / 1M / full size (random
          subsets, seed 0, always containing every judged passage): results/cache/exactE_<index>.npz (the layout of
          E17's caches, which are in the per-query archive)
  report  the paired comparisons (nDCG@10 vs bf16 queries on the bf16 index, same size; E9 bootstrap, TOST +-0.01) are
          computed by pipeline/cells.py into results/side.json (`e17|...`, checked bit for bit against E17's
          summary_e.json); this prints them

Needs: the MS MARCO v1 collection (collection.tsv, see configs/datasets.yaml msmarco-full), GPU for `embed`
(~36 lock holds per index arm; E17 took about 25 min per shard and arm), ~17 GB disk per index arm (float16).
usage:
  python side/full_corpus.py embed --arm ll_q5_k_m --gguf models/gguf/Qwen3-Embedding-0.6B-Q5_K_M.gguf --shard 0 [--execute]
  python side/full_corpus.py embed --arm ll_q5_k_m --gguf ... --queries
  python side/full_corpus.py search --index lp_q5_k_m [--emb data/emb17 --cache results/cache]
  python side/full_corpus.py report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "side"))
from _common import fmt, side  # noqa: E402

SIZE, K = 250_000, 1000
SIZES = {"100k": 100_000, "1M": 1_000_000, "full": None}
FLAGS = "--embedding --pooling last -c 8192 -np 4 -b 2048 -ub 2048 -fa on -ngl 99 --cache-ram 0 -ctk f16 -ctv f16"
QARMS = ["v_bf16", "v_bf16_fi", "v_kvfp8", "v_fp8w", "ll_f16", "ll_q8_0", "ll_q6_k", "ll_q4km", "ll_iq4_xs",
         "ll_q3_k_m", "ll_q2_k", "ll_q5_k_m"]   # E17 query arms (+ Q5_K_M of addendum E)


def read_shard(coll: Path, i: int) -> list[str]:
    lo, hi = i * SIZE, (i + 1) * SIZE
    out = []
    with open(coll, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n < lo:
                continue
            if n >= hi:
                break
            pid, text = line.rstrip("\n").split("\t", 1)
            assert int(pid) == n, (pid, n)
            out.append(text)
    return out


def embed(a):
    from transformers import AutoTokenizer
    from clients.embed import builders, embed as emb
    from llamacpp import Server
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    qf, df = builders("qwen3emb", tok)
    out = Path(a.emb) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    if a.queries:
        pools = json.loads((Path(a.root) / "experiments/E9_dl21_23_dense/data/pools.json").read_text())
        sets = {sn: json.loads((Path(a.sets_dir) / f"qwen3_{sn}.json").read_text()) for sn in ("dl19j", "dl20j")}
        qs = {q: s["queries"][q] for s in sets.values() for q in s["qids"]}
        assert set(qs) == {q for sn in ("dl19j", "dl20j") for q in pools[sn]["qids"]}
        qk = sorted(qs)
        ids, name = [qf(qs[q]) for q in qk], "q"
    else:
        qk, name = None, f"d_{a.shard:03d}"
        ids = [df(t) for t in read_shard(Path(a.collection), a.shard)]
    print(f"{a.arm} {name}: {len(ids)} inputs", flush=True)
    if not a.execute:
        print("dry run (add --execute under tools/with_gpu.sh)")
        return
    with Server(f"e17-{a.arm}", a.gguf, FLAGS, image=a.image, need_mib=a.need_mib, cap_mib=8000) as srv:
        v = emb(srv, ids, 16)
    np.save(out / f"{name}.npy", v.astype(np.float16))
    if qk:
        (out / "q_ids.json").write_text(json.dumps(qk))


def topk_merge(best_s, best_i, s, ids):
    k = min(K, s.shape[1])
    part = np.argpartition(-s, k - 1, axis=1)[:, :k]
    cs = np.concatenate([best_s, np.take_along_axis(s, part, 1)], 1)
    ci = np.concatenate([best_i, ids[part]], 1)
    o = np.argsort(-cs, axis=1, kind="stable")[:, :K]
    return np.take_along_axis(cs, o, 1), np.take_along_axis(ci, o, 1)


def search(a):
    """analyze17e.stage_exact: every query arm stacked, every corpus size, one pass over the index shards."""
    emb = Path(a.emb)
    qk, mats, arms = None, [], []
    for arm in QARMS:
        f = emb / arm / "q.npy"
        if not f.exists():
            continue
        ids = json.loads((emb / arm / "q_ids.json").read_text())
        assert qk is None or ids == qk
        qk = ids
        mats.append(np.load(f).astype(np.float32))
        arms.append(arm)
    Q = np.concatenate(mats)
    pools = json.loads((Path(a.root) / "experiments/E9_dl21_23_dense/data/pools.json").read_text())
    judged = {q: [int(d) for d in pools[sn]["judged"][q]] for sn in ("dl19j", "dl20j") for q in pools[sn]["qids"]}
    fs = sorted((emb / a.index).glob("d_???.npy"))
    assert [int(f.stem[2:]) for f in fs] == list(range(len(fs))), "missing shards"
    n = sum(np.load(f, mmap_mode="r").shape[0] for f in fs)
    keep = np.zeros(n, bool)
    keep[[d for q in judged.values() for d in q if d < n]] = True
    perm = np.random.default_rng(0).permutation(n)
    masks = {}
    for name, sz in SIZES.items():
        m = keep.copy()
        if sz is None or sz >= n:
            m[:] = True
        else:
            m[perm[:sz]] = True
        masks[name] = m
    res = {name: (np.full((len(Q), K), -9, np.float32), np.full((len(Q), K), -1, np.int64)) for name in SIZES}
    for j, f in enumerate(fs):
        d = np.load(f).astype(np.float32)
        s = Q @ d.T
        ids = np.arange(j * SIZE, j * SIZE + d.shape[0])
        for name, m in masks.items():
            mm = m[ids]
            if mm.all():
                res[name] = topk_merge(*res[name], s, ids)
            elif mm.any():
                res[name] = topk_merge(*res[name], s[:, mm], ids[mm])
        print(f"exact {a.index} shard {j + 1}/{len(fs)}", flush=True)
    out = Path(a.cache) / f"exactE_{a.index}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, qk=np.array(qk), arms=np.array(arms), n=n, sizes=np.array([int(m.sum()) for m in masks.values()]),
             **{f"s_{k}": v[0] for k, v in res.items()}, **{f"i_{k}": v[1] for k, v in res.items()})


def report(a):
    for k, r in side("e17|").items():
        if r["status"] != "ok":
            print(k, r["status"])
            continue
        ok = "matches E17" if r["check"]["identical"] else f"differs from E17 {r['check']['diff']}"
        print(f"{k:34s} {fmt(r['value'])}  ({ok})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--arm", required=True)
    e.add_argument("--gguf", required=True)
    e.add_argument("--shard", type=int)
    e.add_argument("--queries", action="store_true")
    e.add_argument("--image", default="b9246-pr27715")
    e.add_argument("--tokenizer", default="Qwen/Qwen3-Embedding-0.6B")
    e.add_argument("--collection", default=str(REPO / "data/msmarco/collection.tsv"))
    e.add_argument("--sets-dir", default=str(REPO / "data/sets"))
    e.add_argument("--emb", default=str(REPO / "data/emb17"))
    e.add_argument("--root", default=str(REPO))
    e.add_argument("--need-mib", type=int, default=4000)
    e.add_argument("--execute", action="store_true")
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--emb", default=str(REPO / "data/emb17"))
    s.add_argument("--cache", default=str(REPO / "results/cache"))
    s.add_argument("--root", default=str(REPO))
    sub.add_parser("report")
    a = ap.parse_args()
    {"embed": embed, "search": search, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
