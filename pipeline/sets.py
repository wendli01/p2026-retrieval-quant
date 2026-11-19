"""Candidate lists with passage text -> data/sets/<prefix>_<set>.json (the files the runners read).

Vendors the experiments' set preparation (E9 neardupes.py and prep_data.py pools|passages|sets, E12 prep_sets.py,
E26 prep26.py, E30 prep30.py, E42 prep42.py, E47 prep47rz.py pools) with the per-prefix choices of configs/datasets.yaml,
so the rebuilt files equal the stored ones (see `method` there). CPU only, HF offline (tokenizers from the local cache).

Steps (run in this order; each reads the previous step's output under --data):
  neardupes  raw TREC DL21-23 qrels/runs + NIST near-duplicate list         -> data/neardupe_class.json
  pools      DL21-23 judged pools / BM25 top-100 from the raw TREC files,
             DL19/20 verbatim from P1's set files (--p1 DIR; P1 prep_data.py) -> data/pools.json, data/need_pids.txt
             (or take the shipped experiments/E9_dl21_23_dense/data/pools.json and skip this step)
  passages   MS MARCO v1 (DL19/20 candidates, from collection.tar.gz) and v2 (DL21-23, from msmarco_v2_passage.tar)
                                                                            -> data/passages_v1.json, data/passages_v2.json
  raw        untruncated text of every set                                  -> data/sets/raw_all.json
  sets       per prefix: passages cut to 512 tokens of the prefix's tokenizer -> data/sets/<prefix>_<set>.json
  rzpools    RankZephyr pools (BM25 sets, untruncated)                      -> data/rzpools/<name>.json
  union      EmbeddingGemma: sorted union of passages and queries           -> data/sets/<prefix>_union.json
  external   TREC-COVID, BEIR, MIRACL-de, MS MARCO 8.8M: prints the original builders (not vendored; they need their
             own downloads and BM25 / embedding steps), see configs/datasets.yaml

usage (repository root):
  uv run --with pyyaml --with transformers python pipeline/sets.py neardupes|pools|passages|raw [--data data] [--raw data/raw] [--p1 DIR]
  uv run --with pyyaml --with transformers python pipeline/sets.py sets --prefix qwen3 [--sets dl19j,dl19b] [--out data/sets]
  uv run --with pyyaml python pipeline/sets.py rzpools|external
"""
import argparse
import collections
import glob
import gzip
import json
import math
import os
import random
import subprocess
import sys
import tarfile
import threading
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "TOKENIZERS_PARALLELISM"):
    os.environ.setdefault(_v, "4" if _v != "TOKENIZERS_PARALLELISM" else "false")
REPO = Path(__file__).resolve().parents[1]
YEARS = ("dl19", "dl20", "dl21", "dl22", "dl23")
ALL = [f"{y}{t}" for y in YEARS for t in "jb"]
QRELS = {"2021": "2021.qrels.pass.final.txt", "2022": "2022.qrels.pass.withDupes.txt",
         "2023": "2023.qrels.pass.withDupes.txt"}
CAP = {"2022": 200}
V1_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz"


def cfg():
    import yaml
    return yaml.safe_load((REPO / "configs/datasets.yaml").read_text())


def load(p):
    return json.loads(Path(p).read_text())


# ------------------------------------------------------------------ DL21-23 pools (E9 neardupes.py, prep_data.py)
def qrels(raw, y):
    j = collections.defaultdict(dict)
    for line in open(raw / QRELS[y]):
        q, _, d, g = line.split()
        j[q][d] = int(g)
    return j


def stratified(judg, cap, seed):
    """<= cap passages, grade proportions preserved (largest remainder), >= 1 of every grade present (E9 rule)."""
    by = collections.defaultdict(list)
    for d, g in judg.items():
        by[g].append(d)
    n = len(judg)
    if n <= cap:
        return sorted(judg)
    quota = {g: cap * len(v) / n for g, v in by.items()}
    alloc = {g: max(1, math.floor(x)) for g, x in quota.items()}
    rest = cap - sum(alloc.values())
    for g in sorted(quota, key=lambda g: -(quota[g] - math.floor(quota[g]))):
        if rest <= 0:
            break
        if alloc[g] < len(by[g]):
            alloc[g] += 1
            rest -= 1
    rng = random.Random(seed)
    out = []
    for g in sorted(by):
        out += rng.sample(sorted(by[g]), min(alloc[g], len(by[g])))
    return sorted(out)


def step_neardupes(a):
    raw, need = Path(a.raw), set()
    for f in QRELS.values():
        for line in open(raw / f):
            need.add(line.split()[2])
    for y in QRELS:
        for line in gzip.open(raw / f"{y}_passage_top100.txt.gz", "rt"):
            need.add(line.split()[2])
    out = {}
    p = subprocess.Popen(["zcat", str(raw / "msmarco-v2-passage-neardupes.txt.gz")], stdout=subprocess.PIPE, bufsize=1 << 24)
    for line in p.stdout:
        parts = line.split(b" ", 2)
        pid = parts[1].decode()
        if pid in need:
            out[pid] = parts[0].decode()
    p.wait()
    print("mapped", len(out), "of", len(need))   # E9 kept only mapped passages (every needed one was mapped)
    Path(a.data).mkdir(parents=True, exist_ok=True)
    (Path(a.data) / "neardupe_class.json").write_text(json.dumps(out))
    print("neardupe classes:", len(out))


def step_pools(a):
    raw, D = Path(a.raw), Path(a.data)
    cls = load(D / "neardupe_class.json")
    sets = {}
    for tag in ("dl19", "dl20"):          # P1 sets (P1 prep_data.py: rank_llm BM25 pools + DL19/20 qrels)
        for kind in "jb":
            s = load(Path(a.p1) / f"qwen3_{tag}{kind}.json")
            sets[f"{tag}{kind}"] = {k: s[k] for k in ("qids", "queries", "cands", "rel", "judged")}
            sets[f"{tag}{kind}"]["src"] = "P1 (MS MARCO v1 passage)"
    for y in ("2021", "2022", "2023"):
        tag = "dl" + y[2:]
        qr = qrels(raw, y)
        queries = dict(line.rstrip("\n").split("\t", 1) for line in open(raw / f"{y}_queries.tsv"))
        qids = sorted(qr, key=int)
        cands, judged = {}, {}
        for q in qids:
            j = qr[q]
            if y != "2021":
                j = {d: g for d, g in j.items() if cls[d] == d}
            keep = stratified(j, CAP[y], f"E9-{tag}-{q}") if y in CAP else sorted(j)
            cands[q] = keep
            judged[q] = {d: j[d] for d in keep}
        rel = {q: {d: g for d, g in judged[q].items() if g > 0} for q in qids}
        sets[f"{tag}j"] = dict(qids=qids, queries={q: queries[q] for q in qids}, cands=cands, rel=rel, judged=judged,
                              src=f"TREC DL {y} ({QRELS[y]})")
        run = collections.defaultdict(list)
        for line in gzip.open(raw / f"{y}_passage_top100.txt.gz", "rt"):
            q, _, d, r, _, _ = line.split()
            run[q].append((int(r), d))
        bc = {q: [d for _, d in sorted(run[q])][:100] for q in qids}
        sets[f"{tag}b"] = dict(qids=qids, queries={q: queries[q] for q in qids}, cands=bc,
                              rel={q: {d: g for d, g in qr[q].items() if g > 0} for q in qids},
                              judged={q: dict(qr[q]) for q in qids}, src=f"TREC DL {y} official top-100 (Anserini BM25)")
    (D / "pools.json").write_text(json.dumps(sets))
    need = sorted({d for sn, s in sets.items() if sn[:4] in ("dl21", "dl22", "dl23") for q in s["qids"] for d in s["cands"][q]})
    (D / "need_pids.txt").write_text("\n".join(need))
    print("pools:", {sn: len(s["qids"]) for sn, s in sets.items()}, "v2 passages needed:", len(need))


# ------------------------------------------------------------------ passage texts
def step_passages(a):
    raw, D = Path(a.raw), Path(a.data)
    sets = load(D / "pools.json")
    v1 = {d for sn, s in sets.items() if sn[:4] in ("dl19", "dl20") for q in s["qids"] for d in s["cands"][q]}
    v2 = set((D / "need_pids.txt").read_text().split())
    if not (D / "passages_v1.json").exists():           # P1 fetch_msmarco_judged.py
        got = {}
        src = raw / "collection.tar.gz"
        fh = open(src, "rb") if src.exists() else urllib.request.urlopen(V1_URL, timeout=600)
        with tarfile.open(fileobj=fh, mode="r|gz") as tf:
            for m in tf:
                f = tf.extractfile(m)
                if f is None:
                    continue
                for line in f:
                    pid, txt = line.decode("utf-8").rstrip("\n").split("\t", 1)
                    if pid in v1:
                        got[pid] = txt
        print("v1:", len(got), "missing", len(v1 - set(got)))
        (D / "passages_v1.json").write_text(json.dumps(got))
    if not (D / "passages_v2.json").exists():           # E9 prep_data.py passages
        got = {}
        with tarfile.open(raw / "msmarco_v2_passage.tar", "r|") as tf:
            for m in tf:
                if not m.name.endswith(".gz"):
                    continue
                f = tf.extractfile(m)
                p = subprocess.Popen(["gzip", "-dc"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
                t = threading.Thread(target=lambda: (p.stdin.write(f.read()), p.stdin.close()))
                t.start()
                for line in p.stdout:
                    pid = line[9:line.index(b'"', 9)].decode()
                    if pid in v2:
                        got[pid] = json.loads(line)["passage"]
                t.join()
                p.wait()
        print("v2:", len(got), "missing", len(v2 - set(got)))
        (D / "passages_v2.json").write_text(json.dumps(got))


def texts(D):
    txt = load(D / "passages_v1.json")
    txt.update(load(D / "passages_v2.json"))
    return txt


def step_raw(a):
    """raw_all.json: every set with its untruncated passages, docs in first-appearance order (E9 prep_data.py sets)."""
    D, out = Path(a.data), Path(a.out)
    sets, txt = load(D / "pools.json"), texts(D)
    raw = {sn: {**s, "docs": {d: txt[d] for q in s["qids"] for d in s["cands"][q]}} for sn, s in sets.items()}
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw_all.json").write_text(json.dumps(raw))


# ------------------------------------------------------------------ per-prefix truncation
def tokenizer(repo):
    from transformers import AutoTokenizer
    if os.path.isdir(repo):
        return AutoTokenizer.from_pretrained(repo)
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    snaps = sorted(glob.glob(str(hub / f"models--{repo.replace('/', '--')}/snapshots/*")))
    if not snaps:
        raise FileNotFoundError(f"{repo} not in the local HF cache (download it, or pass a local folder via --tokenizer)")
    return AutoTokenizer.from_pretrained(snaps[0])


def cut(tok, t):
    ids = tok(t, add_special_tokens=False)["input_ids"]
    return (t, False) if len(ids) <= 512 else (tok.decode(ids[:512]), True)


def build(tok, s, method, txt=None):
    """One set with its passages cut for one prefix. method e9: from pools + texts, sorted docs, keeps src;
    e12: raw_all order, no src; e30: sorted, no src; e26: set order (equal as parsed JSON only)."""
    keys5 = ("qids", "queries", "cands", "rel", "judged")
    if method == "e9":
        used = sorted({d for q in s["qids"] for d in s["cands"][q]})
        docs = {d: cut(tok, txt[d])[0] for d in used}
        return {**s, "docs": docs}
    if method == "e12":
        order = list(s["docs"])
    elif method == "e30":
        order = sorted({d for q in s["qids"] for d in s["cands"][q]})
    elif method == "e26":
        order = list({d for q in s["qids"] for d in s["cands"][q]})
    else:
        raise ValueError(method)
    return {**{k: s[k] for k in keys5}, "docs": {d: cut(tok, s["docs"][d])[0] for d in order}}


def step_sets(a):
    C = cfg()["prefixes"][a.prefix]
    D, out = Path(a.data), Path(a.out)
    tok = tokenizer(a.tokenizer or C["tokenizer"])
    names = a.sets.split(",") if a.sets else ALL
    out.mkdir(parents=True, exist_ok=True)
    method = C["method"]
    if method == "e9":
        sets, txt = load(D / "pools.json"), texts(D)
    else:
        sets, txt = load(Path(a.raw_all) if a.raw_all else out / "raw_all.json"), None
    for sn in names:
        m = method if isinstance(method, str) else method["judged" if sn.endswith("j") else "bm25"]
        s = build(tok, sets[sn], m, txt)
        (out / f"{a.prefix}_{sn}.json").write_text(json.dumps(s))
        print(a.prefix, sn, len(s["qids"]), "queries", len(s["docs"]), "passages", flush=True)


def step_union(a):
    """E42 prep42.py: sorted union of passages and queries over the ten sets of one prefix."""
    out = Path(a.out)
    docs, queries = {}, {}
    for sn in ALL:
        s = load(out / f"{a.prefix}_{sn}.json")
        for q in s["qids"]:
            assert queries.setdefault(q, s["queries"][q]) == s["queries"][q]
        for d, t in s["docs"].items():
            assert docs.setdefault(d, t) == t
    dk, qk = sorted(docs), sorted(queries)
    (out / f"{a.prefix}_union.json").write_text(json.dumps({"dk": dk, "qk": qk, "docs": [docs[k] for k in dk],
                                                            "queries": [queries[k] for k in qk]}))


def step_rzpools(a):
    """DL19/20: E47 prep47rz.py rebuild (docs sorted, its src string); DL21-23: E9 raw_all BM25 sets verbatim."""
    out_sets = Path(a.out)
    raw = load(Path(a.raw_all) if a.raw_all else out_sets / "raw_all.json")
    rz = Path(a.rzpools)
    rz.mkdir(parents=True, exist_ok=True)
    for y, name in (("dl19b", "dl19_bm25_c100"), ("dl20b", "dl20_bm25_c100")):
        r = raw[y]
        docs = {d for q in r["qids"] for d in r["cands"][q]}
        p = {"qids": r["qids"], "queries": r["queries"], "cands": r["cands"], "rel": r["rel"], "judged": r["judged"],
             "src": f"E47 rebuild of {name} from E9 raw_all {y} ({r['src']})", "docs": {d: r["docs"][d] for d in sorted(docs)}}
        (rz / f"{name}.json").write_text(json.dumps(p))
    for y in ("dl21b", "dl22b", "dl23b"):
        (rz / f"{y}.json").write_text(json.dumps(raw[y]))
    print("rzpools ->", rz)


def step_external(a):
    b = cfg()["beds"]
    for k in ("trec-covid", "beir-full", "beir-top30", "miracl-de", "msmarco-full"):
        print(f"{k}: {b[k].get('script')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["neardupes", "pools", "passages", "raw", "sets", "union", "rzpools", "external"])
    ap.add_argument("--data", default=str(REPO / "data"), help="pools.json, neardupe classes and passage texts")
    ap.add_argument("--raw", default=str(REPO / "data/raw"), help="raw TREC / MS MARCO downloads")
    ap.add_argument("--p1", default=str(REPO / "data/p1"), help="P1's DL19/20 set files (qwen3_dl19j.json, ...)")
    ap.add_argument("--out", default=str(REPO / "data/sets"))
    ap.add_argument("--rzpools", default=str(REPO / "data/rzpools"))
    ap.add_argument("--raw-all", default=None, help="raw_all.json (default <out>/raw_all.json)")
    ap.add_argument("--prefix")
    ap.add_argument("--tokenizer", default=None, help="local tokenizer folder (e.g. for the gated EmbeddingGemma repo)")
    ap.add_argument("--sets", default=None, help="comma-separated set names (default all ten DL sets)")
    a = ap.parse_args()
    globals()[f"step_{a.step}"](a)


if __name__ == "__main__":
    sys.exit(main())
