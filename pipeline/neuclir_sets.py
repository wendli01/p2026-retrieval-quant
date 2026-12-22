"""NeuCLIR candidate lists (Section 3, Table 2, Limitations): Persian news in the track's English machine translation.

TREC NeuCLIR 2022-24: the English topics and Persian judgments of each year (trec.nist.gov) over the English MT documents
of the Persian collection (HF neuclir/neuclir1, 2,232,016 documents). 173 topics have at least one gainful document
(2022: 45, 2023: 60, 2024: 68). The query of the neural models is the topic description, that of BM25 title + description.

  nfj2  judged pools: every judged document with gain > 0, filled up to 200 per topic with gain-0 documents drawn uniformly
        (random.Random("E56-nf2-<topic>").sample over the sorted ids); labels restricted to the candidates; 34,369 pairs
  nfb   BM25 top-100 over all documents (Lucene variant, k1 1.2, b 0.75, English stopwords, Snowball stemmer); labels = all
        gainful documents of the topic; 17,300 pairs; 168 topics have a gainful document in the list

Steps (CPU; each reads the previous one's output under --data, default data/neuclir_raw):
  download  topics, qrels (NIST) and the MT documents (Hugging Face, 2.0 GB; sha256 checked)
  topics    -> topics_fas.json, qrels_fas.json
  bm25      -> run_TD.json (streams the corpus once; about 3 minutes with 8 processes, --procs)
  pools     -> pools.json, docs_mt.jsonl (title + " " + text)
  sets      -> data/sets/qwen3_{nfj2,nfb}.json   documents cut to 512 Qwen3 tokens (the Qwen3 rerankers)
               data/sets/raw_{nfj2,nfb}.json     uncut text (the embedders; pipeline/run.py cuts to 512 of their own tokens)
Runs: pipeline/run.py --dataset nf (nfj2, then nfb on the same server). Analysis: pipeline/neuclir.py.

usage: uv run --no-project --with numpy --with bm25s==0.2.13 --with PyStemmer==2.2.0.3 --with transformers==5.3.0 \\
           python pipeline/neuclir_sets.py download|topics|bm25|pools|sets [--data DIR] [--out data/sets] [--procs 4]
"""
import argparse
import collections
import gzip
import hashlib
import json
import random
import re
import tarfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NIST = "https://trec.nist.gov/data/neuclir/"
HF = "https://huggingface.co/datasets/neuclir/neuclir1/resolve/eae8670cf1a4b63f4c4718e48698f4c27613cc68/data/"
MT = "fas.mt.eng-00000-of-00001.jsonl.gz"
MT_SHA = "b8ae9c4dd24b59e652ea4ef3d29be585a4c49b74ad13e339acda3e0ba631d91c"
TOPICS = {"2022": "2022/topics.0720.utf8.jsonl", "2023": "2023/neuclir-2023-topics.0605.jsonl",
          "2024": "neuclir24.topics.0614.jsonl"}
# official evaluation files with the gains the track scores nDCG with (0 / 1 / 3); 2023's is inside the tar file
QRELS = {"2022": "2022/2022-qrels.fas", "2023": "2023/neuclir-2023-qrels.final.tar.gz", "2024": "2024-qrels.fas.with-gains"}
QRELS_2023 = "qrels.final.gains.fas"
CAP, DEPTH, CUT = 200, 100, 512
K1, B = 1.2, 0.75


def local(D, rel):
    return D / "dl" / rel.replace("/", "_")


def download(D):
    (D / "dl").mkdir(parents=True, exist_ok=True)
    for rel in [*TOPICS.values(), *QRELS.values()]:
        if not local(D, rel).exists():
            urllib.request.urlretrieve(NIST + rel, local(D, rel))
            print(rel, flush=True)
    if not (D / "dl" / MT).exists():
        urllib.request.urlretrieve(HF + MT, D / "dl" / MT)
    h = hashlib.sha256()
    with open(D / "dl" / MT, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    assert h.hexdigest() == MT_SHA, "MT documents: sha256 differs"


def qrel_lines(D, y):
    p = local(D, QRELS[y])
    if y != "2023":
        return p.read_text().splitlines()
    with tarfile.open(p) as t:
        m = next(m for m in t.getmembers() if Path(m.name).name == QRELS_2023)
        return t.extractfile(m).read().decode().splitlines()


def topics(D):
    T, Q = {}, {}
    for y in TOPICS:
        qr = collections.defaultdict(dict)
        for line in qrel_lines(D, y):
            t, lang, d, g = line.split()
            if d != lang:   # the 2024 file repeats every line without a document id ("<topic> fas fas 0")
                qr[t][d] = int(g)
        en = {}
        for line in local(D, TOPICS[y]).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            en[str(r["topic_id"])] = next(x for x in r["topics"] if x["lang"] == "eng" and x["source"] == "original")
        for t in qr:
            T[t] = {"year": y, "title": " ".join(en[t]["topic_title"].split()),
                    "description": " ".join(en[t]["topic_description"].split())}
            Q[t] = qr[t]
    (D / "topics_fas.json").write_text(json.dumps(T, indent=0, ensure_ascii=False))
    (D / "qrels_fas.json").write_text(json.dumps(Q))
    print(f"{len(Q)} topics, {sum(any(g > 0 for g in v.values()) for v in Q.values())} with a gainful document")


# ------------------------------------------------------------------ BM25 (scores as bm25s 0.2.13 "lucene", streamed)
_S = {}


def _init(vocab):
    import Stemmer
    from bm25s.stopwords import STOPWORDS_EN
    _S.update(vocab=vocab, stem=Stemmer.Stemmer("english"), stop=set(STOPWORDS_EN), cache={}, pat=re.compile(r"(?u)\b\w\w+\b"))


def tokens(text):
    """bm25s.tokenize(stopwords="en", stemmer=English Snowball): lower-cased words, stopwords removed, then stemmed."""
    out = []
    for w in _S["pat"].findall(text.lower()):
        if w not in _S["stop"]:
            if w not in _S["cache"]:
                _S["cache"][w] = _S["stem"].stemWord(w)
            out.append(_S["cache"][w])
    return out


def text_of(r):
    return (r.get("title", "") + " " + r["text"]).strip()


def _work(lines):
    ids, lens, post = [], [], []
    for i, line in enumerate(lines):
        r = json.loads(line)
        t = tokens(text_of(r))
        ids.append(r["id"])
        lens.append(max(len(t), 1))
        post += [(i, j, n) for j, n in collections.Counter(_S["vocab"][s] for s in t if s in _S["vocab"]).items()]
    return ids, lens, post


def _chunks(path, n=2000):
    buf = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            buf.append(line)
            if len(buf) == n:
                yield buf
                buf = []
    if buf:
        yield buf


def bm25(D, procs):
    import numpy as np
    T = json.loads((D / "topics_fas.json").read_text())
    _init({})
    qt = {q: tokens(t["title"] + " " + t["description"]) for q, t in T.items()}
    vocab = {s: j for j, s in enumerate(sorted({s for ts in qt.values() for s in ts}))}
    ids, lens, P = [], [], []
    with Pool(procs, initializer=_init, initargs=(vocab,)) as pool:
        for cid, lc, post in pool.imap(_work, _chunks(D / "dl" / MT)):
            p = np.asarray(post, np.int64).reshape(-1, 3)
            p[:, 0] += len(ids)
            P.append(p.astype(np.int32))
            ids += cid
            lens += lc
    lens, P = np.asarray(lens, float), np.concatenate(P)
    P = P[np.argsort(P[:, 1], kind="stable")]
    lo = np.searchsorted(P[:, 1], np.arange(len(vocab) + 1))
    N, norm = len(ids), K1 * (1 - B + B * lens / lens.mean())
    out = {}
    for q, ts in qt.items():
        sc = np.zeros(N)
        for s in ts:   # a repeated query token counts again
            a, b = lo[vocab[s]], lo[vocab[s] + 1]
            d, tf = P[a:b, 0], P[a:b, 2].astype(float)
            sc[d] += np.log(1 + (N - (b - a) + 0.5) / ((b - a) + 0.5)) * tf / (norm[d] + tf)
        top = np.lexsort((np.arange(N), -sc))[:DEPTH]   # ties in corpus order
        out[q] = [(ids[i], float(sc[i])) for i in top if sc[i] > 0]
    (D / "run_TD.json").write_text(json.dumps(out))
    print(f"{N} documents, {len(vocab)} query terms, {len(P)} postings")


# ------------------------------------------------------------------ candidate lists and set files
def pools(D):
    Q, T, run = (json.loads((D / f).read_text()) for f in ("qrels_fas.json", "topics_fas.json", "run_TD.json"))
    qids = sorted((q for q in Q if any(g > 0 for g in Q[q].values())), key=int)
    queries = {q: T[q]["description"] for q in qids}
    pos = {q: {d: g for d, g in Q[q].items() if g > 0} for q in qids}
    cj = {}
    for q in qids:
        rel, non = sorted(pos[q]), sorted(d for d, g in Q[q].items() if g == 0)
        cj[q] = sorted(rel + random.Random(f"E56-nf2-{q}").sample(non, min(max(0, CAP - len(rel)), len(non))))
    cb = {q: [d for d, _ in run[q][:DEPTH]] for q in qids}
    P = {"nfj2": dict(qids=qids, queries=queries, cands=cj, rel={q: {d: Q[q][d] for d in cj[q] if Q[q][d] > 0} for q in qids},
                      judged={q: {d: Q[q][d] for d in cj[q]} for q in qids}),
         "nfb": dict(qids=qids, queries=queries, cands=cb, rel=pos, judged={q: Q[q] for q in qids})}
    (D / "pools.json").write_text(json.dumps(P))
    want = {d for s in P.values() for c in s["cands"].values() for d in c}
    got = {}
    for lines in _chunks(D / "dl" / MT):
        for line in lines:
            i = line.find('"id": "')
            if line[i + 7:i + 43] in want:
                r = json.loads(line)
                got[r["id"]] = text_of(r)
    assert set(got) == want, len(want - set(got))
    with open(D / "docs_mt.jsonl", "w", encoding="utf-8") as f:
        for d in sorted(got):
            f.write(json.dumps({"id": d, "text": got[d]}, ensure_ascii=False) + "\n")
    print({k: sum(map(len, s["cands"].values())) for k, s in P.items()}, len(want), "documents")


def sets(D, out, tokenizer):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer)
    P = json.loads((D / "pools.json").read_text())
    txt = {r["id"]: r["text"] for r in map(json.loads, open(D / "docs_mt.jsonl", encoding="utf-8"))}
    cut = {}
    for d, t in txt.items():
        ids = tok(t, add_special_tokens=False)["input_ids"]
        cut[d] = t if len(ids) <= CUT else tok.decode(ids[:CUT])
    out.mkdir(parents=True, exist_ok=True)
    for sn, s in P.items():
        used = sorted({d for c in s["cands"].values() for d in c})
        for prefix, docs in (("qwen3", cut), ("raw", txt)):
            (out / f"{prefix}_{sn}.json").write_text(json.dumps({**s, "docs": {d: docs[d] for d in used}}))
        print(sn, len(s["qids"]), "topics,", len(used), "documents")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["download", "topics", "bm25", "pools", "sets"])
    ap.add_argument("--data", type=Path, default=REPO / "data/neuclir_raw")
    ap.add_argument("--out", type=Path, default=REPO / "data/sets")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-Reranker-0.6B")
    a = ap.parse_args()
    if a.step == "bm25":
        bm25(a.data, a.procs)
    elif a.step == "sets":
        sets(a.data, a.out, a.tokenizer)
    else:
        {"download": download, "topics": topics, "pools": pools}[a.step](a.data)


if __name__ == "__main__":
    main()
