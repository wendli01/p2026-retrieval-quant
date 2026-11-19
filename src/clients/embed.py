"""Embedders against a llama.cpp server started with --embedding (src/llamacpp.py Server).

One client for the experiments' ten embedding runners (PHASE2_MAP E1-E4): inputs are built on the host and sent to
POST /v1/embeddings in sequential requests of `bs` inputs (16; EmbeddingGemma 64), the vectors are L2-normalised on the
host and a query-document score is the dot product of the unit vectors (cosine).

Input builders (token ids from the model's own HF tokenizer unless noted; DL instruction TASK):
  qwen3emb  docs ids[:512] + <|endoftext|>; queries "Instruct: {task}\\nQuery:" + q[:512] + <|endoftext|>
            (E10 ll_emb, E16 ll_emb16; E39-E51 read the same ids pretokenised from tok39*.json)
  kalm      queries ("Instruct: {task} \\n Query: ")[:64] + q[:512]; docs d[:512]                (E21 ll21b)
  gme       chat wrapper (system = task for queries, the default assistant prompt for docs) + text[:512] +
            "<|im_end|>\\n<|im_start|>assistant\\n<|endoftext|>"                                (E21 ll21b)
  e5        tokenizer(text + </s>) with its own <s>; queries "Instruct: {task}\\nQuery: {q}"; DL **uncut**
            (E9 emb9 / E21 ll21b); BEIR runs cut sequences over 514 ids to ids[:513] + </s> (E66 prep66: e5_cut)
  harrier   <bos> + ("Instruct: {task}\\nQuery: " + q[:512] | d[:512]) + <eos>                   (E21 ll21h)
  g311      the HF tokenizer's special-token frame around text[:512] (granite-311m: <bos> text)  (E26 ll26 / check26)
  eg_st     EmbeddingGemma: tokenizer(prompt + text) with <bos> ... <eos>; prompts from the model's
            config_sentence_transformers.json ("task: search result | query: ", "title: none | text: ") (E42 tok42)
  jina_text jina-v5-nano: TEXT input "Query: " / "Document: " + passage cut to 512 server tokens via /tokenize +
            /detokenize (E33 emb33; its BEIR runs used token ids from prepjina49.py instead)

BEIR: each dataset's own instruction (E10 ll_emb INSTR) replaces TASK; ArguAna is symmetric (documents built with the
query builder); corpus text = title + " " + text (E49 prep49beir.py, E66 prep66.py).

Doc/query order (affects only which inputs share a request, i.e. batch composition): "union" = sorted keys over all
sets of the run (ll21b, ll_emb16), "per_set" = each set embedded on its own, sorted keys (emb33). Scores: float32 dot
products of the float32 unit vectors (ll21b, emb33) or, for the vector dumpers (E16/E39-E52 Qwen3-Embedding,
EmbeddingGemma), of vectors stored as float16 and read back as float32 (`vector_dtype="float16"`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

TASK = "Given a web search query, retrieve relevant passages that answer the query"


def frame(tok):
    """The special tokens the HF tokenizer puts around a text (E26 check26.py)."""
    full, body = tok("Berlin")["input_ids"], tok("Berlin", add_special_tokens=False)["input_ids"]
    i = next(k for k in range(len(full)) if full[k:k + len(body)] == body)
    return full[:i], full[i + len(body):]


def builders(name: str, tok=None, task: str = TASK, model_dir: str | Path | None = None):
    """(query_fn, doc_fn) for builder `name` (see module docstring). jina_text returns text builders."""
    enc = (lambda s: tok(s, add_special_tokens=False)["input_ids"]) if tok is not None else None  # noqa: E731
    if name == "qwen3emb":
        eot = tok.convert_tokens_to_ids("<|endoftext|>")
        ins = enc(f"Instruct: {task}\nQuery:")
        return (lambda q: ins + enc(q)[:512] + [eot]), (lambda d: enc(d)[:512] + [eot])
    if name == "kalm":
        return (lambda q: enc(f"Instruct: {task} \n Query: ")[:64] + enc(q)[:512]), (lambda d: enc(d)[:512])
    if name == "gme":
        suf = enc("<|im_end|>\n<|im_start|>assistant\n<|endoftext|>")
        dpre = enc("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n")
        qpre = enc(f"<|im_start|>system\n{task}<|im_end|>\n<|im_start|>user\n")
        return (lambda q: qpre + enc(q)[:512] + suf), (lambda d: dpre + enc(d)[:512] + suf)
    if name == "e5":
        return (lambda q: tok(f"Instruct: {task}\nQuery: {q}" + tok.eos_token)["input_ids"]), \
               (lambda d: tok(d + tok.eos_token)["input_ids"])
    if name == "e5_cut":   # E66 prep66.py: the e5 builder, sequences longer than 514 ids cut to ids[:513] + </s>
        cut = lambda ids: ids if len(ids) <= 514 else ids[:513] + [tok.eos_token_id]  # noqa: E731
        return (lambda q: cut(tok(f"Instruct: {task}\nQuery: {q}" + tok.eos_token)["input_ids"])), \
               (lambda d: cut(tok(d + tok.eos_token)["input_ids"]))
    if name == "harrier":
        pre = enc(f"Instruct: {task}\nQuery: ")
        return (lambda q: [tok.bos_token_id] + pre + enc(q)[:512] + [tok.eos_token_id]), \
               (lambda d: [tok.bos_token_id] + enc(d)[:512] + [tok.eos_token_id])
    if name == "g311":
        pre, suf = frame(tok)
        f = lambda t: pre + enc(t)[:512] + suf  # noqa: E731
        return f, f
    if name == "eg_st":
        pr = json.loads((Path(model_dir) / "config_sentence_transformers.json").read_text())["prompts"]
        return (lambda q: tok(pr["query"] + q)["input_ids"]), (lambda d: tok(pr["document"] + d)["input_ids"])
    if name == "jina_text":
        return (lambda q: "Query: " + q), (lambda d: "Document: " + d)
    raise ValueError(name)


def embed(srv, inputs: list, bs: int = 16) -> np.ndarray:
    """Embed inputs (token-id lists or texts) in sequential requests of `bs`; L2-normalised float32 vectors."""
    res = []
    for i in range(0, len(inputs), bs):
        body = srv.post("/v1/embeddings", {"input": inputs[i:i + bs], "model": "x"})
        res += [x["embedding"] for x in sorted(body["data"], key=lambda z: z["index"])]
    v = np.asarray(res, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def server_cut(srv, text: str, n: int = 512) -> tuple[str, int]:
    """Cut `text` to n tokens of the server's tokenizer (jina-v5-nano, E33 cut())."""
    toks = srv.post("/tokenize", {"content": text})["tokens"]
    if len(toks) <= n:
        return text, 0
    return srv.post("/detokenize", {"tokens": toks[:n]})["content"] or ".", 1


def score_sets(srv, sets: dict, qf, df, bs: int = 16, scope: str = "union", vector_dtype: str = "float32",
               cut: bool = False, keep_vectors: bool = False):
    """Embed the passages and queries of `sets` ({set name: P1 set}) and score every candidate.
    Returns ({set: {qid: {docid: cosine}}}, stats[, vectors])."""
    t0 = time.time()
    out, stats, vec = {}, {"sets": {}}, {}

    def run(group: dict):
        docs, queries = {}, {}
        for s in group.values():
            for q in s["qids"]:
                queries[q] = s["queries"][q]
                for d in s["cands"][q]:
                    docs[d] = s["docs"][d]
        dk, qk = sorted(docs), sorted(queries)
        texts = [docs[k] for k in dk]
        ncut = 0
        if cut:
            cuts = [server_cut(srv, t) for t in texts]
            texts, ncut = [t for t, _ in cuts], sum(c for _, c in cuts)
        dv = embed(srv, [df(t) for t in texts], bs)
        qv = embed(srv, [qf(queries[k]) for k in qk], bs)
        if vector_dtype == "float16":
            dv, qv = dv.astype(np.float16).astype(np.float32), qv.astype(np.float16).astype(np.float32)
        di, qi = {k: i for i, k in enumerate(dk)}, {k: i for i, k in enumerate(qk)}
        for sn, s in group.items():
            out[sn] = {q: {d: float(qv[qi[q]] @ dv[di[d]]) for d in s["cands"][q]} for q in s["qids"]}
            stats["sets"][sn] = {"docs": len({d for q in s["qids"] for d in s["cands"][q]}), "queries": len(s["qids"]),
                                 "cut_512": ncut}
        if keep_vectors:
            vec.update({"dk": dk, "qk": qk, "d": dv, "q": qv})

    if scope == "union":
        run(sets)
    else:
        for sn, s in sets.items():
            run({sn: s})
    stats["embed_s"] = time.time() - t0
    return (out, stats, vec) if keep_vectors else (out, stats)
