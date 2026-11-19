"""Pointwise rerankers against a llama.cpp server (src/llamacpp.py Server).

Two backends, as the experiments ran them:

rerank_endpoint  Qwen3-Reranker-0.6B / 4B (E9 rr9.py = E18 rr18.py = E31 rr31.py; E45 rr45.py = E51 rr51.py):
                 POST /v1/rerank {query, documents, top_n}, --per-req (30) documents per request, queries in set order,
                 one request at a time; score = relevance_score (the GGUF carries the template and the yes/no head:
                 P(yes) after llama.cpp's rank pooling). Passages are pre-cut to 512 Qwen3 tokens in the set files;
                 nothing is cut at run time.
                 abort_after: E18 stops after > 20 request errors, E51 after the first (both write nothing for that set).
                 warmup: E51 replays the last query of the previous set when a run starts in the middle of the list
                 (the first query after a boot scored differently in 7 of 10,828 pairs once); runs that start at the
                 first set (dl19j) need no warm-up.
logprob          logit rerankers lb-reranker-0.5B, mxbai-rerank-base/large-v2 (E21 ll21b.py and its wrappers E30, E47,
                 E49, E52): token ids built on the host exactly as the vLLM runners did, POST /completion
                 {prompt: ids, n_predict 1, n_probs 64, temperature 0, cache_prompt false}; score from the next-token
                 log-probabilities: lb = expected grade over "1".."7" (renormalised), mxbai = logprob("1") - logprob("0").
                 A target outside the top-64 list gets the list's smallest log-probability (`miss_rate`).
                 8 client threads against -np 8 (as run): batch composition varies, so scores are not bit-reproducible
                 run to run at -np 8 (use threads=1 with -np 1 for exact checks).
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LB_SYS = ("Given a query and a piece of text, output a score of 1-7 based on how related the query is to the text. 1 means "
          "least related and 7 is most related.")
MXB_TASK = ("You are a search relevance expert who evaluates how well documents match search queries. For each "
            "query-document pair, carefully analyze the semantic relationship between them, then provide your binary "
            "relevance judgment (0 for not relevant, 1 for relevant).\nRelevance:")


# ---------------------------------------------------------------------------------------------- /v1/rerank (Qwen3)
def rerank_endpoint(srv, s: dict, per_req: int = 30, abort_after: int = 20, warmup: dict | None = None):
    """Score every (query, candidate) pair of set `s` (P1 format) via /v1/rerank.
    warmup: optional {"query": q, "documents": [...]} request sent first and discarded (E51 split-run rule).
    Returns (scores {qid: {docid: score}}, stats)."""
    if warmup:
        srv.post("/v1/rerank", dict(warmup, top_n=len(warmup["documents"])))
    scores, npairs, ntok, errs = {}, 0, 0, 0
    t0 = time.time()
    for q in s["qids"]:
        keys, sc = s["cands"][q], {}
        for i in range(0, len(keys), per_req):
            part = keys[i:i + per_req]
            try:
                body = srv.post("/v1/rerank", {"query": s["queries"][q], "documents": [s["docs"][k] for k in part],
                                               "top_n": len(part)})
            except Exception as e:  # noqa: BLE001
                errs += 1
                if errs > abort_after:
                    raise SystemExit(f"ABORT: {errs} request errors (last: {str(e)[:200]})")
                continue
            ntok += body.get("usage", {}).get("prompt_tokens", 0)
            for x in body["results"]:
                sc[part[x["index"]]] = x["relevance_score"]
            npairs += len(part)
        scores[q] = sc
    return scores, {"wall_s": time.time() - t0, "pairs": npairs, "prompt_tokens": ntok, "errors": errs}


# ---------------------------------------------------------------------------------------------- /completion (lb, mxbai)
def pair_builder(key: str, tok):
    """(query, doc) -> token ids, as the vLLM runners built them (E21 ll21b.py builders())."""
    enc = lambda x: tok(x, add_special_tokens=False)["input_ids"]  # noqa: E731
    if key == "lb":
        return lambda q, d: tok.apply_chat_template(
            [{"role": "system", "content": LB_SYS}, {"role": "user", "content": f"<<<Query>>>\n{q}\n\n<<<Context>>>\n{d}"}],
            tokenize=True, add_generation_prompt=True, return_dict=False)
    if key in ("mxb", "mxl"):
        pre = enc("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                  "<|im_start|>user\n")
        suf = enc("<|im_end|>\n<|im_start|>assistant\n")
        task = enc(MXB_TASK)
        return lambda q, d: pre + enc("query: " + q) + enc("\n") + enc("document: " + d) + enc("\n") + task + suf
    raise ValueError(key)


def targets(key: str, tok) -> list[int]:
    return [tok.convert_tokens_to_ids(str(i)) for i in range(1, 8)] if key == "lb" else \
        [tok.convert_tokens_to_ids("0"), tok.convert_tokens_to_ids("1")]


def logprob(srv, s: dict, key: str, tok, nprobs: int = 64, threads: int = 8):
    """Score every pair of set `s` from next-token log-probabilities (see module docstring).
    Returns (scores, stats incl. miss_rate and max_prompt_tokens)."""
    pf, tgt = pair_builder(key, tok), targets(key, tok)
    miss = [0, 0]

    def one(ids):
        body = srv.post("/completion", {"prompt": ids, "n_predict": 1, "n_probs": nprobs, "temperature": 0.0,
                                        "cache_prompt": False, "post_sampling_probs": False})
        lp = {t["id"]: t["logprob"] for t in body["completion_probabilities"][0]["top_logprobs"]}
        lo = min(lp.values())
        miss[1] += 1
        if any(t not in lp for t in tgt):
            miss[0] += 1
        v = np.asarray([lp.get(t, lo) for t in tgt], dtype=np.float64)
        if key == "lb":
            p = np.exp(v - v.max())
            return float((p / p.sum() * np.arange(1, 8)).sum())
        return float(v[1] - v[0])

    t0 = time.time()
    pairs = [(q, d) for q in s["qids"] for d in s["cands"][q]]
    ids = [pf(s["queries"][q], s["docs"][d]) for q, d in pairs]
    with ThreadPoolExecutor(threads) as ex:
        vals = list(ex.map(one, ids))
    scores = {}
    for (q, d), v in zip(pairs, vals):
        scores.setdefault(q, {})[d] = v
    return scores, {"wall_s": time.time() - t0, "pairs": len(pairs), "max_prompt_tokens": max(map(len, ids)),
                    "miss_rate": miss[0] / max(miss[1], 1)}
