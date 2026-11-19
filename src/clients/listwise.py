"""RankZephyr (castorini/rank_zephyr_7b_v1_full) listwise reranking against a llama.cpp (or vLLM) server.

Vendored from the E6 client (experiments/E6_listwise/scripts/rz.py, a replica of rank_llm 0.25.7) and E21 rzll21.py,
which the E21/E47/E52/E70 arms ran unchanged:
  prompt    rank_zephyr_template: system message, prefix/body/suffix, `_replace_number`, passages ftfy-cleaned and cut to
            300 * (20 / window) words, shortened until prompt + answer <= 4096 tokens; zephyr chat template; ftfy again
  decoding  greedy (temperature 0), max_tokens = min_tokens = the token length of the full permutation answer for the
            window (90 for 20 passages); llama.cpp ignores min_tokens, so a window may stop early at EOS (parsing is
            unaffected). llama.cpp path (rzll21.generate): non-streaming /v1/completions with cache_prompt false.
  parsing   rank_llm receive_permutation: keep the digits, 1-based -> 0-based, drop duplicates and out-of-range ids, append
            the missing ones in their input order
  window    sliding from the bottom of the list: rank_end 100, window 20, stride 10 (9 windows per query)
  queries   answerable queries only (at least one relevant passage among the first rank_end candidates)
  scores    {qid: {docid: -rank}} (rank 0 = first) after reranking
Concurrency: conc queries in parallel against -np conc slots (4 in the paper's arms). At -np 4 batch composition varies
and the output is not run-to-run reproducible (E70: F16 vs F16 rerun identical on 35 of 43 DL19 queries); -np 1 with
conc 1 is bit-reproducible (E70 zero-adapter check: 4,300 / 4,300 scores).
Needs transformers (RankZephyr's tokenizer, chat template), sentencepiece and protobuf (the checkpoint ships only the
slow tokenizer.model; transformers 5 converts it with them, without them it asks for tiktoken) and ftfy (versions: README).
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MODEL = "castorini/rank_zephyr_7b_v1_full"
SYSTEM = "You are RankLLM, an intelligent assistant that can rank passages based on their relevancy to the query"
PREFIX = ("I will provide you with {num} passages, each indicated by a numerical identifier []. "
          "Rank the passages based on their relevance to the search query: {query}.\n")
BODY = "[{rank}] {candidate}\n"
SUFFIX = ("Search Query: {query}.\nRank the {num} passages above based on their relevance to the search query. "
          "All the passages should be included and listed using identifiers, in descending order of relevance. "
          "The output format should be [] > [], e.g., [2] > [1], Answer concisely and directly and only respond with "
          "the ranking results, do not say any word or explain.")
CTX = 4096
_tok = None


def tok(path: str | None = None):
    """RankZephyr's tokenizer (HF repo id or a local snapshot path), loaded on first use."""
    global _tok
    if _tok is None:
        from transformers import AutoTokenizer
        _tok = AutoTokenizer.from_pretrained(path or MODEL)
    return _tok


def replace_number(s: str) -> str:
    return re.sub(r"\[(\d+)\]", r"(\1)", s)


def num_output_tokens(w: int) -> int:
    """Token count of the full permutation answer for a window of `w` passages (rank_llm's output length)."""
    return len(tok().encode(" > ".join(f"[{i+1}]" for i in range(w)))) - 1


def content(text: str, max_len: float) -> str:
    from ftfy import fix_text
    c = fix_text(text.strip())
    return replace_number(" ".join(c.split()[: int(max_len)]))


def create_prompt(query: str, texts: list[str]) -> tuple[str, int]:
    """RankZephyr's chat prompt for one window, passages shortened until prompt + answer fit 4096 tokens."""
    from ftfy import fix_text
    w = len(texts)
    q = replace_number(query)
    max_len = 300 * (20 / w)
    nout = num_output_tokens(w)
    while True:
        body = "".join(BODY.format(rank=i + 1, candidate=content(t, max_len)) for i, t in enumerate(texts))
        user = PREFIX.format(num=w, query=q) + body + SUFFIX.format(num=w, query=q)
        prompt = tok().apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                           tokenize=False, add_generation_prompt=True)
        prompt = fix_text(prompt)
        n = len(tok().encode(prompt))
        if n <= CTX - nout:
            return prompt, n
        max_len -= max(1, (n - CTX + nout) // (w * 4))


def clean_response(r: str) -> str:
    if "</think>" in r:
        r = r.split("</think>")[-1].strip()
    return "".join(c if c.isdigit() else " " for c in r).strip()


def parse(resp: str, w: int):
    """rank_llm receive_permutation + malformed-output diagnostics."""
    ids = [int(x) - 1 for x in clean_response(resp).split()]
    first = ids[:w]
    diag = {"n_ids": len(ids), "oob": sum(1 for x in first if not 0 <= x < w),
            "dup": len(first) - len(set(first)), "missing": w - len({x for x in ids if 0 <= x < w}),
            "missing_first_w": w - len({x for x in first if 0 <= x < w}),
            "strict": bool(re.fullmatch(r"\[\d+\]( > \[\d+\])*", resp.strip()))}
    diag["malformed"] = diag["missing_first_w"] > 0 or diag["oob"] > 0 or diag["dup"] > 0
    seen = []
    for x in ids:
        if x not in seen:
            seen.append(x)
    perm = [x for x in seen if 0 <= x < w]
    perm += [x for x in range(w) if x not in perm]
    return perm, diag


def generate(srv, prompt: str, nout: int, model: str = "m"):
    """Greedy /v1/completions call (llama.cpp path of E21 rzll21.py: non-streaming, cache_prompt off)."""
    t0 = time.time()
    out = srv.post("/v1/completions", {"model": model, "prompt": prompt, "max_tokens": nout, "min_tokens": nout,
                                       "temperature": 0.0, "stream": False, "cache_prompt": False})
    u = out.get("usage", {})
    return out["choices"][0]["text"], {"lat": time.time() - t0, "n_out": u.get("completion_tokens"),
                                       "n_in": u.get("prompt_tokens"), "finish": out["choices"][0].get("finish_reason")}


def rerank_query(srv, query, cands, texts, rank_end, window=20, stride=10):
    """Sliding-window rerank of cands[:rank_end] -> (final order, per-window records)."""
    order = list(cands[:rank_end])
    wins = []
    end, start = rank_end, rank_end - window
    while end > 0 and start + stride != 0:
        start = max(start, 0)
        seg = order[start:end]
        prompt, nin = create_prompt(query, [texts[d] for d in seg])
        resp, tm = generate(srv, prompt, num_output_tokens(len(seg)))
        perm, diag = parse(resp, len(seg))
        order[start:end] = [seg[i] for i in perm]
        wins.append({"start": start, "end": end, "resp": resp, "nin": nin, **diag, **tm})
        end -= stride
        start -= stride
    return order, wins


def answerable(pool: dict, rank_end: int = 100) -> list[str]:
    return [q for q in pool["qids"] if set(pool["cands"][q][:rank_end]) & set(pool["rel"][q])]


def rerank_pool(srv, pool: dict, depth: int = 100, conc: int = 4, qids: list[str] | None = None) -> dict:
    """Rerank the answerable queries of a pool (E6 rz.quality); returns the record the experiments stored
    (scores {qid: {docid: -rank}}, windows, wall time, malformed rates)."""
    qids = answerable(pool, depth) if qids is None else qids

    def one(q):
        order, wins = rerank_query(srv, pool["queries"][q], pool["cands"][q], pool["docs"], depth)
        return q, order, wins

    t0 = time.time()
    with ThreadPoolExecutor(conc) as ex:
        outs = list(ex.map(one, qids))
    allw = [w for _, _, ws in outs for w in ws]
    return {"depth": depth, "conc": conc, "scores": {q: {d: -i for i, d in enumerate(o)} for q, o, _ in outs},
            "windows": {q: w for q, _, w in outs}, "wall_s": time.time() - t0, "n_windows": len(allw),
            "malformed_rate": float(np.mean([w["malformed"] for w in allw])),
            "strict_rate": float(np.mean([w["strict"] for w in allw])),
            "missing_rate": float(np.mean([w["missing"] > 0 for w in allw]))}
