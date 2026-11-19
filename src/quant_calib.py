"""Calibration texts for llama-imatrix (pipeline/build.py calib), one function per recipe of the experiments.

Sources (MS MARCO only; nothing from the DL19-23 pools/queries or BEIR):
  data/calib/msmarco_items.json  2,000 MS MARCO v1 passages + 1,000 MS MARCO train queries, disjoint from the DL19-23 pools
                                 and queries (E39 prep39.py, seed 39; = E39 data/calib_texts.json)
  data/calib/msp.txt, msq.txt    further MS MARCO passages / train queries (E46 prep46.py calib_msp / calib_msq, seed 46,
                                 same exclusions), used only where a tokenizer needs more text to fill the token budget
  data/calib/calib_msmarco_qwen3.txt  E27 make_calib27.py: 128 MS MARCO train queries x {relevant, random passage} in the
                                 Qwen3-Reranker prompt (input of the E31 GPU imatrix of both Qwen3 rerankers)
CALIB_DIR overrides data/calib (e.g. point it at the experiments' own files).

Recipes (key -> text):
  e44_ms      Qwen3-Embedding (E44 prep44.py): passage<|endoftext|>, Instruct...\\nQuery:<q><|endoftext|>, shuffled (seed 44)
  e47_<k>     the Table 1 models (E47 prep47.py), k in lb mxb mxl kalm gme g311 jina e5 harrier: every item in the format
              the model is served with (rerankers: query i with passages 2i, 2i+1), passages cut at 512 tokens of the model's
              tokenizer, extra msp/msq items (2:1) until >= 400 x 512 tokens, shuffled (seed 47)
  e47_rz      RankZephyr (E47 prep47rz.py calib): rank_llm window prompts (20 passages) built by the listwise client's
              create_prompt, <s> prepended, until >= 400 x 512 tokens, shuffled (seed 47)
  e46_eg_ms   EmbeddingGemma (E46 prep46_eg.py ms): <bos>prompt+text<eos> with the ST prompts, passages cut at 512 tokens,
              extra msp/msq items 2:1 until >= 400 x 512 tokens, shuffled (seed 46)
llama-imatrix then reads the first 361 chunks of 512 tokens (--chunks 361 = E44's MS MARCO budget).
"""
from __future__ import annotations

import glob
import json
import os
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
TASK = "Given a web search query, retrieve relevant passages that answer the query"
INS_MS = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
EOT = "<|endoftext|>"
LB_SYS = ("Given a query and a piece of text, output a score of 1-7 based on how related the query is to the text. 1 means "
          "least related and 7 is most related.")
MX_PRE = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
MX_TASK = ("You are a search relevance expert who evaluates how well documents match search queries. For each "
           "query-document pair, carefully analyze the semantic relationship between them, then provide your binary "
           "relevance judgment (0 for not relevant, 1 for relevant).\nRelevance:")
MX_SUF = "<|im_end|>\n<|im_start|>assistant\n"
BUDGET = 400 * 512
REPOS = {"lb": "lightblue/lb-reranker-0.5B-v1.0", "mxb": "mixedbread-ai/mxbai-rerank-base-v2",
         "mxl": "mixedbread-ai/mxbai-rerank-large-v2", "kalm": "HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1.5",
         "gme": "Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", "g311": "ibm-granite/granite-embedding-311m-multilingual-r2",
         "e5": "intfloat/e5-mistral-7b-instruct"}


def calib_dir(root: Path = REPO) -> Path:
    return Path(os.environ.get("CALIB_DIR", root / "data/calib"))


def sources(root: Path = REPO):
    """(passages, queries, extra passages, extra queries) of the MS MARCO calibration pool."""
    d = calib_dir(root)
    T = json.loads((d / "msmarco_items.json").read_text())
    P0, Q0 = [p["text"] for p in T["passages"]], [q["text"] for q in T["queries"]]
    sp, sq = set(P0), set(Q0)
    xp = [t for t in (d / "msp.txt").read_text(encoding="utf-8").split(EOT) if t and t not in sp]
    xq = [t[len(INS_MS):] for t in (d / "msq.txt").read_text(encoding="utf-8").split(EOT) if t]
    xq = [t for t in xq if t not in sq]
    return P0, Q0, xp, xq


def hf_tokenizer(path_or_repo: str):
    from transformers import AutoTokenizer
    p = Path(path_or_repo)
    if not p.is_dir():
        p = Path(sorted(glob.glob(str(HUB / f"models--{path_or_repo.replace('/', '--')}/snapshots/*")))[0])
    return AutoTokenizer.from_pretrained(str(p))


# ---------------------------------------------------------------------------------------------------- E44 (Qwen3-Embedding)
def e44_ms(root: Path = REPO) -> tuple[str, dict]:
    T = json.loads((calib_dir(root) / "msmarco_items.json").read_text())
    items = [p["text"] + EOT for p in T["passages"]] + [INS_MS + q["text"] + EOT for q in T["queries"]]
    random.Random(44).shuffle(items)
    return "".join(items), {"key": "e44_ms", "items": len(items)}


# ---------------------------------------------------------------------------------------------------- E47 (Table 1 models)
def e47_formats(key, tok):
    """-> (query(q), doc(d), pair(q, d)) in the served format, as text with the special tokens spelled out."""
    if key == "harrier":
        return (lambda q: f"<bos>Instruct: {TASK}\nQuery: {q}<eos>"), (lambda d: f"<bos>{d}<eos>"), None
    if key == "kalm":
        return (lambda q: f"Instruct: {TASK} \n Query: {q}"), (lambda d: d), None
    if key == "gme":
        suf = "<|im_end|>\n<|im_start|>assistant\n<|endoftext|>"
        return (lambda q: f"<|im_start|>system\n{TASK}<|im_end|>\n<|im_start|>user\n{q}{suf}"), \
               (lambda d: f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{d}{suf}"), None
    if key == "e5":
        return (lambda q: f"<s>Instruct: {TASK}\nQuery: {q}</s>"), (lambda d: f"<s>{d}</s>"), None
    if key == "g311":
        return (lambda q: f"<bos>{q}"), (lambda d: f"<bos>{d}"), None
    if key == "jina":
        return (lambda q: f"Query: {q}<|end_of_text|>"), (lambda d: f"Document: {d}<|end_of_text|>"), None
    if key == "lb":
        return None, None, (lambda q, d: tok.apply_chat_template(
            [{"role": "system", "content": LB_SYS}, {"role": "user", "content": f"<<<Query>>>\n{q}\n\n<<<Context>>>\n{d}"}],
            tokenize=False, add_generation_prompt=True))
    if key in ("mxb", "mxl"):
        return None, None, (lambda q, d: f"{MX_PRE}query: {q}\ndocument: {d}\n{MX_TASK}{MX_SUF}")
    raise KeyError(key)


def e47(key: str, root: Path = REPO, harrier_tok: str | None = None) -> tuple[str, dict]:
    if key == "harrier":   # the staged copy's tokenizer (HF tokenizer minus the stray <image_soft_token>)
        tok = hf_tokenizer(harrier_tok or str(root / "models/hf/harrier-270m"))
    elif key == "jina":    # no HF tokenizer for v5-nano: tokens estimated as chars / 5 (checked in the imatrix log)
        tok = None
    else:
        tok = hf_tokenizer(REPOS[key])
    ntok = (lambda s: len(tok(s, add_special_tokens=False)["input_ids"])) if tok else (lambda s: int(len(s) / 5.0) + 1)

    def cut(t):
        if tok is None:
            return t
        ids = tok(t, add_special_tokens=False)["input_ids"]
        return t if len(ids) <= 512 else tok.decode(ids[:512])

    P0, Q0, xp, xq = sources(root)
    fq, fd, fp = e47_formats(key, tok)
    items, n, nx = [], 0, 0
    if fp:
        for i, q in enumerate(Q0):
            for d in (P0[2 * i], P0[2 * i + 1]):
                s = fp(q, cut(d))
                items.append(s)
                n += ntok(s)
            if n >= BUDGET:
                break
    else:
        for s in [fd(cut(t)) for t in P0] + [fq(t) for t in Q0]:
            items.append(s)
            n += ntok(s)
        i = 0
        while n < BUDGET and i + 1 < len(xp) and i // 2 < len(xq):
            for s in (fd(cut(xp[i])), fd(cut(xp[i + 1])), fq(xq[i // 2])):
                items.append(s)
                n += ntok(s)
            i += 2
        nx = i
    if n < 370 * 512:
        raise SystemExit(f"{key}: only {n} tokens")
    random.Random(47).shuffle(items)
    return "".join(items), {"key": f"e47_{key}", "items": len(items), "tokens_est": n, "extra_passages": nx}


def e47_rz(root: Path = REPO) -> tuple[str, dict]:
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from clients import listwise as L   # rank_llm prompt (create_prompt) and RankZephyr's tokenizer (tok)
    tok = L.tok()
    P0, Q0, xp, _ = sources(root)
    P = P0 + xp
    items, n, i = [], 0, 0
    while n < BUDGET:
        prompt, k = L.create_prompt(Q0[i], P[20 * i:20 * i + 20])
        items.append(tok.bos_token + prompt)
        n += k + 1
        i += 1
    random.Random(47).shuffle(items)
    return "".join(items), {"key": "e47_rz", "items": len(items), "queries": i, "tokens_est": n}


# ---------------------------------------------------------------------------------------------------- E46 (EmbeddingGemma)
def e46_eg_ms(root: Path = REPO, eg_dir: str | None = None) -> tuple[str, dict]:
    tok = hf_tokenizer(eg_dir or str(root / "models/hf/embeddinggemma-300m"))
    QP, DP = "task: search result | query: ", "title: none | text: "

    def cut(t):
        ids = tok(t, add_special_tokens=False)["input_ids"]
        return t if len(ids) <= 512 else tok.decode(ids[:512])

    def item(prompt, t):
        s = prompt + cut(t)
        return f"{tok.bos_token}{s}{tok.eos_token}", len(tok(s)["input_ids"])

    P, Q, xp, xq = sources(root)
    items = [item(DP, t) for t in P] + [item(QP, t) for t in Q]
    n = sum(k for _, k in items)
    i = 0
    while n < BUDGET and i < min(len(xp), 2 * len(xq)) // 2 * 2:
        for s in (item(DP, xp[i]), item(DP, xp[i + 1]), item(QP, xq[i // 2])):
            items.append(s)
            n += s[1]
        i += 2
    keep, m = [], 0
    for s, k in items:
        keep.append(s)
        m += k
        if m >= BUDGET:
            break
    if m < 370 * 512:
        raise SystemExit(f"eg ms: only {m} tokens")
    random.Random(46).shuffle(keep)
    return "".join(keep), {"key": "e46_eg_ms", "items": len(keep), "tokens_est": m}


def write(key: str, out: Path, root: Path = REPO) -> Path:
    if key == "e44_ms":
        txt, meta = e44_ms(root)
    elif key == "e47_rz":
        txt, meta = e47_rz(root)
    elif key.startswith("e47_"):
        txt, meta = e47(key[4:], root)
    elif key == "e46_eg_ms":
        txt, meta = e46_eg_ms(root)
    elif key == "e27_qwen3":
        raise SystemExit("e27_qwen3: data/calib/calib_msmarco_qwen3.txt is an input file (E27 make_calib27.py from MS MARCO "
                         "train queries/qrels and the collection); copy it, there is nothing to build here")
    else:
        raise SystemExit(f"unknown calibration recipe {key}")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt, encoding="utf-8")
    meta["chars"] = len(txt)
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(meta, flush=True)
    return out
