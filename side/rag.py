"""RAG test: does a quantized retrieval stack change the generator's answers? (E28, E37; Limitations)

Paper (Limitations): "in a RAG test with 5,610 questions, no 4-bit retrieval stack changes answer accuracy by more than
0.006". Replaces E28 prep28.py / run28.py / gen28.py / judge28.py / ana28.py and E37 emb37.py / pipe37.py / grid37.py /
ana37.py (the retrieval runs themselves are pipeline/run.py and side/vllm_formats.py arms over the RAG sets).

Data: 5,610 questions (NQ-open test 3,610 + TriviaQA 2,000) with the FiD retriever's top-100 passages (E28 prep28.py,
sets data/sets/qwen3_<nqNN|tqNN>.json in P1 format). A retrieval arm is a score directory over these sets (reranker:
every one of the 100 candidates; embedder: cosine over the 100; two-stage stack: the embedder's top K re-ordered by the
reranker, scores 10,000 + reranker logit inside the top K, the cosine elsewhere: E37 pipe37.py / grid37.py convention).

  generate  top-5 passages of an arm (descending score, ties by retriever rank) -> generator prompt (E28 INSTR and
            "Document [i] (Title: ...)" blocks) -> answer, temperature 0, at most 64 tokens; cached by
            sha1(generator, prompt) in results/rag/<gtag>/cache.jsonl, so identical contexts are generated once
  judge     every (question, prediction) pair that is not an exact match -> the judge model (temperature 0, max 1,024
            tokens, reasoning effort "low"), cache results/rag/<gtag>/judge_<jtag>.jsonl
  report    the K = 20 two-stage cells of E37's grid against the 16-bit stack: judge-accuracy delta [95% CI] from
            experiments/E37_e2e_quant_pipeline/results/grid_summary.json (stored); the paper's number is the largest
            |delta| over the 4-bit stacks

Generator RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8, judge gpt-oss-120b, through any OpenAI-compatible endpoint:
src/gateway.py reads LLM_BASE_URL and LLM_API_KEY from the environment or a local .env (not part of this repository).
At most --workers requests in flight.

usage:
  python side/rag.py generate --arm results/raw/q06e/Q4_K_M --sets nq00,nq01 --gtag mistral32 [--workers 4]
  python side/rag.py judge --gtag mistral32 --sets nq00,nq01 --arm results/raw/q06e/Q4_K_M
  python side/rag.py report [--root DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

GEN = "RedHatAI/Mistral-Small-3.2-24B-Instruct-2506-FP8"
JUDGE = "gpt-oss-120b"
INSTR = ("Answer the question using the documents below. Reply with the answer only, as a short phrase "
         "(a few words), without explanation.")
JPROMPT = ("You are grading answers to trivia and open-domain questions.\n"
           "Question: {q}\nGold answers (any one is correct): {gold}\nPredicted answer: {pred}\n\n"
           "Is the predicted answer correct, i.e. does it name the same entity, date, number or fact as one of the gold "
           "answers (extra correct detail is fine; a different or less specific answer is not)? "
           "Reply with exactly one word: yes or no.")


def norm(s):
    """SQuAD answer normalisation (E28 ana28.norm): lowercase, no punctuation, no articles, collapsed whitespace."""
    import re
    import string
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact(pred, answers):
    """EM of the prediction's first line (E28 ana28.gen_metrics)."""
    pred = (pred or "").strip().split("\n")[0]
    return any(norm(pred) == norm(x) for x in answers)


def prompt(question, passages):
    ctx = "\n\n".join(f"Document [{i + 1}] (Title: {p.split(chr(10), 1)[0]}) {p.split(chr(10), 1)[-1]}"
                      for i, p in enumerate(passages))
    return f"{INSTR}\n\n{ctx}\n\nQuestion: {question}\nAnswer:"


def topk(s, scores, q, k):
    c = s["cands"][q]
    if scores is None:
        return c[:k]
    return sorted(c, key=lambda d: (-scores[q][d], c.index(d)))[:k]


def _cache(path: Path) -> dict:
    return {json.loads(l)["key"]: json.loads(l) for l in path.read_text().splitlines()} if path.exists() else {}


def generate(a):
    import gateway as G
    base, key = G.endpoint(a.env)
    out = Path(a.out) / a.gtag
    out.mkdir(parents=True, exist_ok=True)
    cf = out / "cache.jsonl"
    cache = _cache(cf)
    todo = {}
    for sn in a.sets.split(","):
        s = json.loads((Path(a.sets_dir) / f"qwen3_{sn}.json").read_text())
        sc = None if a.arm == "fid" else json.loads((Path(a.arm) / f"{sn}.json").read_text())["scores"]
        for q in s["qids"]:
            p = prompt(s["queries"][q], [s["docs"][d] for d in topk(s, sc, q, a.k)])
            k = hashlib.sha1((a.gen + "\0" + p).encode()).hexdigest()
            if k not in cache:
                todo[k] = p
    print(f"{len(todo)} uncached prompts", flush=True)

    def one(kp):
        k, p = kp
        return dict(key=k, answer=G.text_of(G.chat(base, key, a.gen, p, max_tokens=64)))
    with ThreadPoolExecutor(a.workers) as ex, open(cf, "a") as fh:
        for r in ex.map(one, todo.items()):
            fh.write(json.dumps(r) + "\n")


def judge(a):
    import gateway as G
    base, key = G.endpoint(a.env)
    out = Path(a.out) / a.gtag
    gen = _cache(out / "cache.jsonl")
    jf = out / f"judge_{a.jtag}.jsonl"
    done = _cache(jf)
    todo = {}
    for sn in a.sets.split(","):
        s = json.loads((Path(a.sets_dir) / f"qwen3_{sn}.json").read_text())
        sc = None if a.arm == "fid" else json.loads((Path(a.arm) / f"{sn}.json").read_text())["scores"]
        for q in s["qids"]:
            p = prompt(s["queries"][q], [s["docs"][d] for d in topk(s, sc, q, a.k)])
            g = gen.get(hashlib.sha1((a.gen + "\0" + p).encode()).hexdigest())
            if g is None:
                continue
            gold = s["answers"][q]
            if exact(g["answer"], gold):
                continue   # exact match counts as correct without a call
            k = hashlib.sha1((s["queries"][q] + "\0" + g["answer"]).encode()).hexdigest()
            if k not in done:
                todo[k] = JPROMPT.format(q=s["queries"][q], gold="; ".join(gold[:20]), pred=g["answer"])

    def one(kp):
        k, p = kp
        return dict(key=k, verdict=G.text_of(G.chat(base, key, a.judge, p, max_tokens=1024, effort="low")))
    with ThreadPoolExecutor(a.workers) as ex, open(jf, "a") as fh:
        for r in ex.map(one, todo.items()):
            fh.write(json.dumps(r) + "\n")


def report(a):
    g = json.loads((Path(a.root) / "experiments/E37_e2e_quant_pipeline/results/grid_summary.json").read_text())["vs_k20"]
    cells = {k: v["judge"] for k, v in g.items() if k.endswith(".k20") and v.get("judge") is not None
             and not k.startswith("ll_f16.q06-bf16")}
    for k, (d, lo, hi, tost) in sorted(cells.items(), key=lambda t: t[1][0]):
        print(f"{k:34s} judge {d:+.4f} [{lo:+.4f}, {hi:+.4f}]{'' if tost else ' (not equivalent)'}")
    four = {k: v for k, v in cells.items() if any(t in k for t in ("q4", "Q4", "w4", "gptq", "awq", "rtn"))}
    pool = four or cells
    m = max(pool.items(), key=lambda t: abs(t[1][0]))
    print(f"largest |judge delta| over {'4-bit' if four else 'all'} K = 20 cells: {m[0]} {m[1][0]:+.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "judge"):
        p = sub.add_parser(name)
        p.add_argument("--arm", required=True, help="score directory of a retrieval arm, or fid")
        p.add_argument("--sets", required=True)
        p.add_argument("--gtag", required=True)
        p.add_argument("--gen", default=GEN)
        p.add_argument("--judge", default=JUDGE)
        p.add_argument("--jtag", default="gptoss")
        p.add_argument("--k", type=int, default=5)
        p.add_argument("--workers", type=int, default=4)
        p.add_argument("--sets-dir", default=str(REPO / "data/sets"))
        p.add_argument("--out", default=str(REPO / "results/rag"))
        p.add_argument("--env", default=None, help="a .env file with LLM_BASE_URL / LLM_API_KEY (default ./.env)")
    r = sub.add_parser("report")
    r.add_argument("--root", default=str(REPO))
    a = ap.parse_args()
    {"generate": generate, "judge": judge, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
