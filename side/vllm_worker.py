"""Worker that runs INSIDE one vllm/vllm-openai container (started by src/vllm.Job): vLLM's offline LLM, runner=pooling.

E14/E15 run14.py, E9 vq9.py, E10 vr.py, E12 vr12.py and E17 vembed.py in one file (the kinds they had):
  qwen3       Qwen3-Reranker as sequence classifier (hf_overrides Qwen3ForSequenceClassification, classifier_from_token
              no/yes, is_original_qwen3_reranker); prompt = the query-first template (P1 templates.Builder("qf"), as in
              E9 vq9.py), cut to max_model_len - 8; score = raw logit(yes) - logit(no) (PoolingParams use_activation=False)
  mx          mxbai-rerank-v2: Qwen2ForSequenceClassification, classifier_from_token 0/1, from_2_way_softmax; the token-
              level reference prompt of src/clients/pointwise.py (mxb), cut to max_model_len - 1
  emb         Qwen3-Embedding: ids[:512] + <|endoftext|>, queries with the MS MARCO instruction, last-token pooling,
              unit vectors; the unique passages of all sets embedded once (sorted ids); cosine per candidate
  emb_corpus  Qwen3-Embedding over MS MARCO shards (E17 vembed.py): data under /data/collection.tsv, shards of 250,000
Common engine settings (cfg keys): gmu, mml, mns, mbt, kv_bytes, quant (fp8 = online FP8; a local W8A8 / W4A16
checkpoint is just `model`), kv_dtype, attn (backend), eager (False = vLLM's default compiled mode, E14), tok; seed 0,
prefix caching off. Sets: /sets/qwen3_<set>.json (P1 format); output /out/<set>.json {"scores": ...}.
The repository is mounted at /repo; src/ is appended to sys.path AFTER site-packages, because src/vllm.py would
otherwise shadow the vllm package.

usage (container): python3 /repo/side/vllm_worker.py '<json config>'
"""
import json
import os
import sys
import time

sys.path.append("/repo/src")
import numpy as np  # noqa: E402

cfg = json.loads(sys.argv[1])
KIND = cfg["kind"]
OVR = {"qwen3": {"architectures": ["Qwen3ForSequenceClassification"], "classifier_from_token": ["no", "yes"],
                 "is_original_qwen3_reranker": True},
       "mx": {"architectures": ["Qwen2ForSequenceClassification"], "classifier_from_token": ["0", "1"],
              "method": "from_2_way_softmax"}}
import vllm  # noqa: E402
from vllm import LLM, PoolingParams  # noqa: E402

EAGER = bool(cfg.get("eager", False))
print("VLLM_VERSION", vllm.__version__, "EAGER", EAGER, "CFG", json.dumps(cfg), flush=True)
kw = dict(gpu_memory_utilization=cfg.get("gmu", 0.3), max_model_len=cfg.get("mml", 2048), max_num_seqs=cfg.get("mns", 128),
          max_num_batched_tokens=cfg.get("mbt", 16384), enforce_eager=EAGER, seed=0, enable_prefix_caching=False)
if KIND in OVR:
    kw["hf_overrides"] = OVR[KIND]
for k, kk in (("kv_bytes", "kv_cache_memory_bytes"), ("quant", "quantization"), ("kv_dtype", "kv_cache_dtype"), ("tok", "tokenizer")):
    if cfg.get(k):
        kw[kk] = int(cfg[k]) if k == "kv_bytes" else cfg[k]
if cfg.get("attn"):
    kw["attention_config"] = {"backend": cfg["attn"]}
llm = LLM(model=cfg["model"], runner="pooling", **kw)
tok = llm.get_tokenizer()
MML = kw["max_model_len"]
OUT = cfg.get("out", "/out")
os.makedirs(OUT, exist_ok=True)


def enc(s):
    return tok(s, add_special_tokens=False)["input_ids"]


def sset(sn):
    return json.load(open(f"{cfg.get('sets_dir', '/sets')}/qwen3_{sn}.json"))


if KIND in ("qwen3", "mx"):
    PP = PoolingParams(use_activation=False)
    if KIND == "qwen3":
        pre = enc("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
                  "Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n")
        suf = enc("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        task = "Given a web search query, retrieve relevant passages that answer the query"

        def build(q, d):   # P1 templates.Builder("qwen3").ids("qf", q, d): instruct, query, document
            return (pre + enc(f"<Instruct>: {task}\n<Query>: {q}\n<Document>: {d}") + suf)[:MML - 8]
    else:
        from clients.pointwise import pair_builder
        f = pair_builder("mxb", tok)

        def build(q, d):
            return f(q, d)[:MML - 1]
    for sn in cfg["sets"]:
        s = sset(sn)
        pairs = [(q, d) for q in s["qids"] for d in s["cands"][q]]
        ids = [build(s["queries"][q], s["docs"][d]) for q, d in pairs]
        t0 = time.time()
        outs = llm.classify([{"prompt_token_ids": x} for x in ids], pooling_params=PP, use_tqdm=False)
        sc = {}
        for (q, d), o in zip(pairs, outs):
            sc.setdefault(q, {})[d] = float(o.outputs.probs[0])
        json.dump({"set": sn, "cfg": cfg, "scores": sc, "wall_s": time.time() - t0, "score_type": "logit"},
                  open(f"{OUT}/{sn}.json", "w"))
        print(f"QUALITY {sn} {len(pairs)} pairs", flush=True)
else:
    EOT = tok.convert_tokens_to_ids("<|endoftext|>")
    INS = enc("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:")

    def embed(ids, step=20000):
        vs = []
        for i in range(0, len(ids), step):
            outs = llm.embed([{"prompt_token_ids": x} for x in ids[i:i + step]], use_tqdm=False)
            vs.append(np.asarray([o.outputs.embedding for o in outs], dtype=np.float32))
        v = np.concatenate(vs)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    if KIND == "emb":
        S = {sn: sset(sn) for sn in cfg["sets"]}
        docs, queries = {}, {}
        for s in S.values():
            for q in s["qids"]:
                queries[q] = s["queries"][q]
                for d in s["cands"][q]:
                    docs[d] = s["docs"][d]
        dk, qk = sorted(docs), sorted(queries)
        dv = embed([enc(docs[k])[:512] + [EOT] for k in dk])
        qv = embed([INS + enc(queries[q])[:512] + [EOT] for q in qk])
        di, qi = {k: i for i, k in enumerate(dk)}, {k: i for i, k in enumerate(qk)}
        for sn, s in S.items():
            sc = {q: {d: float(dv[di[d]] @ qv[qi[q]]) for d in s["cands"][q]} for q in s["qids"]}
            json.dump({"set": sn, "cfg": cfg, "scores": sc, "score_type": "cosine"}, open(f"{OUT}/{sn}.json", "w"))
    elif KIND == "emb_corpus":
        SIZE = 250_000
        for sh in cfg.get("shards", []):
            texts = []
            with open("/data/collection.tsv", encoding="utf-8") as f:
                for n, line in enumerate(f):
                    if n < sh * SIZE:
                        continue
                    if n >= (sh + 1) * SIZE:
                        break
                    texts.append(line.rstrip("\n").split("\t", 1)[1])
            v = embed([x[:512] + [EOT] for x in tok(texts, add_special_tokens=False)["input_ids"]])
            np.save(f"{OUT}/d_{sh:03d}.npy", v.astype(np.float16))
        if cfg.get("queries"):
            qs = {}
            for sn in ("dl19j", "dl20j"):
                s = sset(sn)
                qs.update({q: s["queries"][q] for q in s["qids"]})
            qk = sorted(qs)
            v = embed([INS + x[:512] + [EOT] for x in tok([qs[q] for q in qk], add_special_tokens=False)["input_ids"]])
            np.save(f"{OUT}/q.npy", v.astype(np.float16))
            json.dump(qk, open(f"{OUT}/q_ids.json", "w"))
print("WORKER_DONE", flush=True)
