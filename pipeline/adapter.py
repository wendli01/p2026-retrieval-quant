"""Low-rank "cov" adapters: calibration token sequences -> factors of the GGUF weight error -> LoRA adapter GGUF.

  calib    token sequences on the model's own evaluation token path (E49 prep49.py): the MS MARCO calibration items
           (data/calib/msmarco_items.json: 2,000 passages + 1,000 train queries; rerankers: data/calib/rr_pairs.json, the
           E45 query-passage pairs) through the runner's builders (src/clients), plus a check set (first dl19j query and
           its first 8 candidates) with the stored llama.cpp F16 scores -> data/calib/<key>.json
  factors  src/lowrank.py: C = E[x x^T] on the F16 trajectory, E = W_F16 - deq(W_q), cov SVD, R = 32 stored (nested);
           engine whole (E49 fac49: KaLM, mxbai, GME, granite, jina, Qwen3-Embedding-0.6B) or layerwise (E70 fac70:
           RankZephyr-7B, one decoder layer at a time; Q/K rows in GGUF order) -> data/fac/<key>_<job>.npz + .json
  export   PEFT folder -> convert_lora_to_gguf.py of the b9246 source (f16) -> data/lora/<key>_<job>_<variant>_r<r>.gguf
           (variant cov or zero; lora_alpha = r). The folder name is the adapter's general.name, so keep the tag.

The experiments ran `factors` on the GPU in the vllm/vllm-openai image (torch, transformers; fp32, TF32 off) and
`export` with the python of the llama.cpp b9246 image; --docker reruns this script inside that image (same-path
mounts, --cpus 4, --memory 20g, container nfr-exp-r2-adapter-*). On the CPU (--device cpu) the factors agree with the
GPU ones to float rounding, not bit for bit (different matmul/eigh/SVD kernels); `export` from the same factors is
bit-identical. RankZephyr's layerwise fit needs a GPU (or ~30 GB host RAM and hours on the CPU).

usage (from the repository root):
  python pipeline/adapter.py calib   --model KaLM-mini
  python pipeline/adapter.py factors --model KaLM-mini --f16 models/gguf/KaLM-mini-F16.gguf \
         --job plain=models/gguf/KaLM-mini-Q3_K_M.gguf --job ims=models/gguf/KaLM-mini-ims-Q3_K_M.gguf [--device cuda]
  python pipeline/adapter.py export  --model KaLM-mini --spec kalm_plain:cov:8 --spec kalm_plain:cov:32
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
HF = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
LLAMA_SRC = Path(os.environ.get("LLAMA_SRC", REPO / "models/llama.cpp-b9246"))
IMAGES = {"factors": "vllm/vllm-openai:latest", "export": "ghcr.io/ggml-org/llama.cpp:full-cuda-b9246"}
TASK = "Given a web search query, retrieve relevant passages that answer the query"
# model -> key, HF repo, PEFT prefix, adapter GGUF architecture, engine, builder, kind, evaluation set name of the check
ADAPTER = {
    "KaLM-mini": dict(key="kalm", repo="HIT-TMG/KaLM-embedding-multilingual-mini-instruct-v1.5", prefix="", arch="qwen2",
                      engine="whole", builder="kalm", kind="emb"),
    "GME-Qwen2-VL-2B": dict(key="gme", repo="Alibaba-NLP/gme-Qwen2-VL-2B-Instruct", prefix="model.", arch="qwen2vl",
                            engine="whole", builder="gme", kind="emb"),
    "granite-embedding-311m": dict(key="g311", repo="ibm-granite/granite-embedding-311m-multilingual-r2", prefix="",
                                   arch="modern-bert", engine="whole", builder="g311", kind="emb"),
    "mxbai-rerank-base-v2": dict(key="mxb", repo="mixedbread-ai/mxbai-rerank-base-v2", prefix="model.", arch="qwen2",
                                 engine="whole", builder="mxb", kind="rr"),
    "mxbai-rerank-large-v2": dict(key="mxl", repo="mixedbread-ai/mxbai-rerank-large-v2", prefix="model.", arch="qwen2",
                                  engine="whole", builder="mxl", kind="rr"),
    "jina-embeddings-v5-text-nano": dict(key="jina", repo=None, base="data/calib/jina_base", prefix="", arch="eurobert",
                                         engine="whole", builder="jina_ids", kind="emb",
                                         note="token ids from llama.cpp's own tokenizer (E49 prepjina49.py); base config "
                                              "written from the GGUF metadata (data/calib/jina_base/config.json)"),
    "Qwen3-Embedding-0.6B": dict(key="q06", repo="Qwen/Qwen3-Embedding-0.6B", prefix="", arch="qwen3", engine="whole",
                                 builder="qwen3emb", kind="emb"),
    "RankZephyr-7B": dict(key="rz", repo="castorini/rank_zephyr_7b_v1_full", prefix="model.", arch="llama",
                          engine="layerwise", qk_heads=(32, 8), kind="lm",
                          note="calibration = the RankZephyr imatrix text split into its prompts, tokenized by "
                               "llama-tokenize with the F16 GGUF's vocabulary (E70 prep70.py)"),
}


def snapshot(repo):
    s = sorted(glob.glob(str(HF / f"hub/models--{repo.replace('/', '--')}/snapshots/*")))
    if not s:
        raise SystemExit(f"{repo} not in the HF cache")
    return Path(s[0])


def spec_of(model):
    if model not in ADAPTER:
        raise SystemExit(f"no adapter recipe for {model!r}; known: {', '.join(ADAPTER)}")
    return ADAPTER[model]


# ---------------------------------------------------------------------------------------------------- calib (E49 prep49)
def calib(model, out, sets_dir, ref_dir, calib_dir):
    from transformers import AutoTokenizer
    sp = spec_of(model)
    if sp["kind"] not in ("emb", "rr") or sp["builder"] in ("jina_ids",):
        raise SystemExit(f"{model}: calibration builder not ported here ({sp.get('note', '')}); use the stored data/calib file")
    tok = AutoTokenizer.from_pretrained(str(snapshot(sp["repo"])))
    if sp["kind"] == "emb":
        from clients.embed import builders
        qf, df = builders(sp["builder"], tok, TASK)
        C = json.loads((calib_dir / "msmarco_items.json").read_text())
        seqs = [df(p["text"]) for p in C["passages"]] + [qf(q["text"]) for q in C["queries"]]
        src = "MS MARCO calibration items (2,000 passages + 1,000 queries), runner builders"
    else:
        from clients.pointwise import pair_builder
        pf = pair_builder(sp["key"], tok)
        P = json.loads((calib_dir / "rr_pairs.json").read_text())["pairs"]
        seqs = [pf(p["q"], p["d"]) for p in P]
        src = "E45 calib_rr.json (2,000 query-passage pairs), runner prompt builder"
    s = json.loads((Path(sets_dir) / "dl19j.json").read_text())
    q0 = s["qids"][0]
    docs = s["cands"][q0][:8]
    ref = json.loads((Path(ref_dir) / "dl19j.json").read_text())["scores"][q0]
    if sp["kind"] == "emb":
        chk = [qf(s["queries"][q0])] + [df(s["docs"][d]) for d in docs]
        tgt = None
    else:
        chk = [pf(s["queries"][q0], s["docs"][d]) for d in docs]
        tgt = [tok.convert_tokens_to_ids("0"), tok.convert_tokens_to_ids("1")]
    rec = {"seqs": seqs, "ncal": len(seqs), "ntok": sum(map(len, seqs)),
           "check": {"seqs": chk, "ref": [ref[d] for d in docs], "qid": q0, "docs": docs, "kind": sp["kind"], "target_ids": tgt},
           "meta": {"key": sp["key"], "repo": sp["repo"], "source": src, "max_len": max(map(len, seqs))}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec))
    print(rec["meta"], rec["ncal"], rec["ntok"], flush=True)


# ---------------------------------------------------------------------------------------------------- docker re-exec
def in_docker(step, argv, paths, threads, gpu=False):
    """Rerun this script inside the step's image with every given path mounted at the same absolute path."""
    image = IMAGES[step]
    name = f"nfr-exp-r2-adapter-{step}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    mounts = []
    for p in {Path(x).resolve() for x in paths if x}:
        d = p if p.is_dir() else p.parent
        mounts += ["-v", f"{d}:{d}"]
    cmd = ["docker", "run", "--rm", "--name", name, "--cpus", str(threads), "--memory", "20g",
           "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
           "-e", f"HF_HOME={HF}", "-e", f"LLAMA_SRC={LLAMA_SRC.resolve()}", "-e", "PYTHONDONTWRITEBYTECODE=1",
           "-e", f"OMP_NUM_THREADS={threads}", "-e", f"MKL_NUM_THREADS={threads}", "-e", f"OPENBLAS_NUM_THREADS={threads}",
           *(["--gpus", "all"] if gpu else ["-e", "CUDA_VISIBLE_DEVICES="]),
           "-v", f"{REPO}:{REPO}:ro", "-v", f"{HF}:{HF}:ro", "-v", f"{LLAMA_SRC.resolve()}:{LLAMA_SRC.resolve()}:ro", *mounts,
           "--entrypoint", "python3", image, "-I", str(REPO / "pipeline/adapter.py"), *argv]
    return subprocess.run(cmd).returncode


# ---------------------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["calib", "factors", "export"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--calib-dir", type=Path, default=Path(os.environ.get("CALIB_DIR", REPO / "data/calib")))
    ap.add_argument("--sets-dir", help="calib: the model's evaluation sets (<dir>/dl19j.json)")
    ap.add_argument("--ref-dir", help="calib: the stored llama.cpp F16 scores (<dir>/dl19j.json)")
    ap.add_argument("--calib", type=Path, help="factors: data/calib/<key>.json")
    ap.add_argument("--f16", type=Path)
    ap.add_argument("--job", action="append", default=[], help="factors: name=quantized base GGUF")
    ap.add_argument("--R", type=int, default=32)
    ap.add_argument("--group-gb", type=float, default=3.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "bf16"])
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--spec", action="append", default=[], help="export: <key>_<job>:<cov|zero>:<r>")
    ap.add_argument("--fac-dir", type=Path, default=REPO / "data/fac")
    ap.add_argument("--base", type=Path, help="export: HF snapshot (config) of the base model")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--docker", action="store_true", help="run factors / export in the image the experiments used")
    a = ap.parse_args()
    sp = spec_of(a.model)
    if a.docker:
        argv = [x for x in sys.argv[1:] if x != "--docker"]
        paths = [a.calib, a.f16, a.out, a.fac_dir, a.base, a.calib_dir] + [j.split("=", 1)[1] for j in a.job]
        if a.out:
            Path(a.out).mkdir(parents=True, exist_ok=True)
        sys.exit(in_docker(a.step, argv, [p for p in paths if p], a.threads, gpu=a.device.startswith("cuda")))
    try:
        import torch
        torch.set_num_threads(a.threads)
    except ImportError:
        pass
    if a.step == "calib":
        calib(a.model, a.out or REPO / f"data/calib/{sp['key']}.json", a.sets_dir, a.ref_dir, a.calib_dir)
    elif a.step == "factors":
        import numpy as np
        import lowrank as L
        Cal = json.loads(a.calib.read_text())
        jobs = dict(j.split("=", 1) for j in a.job)
        out = a.out or a.fac_dir
        out.mkdir(parents=True, exist_ok=True)
        snap = snapshot(sp["repo"]) if sp.get("repo") else None
        if sp["engine"] == "whole":
            facs, rec = L.factors_whole(sp["key"], snap, Cal, a.f16, jobs, LLAMA_SRC, a.R, a.group_gb, a.device, a.dtype,
                                        a.offload, log=lambda s: print(s, flush=True))
        else:
            facs, rec = L.factors_layerwise(snap, Cal, a.f16, jobs, LLAMA_SRC, a.R, a.device, log=lambda s: print(s, flush=True))
        for jn, f in facs.items():
            np.savez(out / f"{sp['key']}_{jn}.npz", **f)
        (out / f"fac_{sp['key']}.json").write_text(json.dumps(rec, indent=1))
        print(f"saved {sp['key']}: jobs {list(facs)}, {rec['seconds']:.0f}s", flush=True)
    elif a.step == "export":
        import lowrank as L
        base = a.base or (snapshot(sp["repo"]) if sp.get("repo") else REPO / sp["base"])
        out = a.out or REPO / "data/lora"
        for s in a.spec:
            ft, var, r = s.split(":")
            L.export_lora(a.fac_dir / f"{ft}.npz", f"{ft}_{var}_r{r}", var, int(r), base, sp["prefix"], sp["arch"], out,
                          LLAMA_SRC, sp.get("qk_heads"), log=lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
