"""One arm on one dataset: a GGUF (+ adapter) in a llama.cpp server -> per-query scores in the layout pipeline/cells.py
reads (`results/raw/<key>/<config>/<set>.json`, {"scores": {qid: {docid: score}}, ...}).

Replaces the experiments' per-experiment runner copies (PHASE2_MAP section 3): Qwen3-Reranker /v1/rerank (E9 rr9,
E18 rr18, E31 rr31, E45 rr45, E51 rr51), the logit rerankers and token-id embedders (E21 ll21b and its wrappers ll21h,
ll26, ll30, ll47, ll49, ll52, ll67), jina-v5-nano (E33 emb33, emb47j, emb49j), the Qwen3-Embedding / EmbeddingGemma
vector dumpers (E10, E16, E39-E52; written as scores here, vectors on request) and RankZephyr (E6 rz.py via E21 rzll21,
rz47, rz52, rz70). What stays per model is data: configs/models.yaml `run` (client, input builder, set prefix, image,
server argv as recorded, adapter position, client parameters).

  --model     model name of configs/models.yaml or its run key (q06r, q4br, lb, mxb, mxl, rz, harrier, q06e, q4be, q8be,
              e5, kalm, gme, eg, g311, jina)
  --config    label of the configuration (F16, Q4_K_M, Q3_K_M+imatrix+cov_r32, f16_b for a noise rerun, ...): the output
              directory name
  --dataset   J (dl19j..dl23j), B (dl19b..dl23b), JB, cov (TREC-COVID covj, covb), nf (NeuCLIR nfj2, nfb), beir30 (BEIR top-30 pools of the
              rerankers), a comma list of set names, or beir (full SciFact/NFCorpus/ArguAna corpora, embedders, needs
              --tok-file with the pretokenised corpus as E49 prep49beir.py / E66 prep66.py wrote it)
  --gguf      the GGUF file; --lora an adapter GGUF (pipeline/adapter.py)
Sets are read from --sets-dir (data/sets/<prefix>_<set>.json, pipeline/sets.py) and RankZephyr pools from --pools-dir.
The DL sets are run in the order given (the paper's runs started every server with dl19j, then the remaining sets;
E51 found that the first query after a boot can differ, so keep the order when comparing with stored scores).

Run under the GPU slot lock, e.g.
  tools/with_gpu.sh uv run --no-project --with numpy --with pyyaml --with transformers==5.3.0 --with tokenizers==0.22.2 \\
      --with jinja2==3.1.6 --with sentencepiece==0.2.0 --with protobuf==6.33.5 --with ftfy==6.3.1 python pipeline/run.py --model q06r --config F16 --dataset JB \\
      --gguf models/gguf/Qwen3-Reranker-0.6B-F16.gguf
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "src"))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import sets as SETS  # noqa: E402
from llamacpp import Server  # noqa: E402

GROUPS = {"cov": ["covj", "covb"], "nf": ["nfj2", "nfb"], "beir30": ["scifact30", "nfcorpus30", "arguana30"]}
BEIR_INSTR = {"scifact": "Given a scientific claim, retrieve documents that support or refute the claim",
              "nfcorpus": "Given a question, retrieve relevant documents that best answer the question",
              "arguana": "Given a claim, find documents that refute the claim"}   # E10 ll_emb.py INSTR


def spec_of(model: str) -> tuple[str, dict]:
    cfg = yaml.safe_load((REPO / "configs/models.yaml").read_text())
    for name, r in cfg["run"].items():
        if model in (name, r["key"]):
            return name, r
    raise SystemExit(f"unknown model {model}; keys: {[r['key'] for r in cfg['run'].values()]}")


def snapshot(repo: str, revision: str) -> Path:
    hub = Path(os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"))
    p = hub / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    if not p.exists():
        raise SystemExit(f"tokenizer snapshot not found: {p} (download {repo}@{revision} or pass --model-dir)")
    return p


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def set_names(ds: str) -> list[str]:
    return GROUPS.get(ds) or SETS.expand(ds)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--image", help="override configs/models.yaml run.image (b9246 | b9246-pr27715 | full tag)")
    ap.add_argument("--argv", help="override the server flags (after -m); default: configs/models.yaml run.argv")
    ap.add_argument("--np", type=int, help="server slots (logprob rerankers 8, RankZephyr 4; 1 for exact checks)")
    ap.add_argument("--threads", type=int, help="client threads/concurrency (default = np)")
    ap.add_argument("--sets-dir", default=str(REPO / "data/sets"))
    ap.add_argument("--pools-dir", default=str(REPO / "data/rzpools"))
    ap.add_argument("--tok-file", help="pretokenised BEIR corpora (--dataset beir)")
    ap.add_argument("--model-dir", help="local tokenizer/model folder (default: HF cache snapshot of run.hf)")
    ap.add_argument("--out", default=str(REPO / "results/raw"))
    ap.add_argument("--limit", type=int, default=0, help="only the first N queries per set (smoke test)")
    ap.add_argument("--save-vectors", action="store_true", help="embedders: also write float16 vectors (npy)")
    ap.add_argument("--no-sha", action="store_true", help="skip the sha256 of the GGUF in run.json")
    ap.add_argument("--force", action="store_true", help="overwrite existing set files")
    a = ap.parse_args()

    name, R = spec_of(a.model)
    params = dict(R.get("params", {}))
    if a.np:
        params["np"] = a.np
        if "ctx" in params:   # context per slot as run: 1024 (logprob rerankers), 4352 (RankZephyr)
            params["ctx"] = (params["ctx"] // R.get("params", {}).get("np", 1)) * a.np
    if a.threads:
        params["threads"] = a.threads
    argv = (a.argv or R["argv"]).format(**params)
    out = Path(a.out) / R["key"] / a.config
    out.mkdir(parents=True, exist_ok=True)
    names = set_names(a.dataset) if a.dataset != "beir" else ["scifact", "nfcorpus", "arguana"]
    todo = [sn for sn in names if a.force or not (out / f"{sn}.json").exists()]
    if not todo:
        print(f"{R['key']} {a.config} {a.dataset}: all sets exist", flush=True)
        return

    tok = None
    mdir = Path(a.model_dir) if a.model_dir else (snapshot(R["hf"]["repo"], R["hf"]["revision"])
                                                  if len(str(R["hf"]["revision"])) == 40 else None)
    if R["client"] in ("logprob", "embed") and R.get("builder") != "jina_text":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(mdir))
    if R["client"] == "listwise":
        import clients.listwise as LW
        LW.tok(str(mdir) if mdir else None)
        assert LW.num_output_tokens(20) == 90

    def load(sn):
        bed = "J" if sn.endswith("j") else "B"
        prefix = R["sets"].get(bed, R["sets"].get("J"))
        if sn in GROUPS["nf"]:   # pipeline/neuclir_sets.py: Qwen3-cut text for the Qwen3 rerankers, uncut for the embedders
            if R["client"] not in ("rerank_endpoint", "embed"):
                raise SystemExit(f"no NeuCLIR set files for {name}")
            prefix = "raw" if R["client"] == "embed" else "qwen3"
        s = SETS.load_set(prefix, sn, a.sets_dir)
        if a.limit:
            s["qids"] = s["qids"][:a.limit]
        return s

    record = dict(model=name, key=R["key"], config=a.config, dataset=a.dataset, sets=todo, gguf=Path(a.gguf).name,
                  lora=Path(a.lora).name if a.lora else None, argv_flags=argv, client=R["client"],
                  builder=R.get("builder"), params=params, limit=a.limit,
                  t_start=time.strftime("%Y-%m-%d %H:%M:%S"))
    if not a.no_sha:
        record["gguf_sha256"] = sha256(Path(a.gguf))
        if a.lora:
            record["lora_sha256"] = sha256(Path(a.lora))
    tag = f"{R['key']}-{a.config}".lower().replace("+", "-")
    with Server(tag, a.gguf, argv, image=a.image or R["image"], lora=a.lora, lora_pos=R.get("lora_pos", "after_m"),
                need_mib=R.get("need_mib", 0), cap_mib=R.get("cap_mib", 9800), log_dir=REPO / "logs/run") as srv:
        print(f"[{tag}] up in {srv.record['boot_s']:.0f}s; argv {' '.join(srv.record['argv'][-30:])}", flush=True)
        stats = {}
        if R["client"] == "rerank_endpoint":
            from clients.pointwise import rerank_endpoint
            for sn in todo:
                sc, st = rerank_endpoint(srv, load(sn), per_req=R.get("per_req", 30))
                write(out, sn, sc, st, record)
                stats[sn] = st
        elif R["client"] == "logprob":
            from clients.pointwise import logprob
            for sn in todo:
                sc, st = logprob(srv, load(sn), R["builder"], tok, nprobs=params.get("nprobs", 64),
                                 threads=params.get("threads", params.get("np", 8)))
                write(out, sn, sc, st, record)
                stats[sn] = st
        elif R["client"] == "listwise":
            import clients.listwise as LW
            for sn in todo:
                pool = SETS.load_rzpool(sn, a.pools_dir)
                qids = LW.answerable(pool, 100)
                if a.limit:
                    qids = qids[:a.limit]
                rec = LW.rerank_pool(srv, pool, 100, conc=params.get("threads", params.get("np", 4)), qids=qids)
                sc = rec.pop("scores")
                write(out, sn, sc, rec, record)
                stats[sn] = {k: rec[k] for k in ("wall_s", "n_windows", "malformed_rate", "strict_rate")}
        elif R["client"] == "embed":
            from clients.embed import builders, score_sets
            if a.dataset == "beir":
                stats = beir(srv, a, R, params, out, record)
            else:
                qf, df = builders(R["builder"], tok, model_dir=mdir)
                group = {sn: load(sn) for sn in todo}
                res = score_sets(srv, group, qf, df, bs=params.get("bs", 16), scope=params.get("scope", "union"),
                                 vector_dtype=params.get("vector_dtype", "float32"), cut=params.get("cut", False),
                                 keep_vectors=a.save_vectors)
                for sn in todo:
                    write(out, sn, res[0][sn], res[1]["sets"][sn], record)
                stats = res[1]
                if a.save_vectors:
                    v = res[2]
                    np.save(out / "d.npy", v["d"].astype(np.float16))
                    np.save(out / "q.npy", v["q"].astype(np.float16))
                    (out / "ids.json").write_text(json.dumps({"dk": v["dk"], "qk": v["qk"]}))
        else:
            raise SystemExit(R["client"])
    record.update(server=srv.record, stats=stats, t_end=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(out / "run.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")
    print(f"[{tag}] done; VRAM peak {srv.record.get('vram_peak_mib')} MiB -> {out}", flush=True)


def write(out: Path, sn: str, scores: dict, stats: dict, record: dict):
    (out / f"{sn}.json").write_text(json.dumps({"model": record["model"], "config": record["config"], "set": sn,
                                                "scores": scores, "stats": stats}))
    print(f"  {sn}: {len(scores)} queries, {sum(map(len, scores.values()))} scores", flush=True)


def beir(srv, a, R, params, out: Path, record: dict) -> dict:
    """Full-corpus BEIR runs of an embedder from pretokenised corpora ({set: {keys, qids, d, q, qrels}}, E49/E66):
    vectors (float16, as stored by E49/E66) and the top-100 scores per query (enough for nDCG@10)."""
    from clients.embed import embed
    T = json.loads(Path(a.tok_file).read_text())
    stats = {}
    for sn in ("scifact", "nfcorpus", "arguana"):
        t0 = time.time()
        dv = embed(srv, T[sn]["d"], params.get("bs", 16)).astype(np.float16)
        qv = embed(srv, T[sn]["q"], params.get("bs", 16)).astype(np.float16)
        S = qv.astype(np.float32) @ dv.astype(np.float32).T
        top = np.argsort(-S, axis=1, kind="stable")[:, :100]
        sc = {q: {T[sn]["keys"][j]: float(S[i, j]) for j in top[i]} for i, q in enumerate(T[sn]["qids"])}
        write(out, sn, sc, {"docs": len(T[sn]["keys"]), "queries": len(T[sn]["qids"]), "s": time.time() - t0}, record)
        if a.save_vectors:
            np.save(out / f"{sn}_d.npy", dv)
            np.save(out / f"{sn}_q.npy", qv)
        stats[sn] = {"docs": len(T[sn]["keys"]), "queries": len(T[sn]["qids"])}
    return stats


if __name__ == "__main__":
    main()
