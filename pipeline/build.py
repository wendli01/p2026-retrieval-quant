"""GGUF files of the paper's models: HF checkpoint -> F16 GGUF -> plain levels; calibration text -> importance matrix ->
imatrix levels. CPU only (docker), llama.cpp build b9246 throughout.

Every step runs the tools the experiments ran, with the same container mount layout, because the converter writes the
model folder's name into the file (general.name: the snapshot hash for Hugging Face cache folders, the folder name for
staged copies), so a different layout changes the bytes, not the weights:

  convert   convert_hf_to_gguf.py of the b9246 *source tree* (the image's copy lacks the `conversion/` package), run by
            the b9246 image's python, HF cache mounted read-only at /hub (snapshot folders /hub/models--<org>--<name>/
            snapshots/<rev>/), staged folders at /stage/<name>; --outtype f16 (EmbeddingGemma: f32, the level source)
  quantize  /app/llama-quantize of ghcr.io/ggml-org/llama.cpp:full-cuda-b9246, no options unless the model's recipe
            names some (harrier Q8_0: --token-embedding-type q8_0); K-quant output does not depend on the thread count
            (checked by sha256 in E52), so any --threads gives the recorded files
  imatrix   /app/llama-imatrix b9246 on the CPU: -c 512 -ngl 0 --parse-special --no-ppl --chunks 361 (recipe "cpu361",
            E44-E47/E67) [+ --override-kv tokenizer.ggml.add_eos_token=bool:false for harrier and jina], computed on the
            model's "tok" F16 file where the measured file's own text tokenizer is wrong (harrier, granite), and
            -b 512 -ub 512 for the bidirectional encoders (granite, jina: a non-causal batch must fit one ubatch); recipe
            "e31" (Qwen3-Reranker 0.6B/4B): GPU, -c 512, default chunking, no --parse-special (run it under
            tools/with_gpu.sh; documented and supported with --gpu, not part of the CPU verification)

Per-model recipe: configs/models.yaml `build` (hf repo + revision, stage, converter, file basename, levels, imatrix,
recorded sha256). Pre-steps (`stage`):
  qwen3_reranker   copy the snapshot to a folder named Qwen3-Reranker-<size>: the converter keeps the yes/no
                   classification head (cls.output) only when the folder name says "Qwen3-Reranker" (E8 convert.sh);
                   with a hash-named folder the head is silently dropped and /v1/rerank scores are meaningless
  qwen3_embedding  copy the snapshot to a folder named Qwen3-Embedding-<size> (E10 gguf.sh, E39/E44/E45 rebuilds)
  harrier          E21 stage_harrier.py: config Gemma3TextModel -> Gemma3ForCausalLM (causal, full attention: plain
                   gemma3, not the bidirectional gemma-embedding arch), tokenizer without <image_soft_token>
  harrier_pad768   harrier, then E67 pad67.py: zero-pad hidden 640 -> 768 so that k-quants (256-wide blocks) apply to every
                   matrix; exactly equivalent model (see pipeline/convert/pad_harrier.py)
  e5_mistral       config MistralModel -> MistralForCausalLM (top-level files only, as E21 staged it)
  embeddinggemma   none (local checkpoint folder embeddinggemma-300m), converter flag --sentence-transformers-dense-modules
Converters (`converter`): convert_hf_to_gguf (unchanged), convert_harrier / convert_granite (unknown pre-tokenizer hash ->
"default"; the runners send token ids) and their "tok" variants (gemma4 vocabulary, for llama-imatrix's own text
tokenization), all in pipeline/convert/.

usage (from the repository root; LLAMA_SRC = the llama.cpp b9246 source tree, default models/llama.cpp-b9246):
  python pipeline/build.py stage    --model harrier-270m
  python pipeline/build.py convert  --model KaLM-mini [--tok] [--out models/gguf]
  python pipeline/build.py quantize --model KaLM-mini --types Q8_0 Q2_K [--src models/gguf/KaLM-mini-F16.gguf]
                                    [--imatrix data/imat/imatrix-kalm.gguf] [--threads 4]
  python pipeline/build.py calib    --model KaLM-mini [--out data/imat/calib_kalm.txt]      (see src/quant_calib.py)
  python pipeline/build.py imatrix  --model KaLM-mini [--gguf F16] [--calib FILE] [--out data/imat/imatrix-kalm.gguf]
  python pipeline/build.py ladder   --model KaLM-mini            (convert + all plain levels of the recipe)
  python pipeline/build.py sha      FILE ...                     (sha256 and the recorded value, if any)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "pipeline"))
IMAGE = "ghcr.io/ggml-org/llama.cpp:full-cuda-b9246"
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
LLAMA_SRC = Path(os.environ.get("LLAMA_SRC", REPO / "models/llama.cpp-b9246"))
CONVERT = REPO / "pipeline/convert"
PREFIX = "nfr-exp-r2"
LEVELS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
CPU_IMATRIX = ["-c", "512", "-ngl", "0", "--parse-special", "--no-ppl", "--chunks", "361"]
NO_ADD_EOS = ["--override-kv", "tokenizer.ggml.add_eos_token=bool:false"]


# ---------------------------------------------------------------------------------------------------- configuration
def recipes(config: Path | None = None) -> dict:
    """{model name: build recipe} from configs/models.yaml (`build` of each model), or from a fragment file."""
    y = yaml.safe_load((config or REPO / "configs/models.yaml").read_text())
    if "build" in y:                     # configs/models.yaml: top-level `build:` {model: recipe}
        return y["build"]
    return {m: v["build"] for m, v in y["models"].items() if v.get("build")}   # fragment layout models.<m>.build


def recipe(model: str, config: Path | None = None) -> dict:
    R = recipes(config)
    if model not in R:
        raise SystemExit(f"no build recipe for {model!r}; known: {', '.join(R)}")
    return R[model]


def snapshot(repo: str, rev: str | None = None) -> Path:
    """Snapshot folder of an HF repo in the local cache (the recorded revision if given)."""
    d = HUB / f"models--{repo.replace('/', '--')}/snapshots"
    if rev:
        p = d / rev
        if not p.is_dir():
            raise SystemExit(f"{repo}: revision {rev} not in the HF cache ({d}); huggingface-cli download {repo} --revision {rev}")
        return p
    s = sorted(d.glob("*"))
    if not s:
        raise SystemExit(f"{repo} not in the HF cache")
    return s[0]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def disk_guard(need_bytes: int, keep_gb: int = 150):
    free = shutil.disk_usage(REPO).free
    if free - need_bytes < keep_gb * 10**9:
        raise SystemExit(f"DISK: {free / 1e9:.0f} GB free; this step needs {need_bytes / 1e9:.1f} GB and must leave >= {keep_gb} GB")


def docker(name: str, entry: str, args: list[str], mounts: list[tuple[Path, str, str]], threads: int = 4,
           log: Path | None = None, gpu: bool = False, env: dict | None = None) -> int:
    """One CPU (or GPU) container: --cpus <threads>, --memory 20g, the caller's uid, read-only mounts where marked."""
    cname = f"{PREFIX}-{name}"
    subprocess.run(["docker", "rm", "-f", cname], capture_output=True)
    cmd = ["docker", "run", "--rm", "--name", cname, "--cpus", str(threads), "--memory", "20g",
           "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp", "-e", "HF_HUB_OFFLINE=1",
           "-e", f"OMP_NUM_THREADS={threads}"]
    cmd += ["--gpus", "all"] if gpu else ["-e", "CUDA_VISIBLE_DEVICES="]
    for k, v in (env or {}).items():
        cmd += ["-e", f"{k}={v}"]
    for host, cont, mode in mounts:
        cmd += ["-v", f"{host}:{cont}:{mode}"]
    cmd += ["--entrypoint", entry, IMAGE, *args]
    t0 = time.time()
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            fh.write(f"== {time.strftime('%F %T')} {' '.join(cmd)}\n")
            fh.flush()
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
    else:
        rc = subprocess.run(cmd).returncode
    print(f"[{cname}] rc={rc} {time.time() - t0:.0f}s", flush=True)
    return rc


# ---------------------------------------------------------------------------------------------------- stage
def stage_dir(r: dict, root: Path) -> Path | None:
    """The staged checkpoint folder of a recipe (None: the HF snapshot is converted in place)."""
    st = r.get("stage", "none")
    if st in ("none", "official_gguf"):
        return None
    return root / r["stage_name"]


def _link_tree(src: Path, dst: Path, top_only: bool = False, skip=()):
    dst.mkdir(parents=True, exist_ok=True)
    for f in (src.iterdir() if top_only else src.rglob("*")):
        if f.is_dir() or f.name in skip:
            continue
        rel = f.relative_to(src)
        t = dst / rel
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists():
            t.unlink()
        try:
            os.link(f.resolve(), t)
        except OSError:   # other file system: copy
            shutil.copyfile(f.resolve(), t)


def stage(model: str, r: dict, root: Path) -> Path | None:
    st = r.get("stage", "none")
    d = stage_dir(r, root)
    if d is None or (d / ".staged").exists():
        return d
    if st == "local":   # a checkpoint folder that is not in the HF cache (EmbeddingGemma: downloaded by hand)
        if not (d / "config.json").exists():
            raise SystemExit(f"{model}: expected the checkpoint folder {d} ({r.get('stage_note', '')})")
        return d
    snap = snapshot(r["hf"]["repo"], r["hf"].get("revision")) if r.get("hf") else None
    if st in ("qwen3_reranker", "qwen3_embedding"):
        _link_tree(snap, d)
    elif st == "e5_mistral":
        _link_tree(snap, d, top_only=True, skip=("config.json",))
        cfg = json.loads((snap / "config.json").read_text())
        assert cfg["architectures"] == ["MistralModel"], cfg["architectures"]
        cfg["architectures"] = ["MistralForCausalLM"]
        (d / "config.json").write_text(json.dumps(cfg, indent=2))
    elif st in ("harrier", "harrier_pad768"):
        from convert import stage_harrier   # pipeline/convert/stage_harrier.py
        base = root / "harrier-270m"          # the unpadded staged copy (also the measured harrier files' source)
        if not (base / "config.json").exists() or st == "harrier":
            stage_harrier.stage(snap, base)
        if st == "harrier_pad768":
            from convert import pad_harrier
            pad_harrier.pad(base, d)
    else:
        raise SystemExit(f"unknown stage {st}")
    (d / ".staged").write_text(time.strftime("%F %T") + "\n")
    print(f"staged {model} -> {d}", flush=True)
    return d


# ---------------------------------------------------------------------------------------------------- convert
def convert(model: str, r: dict, out: Path, tok: bool = False, stage_root: Path | None = None,
            threads: int = 4, log: Path | None = None) -> Path:
    """HF -> F16 (F32 for EmbeddingGemma) GGUF. --tok: the variant with a correct text tokenizer (imatrix only)."""
    if not (LLAMA_SRC / "convert_hf_to_gguf.py").exists():
        raise SystemExit(f"LLAMA_SRC={LLAMA_SRC} is not a llama.cpp b9246 source tree (see docker/llama.cpp/README.md)")
    if r.get("stage") == "official_gguf":
        raise SystemExit(f"{model}: the level source is the publisher's own F16 GGUF ({r['file']}-F16.gguf); download it "
                         f"from {r['hf']['repo']} instead of converting")
    stage_root = stage_root or REPO / "models/hf"
    d = stage(model, r, stage_root)
    outtype = r.get("outtype", "f16")
    name = r["file"] + ("-tok" if tok else "") + f"-{outtype.upper()}.gguf"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / name
    if dst.exists():
        print("exists", dst)
        return dst
    mounts = [(LLAMA_SRC, "/src", "ro"), (CONVERT, "/conv", "ro"), (out, "/out", "rw")]
    if d is None:
        snap = snapshot(r["hf"]["repo"], r["hf"].get("revision"))
        mounts.append((HUB, "/hub", "ro"))
        src = f"/hub/{snap.relative_to(HUB)}/"
    else:
        mounts.append((d.parent, "/stage", "ro"))
        src = f"/stage/{d.name}"
    conv = r.get("converter_tok" if tok else "converter", "convert_hf_to_gguf")
    script = "/src/convert_hf_to_gguf.py" if conv == "convert_hf_to_gguf" else f"/conv/{conv}.py"
    extra = list(r.get("convert_args", []))
    if tok and conv == "convert_harrier":
        extra = ["--gemma4-vocab", *extra]
    nbytes = int(r.get("f16_bytes", 0))
    disk_guard(nbytes)
    args = [script, src, *extra, "--outfile", f"/out/{name}.tmp", "--outtype", outtype]
    rc = docker(f"conv-{r['file'].lower()}"[:60], "python3", args, mounts, threads, log)
    if rc or not (out / f"{name}.tmp").exists():
        raise SystemExit(f"convert failed: {model}")
    (out / f"{name}.tmp").rename(dst)
    return dst


# ---------------------------------------------------------------------------------------------------- quantize
def quantize(model: str, r: dict, src: Path, types: list[str], out: Path, imatrix: Path | None = None,
             threads: int = 4, log: Path | None = None, suffix: str | None = None) -> list[Path]:
    """Plain (or imatrix) levels with llama-quantize b9246; output <file>[-ims]-<TYPE>.gguf (or the recipe's names)."""
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for t in types:
        tag = suffix if suffix is not None else ("-ims" if imatrix else "")
        dst = out / f"{r['file']}{tag}-{t}.gguf"
        if dst.exists():
            print("exists", dst)
            res.append(dst)
            continue
        extra = list((r.get("quant_args") or {}).get(t, []))
        mounts = [(src.parent.resolve(), "/src", "ro"), (out.resolve(), "/out", "rw")]
        args = []
        if imatrix:
            mounts.append((imatrix.parent.resolve(), "/im", "ro"))
            args += ["--imatrix", f"/im/{imatrix.name}"]
        disk_guard(src.stat().st_size // 2)
        args += [*extra, f"/src/{src.name}", f"/out/{dst.name}.tmp", t, str(threads)]
        rc = docker(f"quant-{r['file'].lower()}"[:60], "/app/llama-quantize", args, mounts, threads, log)
        if rc:
            (out / f"{dst.name}.tmp").unlink(missing_ok=True)
            raise SystemExit(f"quantize failed: {model} {t}")
        (out / f"{dst.name}.tmp").rename(dst)
        res.append(dst)
    return res


# ---------------------------------------------------------------------------------------------------- imatrix
def imatrix(model: str, r: dict, gguf: Path, calib: Path, out: Path, threads: int = 4, log: Path | None = None,
            gpu: bool = False) -> Path:
    """Importance matrix with llama-imatrix b9246 (recipe of the model: cpu361 or e31)."""
    im = r["imatrix"]
    if out.exists():
        print("exists", out)
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    # the calibration file's in-container path is written into the imatrix (imatrix.datasets); E47 kept the text next
    # to the output (/o/calib_<key>.txt), E44/E46/E67 mounted it at /c: recipe key calib_dir (default /c)
    cdir = im.get("calib_dir", "/c")
    mounts = [(gguf.parent.resolve(), "/m", "ro"), (out.parent.resolve(), "/o", "rw")]
    mounts.append((calib.resolve(), f"{cdir}/{calib.name}", "ro") if cdir == "/o" else (calib.parent.resolve(), cdir, "ro"))
    if im["recipe"] == "cpu361":
        opts = CPU_IMATRIX + ["-t", str(threads)] + list(im.get("extra", [])) + (NO_ADD_EOS if im.get("no_add_eos") else [])
        if im.get("chunks"):
            opts[opts.index("--chunks") + 1] = str(im["chunks"])
    elif im["recipe"] == "e31":
        if not gpu:
            raise SystemExit("recipe e31 (Qwen3-Reranker) ran on the GPU: pass --gpu and run under tools/with_gpu.sh")
        opts = ["-c", "512", "-ngl", "99"]
    else:
        raise SystemExit(f"unknown imatrix recipe {im['recipe']}")
    args = ["-m", f"/m/{gguf.name}", "-f", f"{cdir}/{calib.name}", "-o", f"/o/{out.name}.tmp.gguf", *opts]
    rc = docker(f"imat-{im.get('key', r['file']).lower()}"[:60], "/app/llama-imatrix", args, mounts, threads, log, gpu=gpu)
    if rc:
        raise SystemExit(f"imatrix failed: {model}")
    (out.parent / f"{out.name}.tmp.gguf").rename(out)
    return out


# ---------------------------------------------------------------------------------------------------- recorded hashes
def recorded(r: dict, name: str) -> str | None:
    return (r.get("sha256") or {}).get(name)


def check(r: dict | None, paths: list[Path], config: Path | None = None) -> list[dict]:
    """sha256 of each file and its recorded value (from recipe `r`, or, without --model, from any model's recipe)."""
    allrec = {} if r else {k: v for rr in recipes(config).values() for k, v in (rr.get("sha256") or {}).items()}
    rows = []
    for p in paths:
        s = sha256(p)
        ref = recorded(r, p.name) if r else allrec.get(p.name)
        rows.append(dict(file=p.name, bytes=p.stat().st_size, sha256=s, recorded=ref,
                         match=None if ref is None else (s == ref)))
        print(f"{p.name} {p.stat().st_size} {s} " + ("(no record)" if ref is None else ("MATCH" if s == ref else f"DIFFERS from {ref}")),
              flush=True)
    return rows


# ---------------------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["stage", "convert", "quantize", "calib", "imatrix", "ladder", "sha"])
    ap.add_argument("files", nargs="*", help="sha: files to hash")
    ap.add_argument("--model")
    ap.add_argument("--config", type=Path, help="recipes file (default configs/models.yaml)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stage-root", type=Path, default=REPO / "models/hf")
    ap.add_argument("--src", type=Path, help="quantize: source GGUF (default <out>/<file>-F16.gguf, F32 for EmbeddingGemma)")
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--imatrix", type=Path)
    ap.add_argument("--suffix", help="quantize: output tag between file name and type (default '' or '-ims')")
    ap.add_argument("--tok", action="store_true", help="convert: the text-tokenizer variant (imatrix input)")
    ap.add_argument("--gguf", type=Path, help="imatrix: model file (default the recipe's imatrix input)")
    ap.add_argument("--calib", type=Path)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--log", type=Path)
    a = ap.parse_args()
    r = recipe(a.model, a.config) if a.model else None
    gdir = a.out or REPO / "models/gguf"
    if a.step == "sha":
        check(r, [Path(f) for f in a.files], a.config)
    elif a.step == "stage":
        stage(a.model, r, a.stage_root)
    elif a.step == "convert":
        check(r, [convert(a.model, r, gdir, a.tok, a.stage_root, a.threads, a.log)])
    elif a.step == "quantize":
        src = a.src or gdir / f"{r['file']}-{r.get('outtype', 'f16').upper()}.gguf"
        check(r, quantize(a.model, r, src, a.types or r.get("levels", list(LEVELS)), gdir, a.imatrix, a.threads, a.log,
                          a.suffix))
    elif a.step == "ladder":
        f = convert(a.model, r, gdir, False, a.stage_root, a.threads, a.log)
        check(r, [f] + quantize(a.model, r, f, a.types or r.get("levels", list(LEVELS)), gdir, None, a.threads, a.log))
    elif a.step == "calib":
        import quant_calib
        im = r["imatrix"]
        out = a.out or REPO / f"data/imat/calib_{im['key']}.txt"
        quant_calib.write(im["calib"], out, root=REPO)
        check(r, [out])
    elif a.step == "imatrix":
        im = r["imatrix"]
        g = a.gguf or gdir / f"{r['file']}{'-tok' if im.get('on_tok') else ''}-F16.gguf"
        cal = a.calib or REPO / f"data/imat/calib_{im['key']}.txt"
        out = a.out or REPO / f"data/imat/imatrix-{im['key']}.gguf"
        check(r, [imatrix(a.model, r, g, cal, out, a.threads, a.log, a.gpu)])


if __name__ == "__main__":
    main()
