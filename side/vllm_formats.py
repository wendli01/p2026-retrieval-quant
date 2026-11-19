"""vLLM weight and KV formats: FP8 W8A8 for every model (Sec. 4) and the vLLM cells of the label-free check's unseen set
(FP8 / GPTQ / AWQ weights, fp8 KV, bf16 reruns; Sec. 6).

Paper: "FP8 weights and activations in vLLM are equivalent for all 14 models tested" (Sec. 4); the unseen
configurations "vLLM models with FP8 or 4-bit (GPTQ, AWQ) weights" (Sec. 6). Replaces E14 run14.py / queue.sh / crun.sh /
arm.sh, E15 run14.py, E9 vq9.py, E12 vr12.py, E21 phase B vLLM arms, E26 vr26.py, E27 quant27.py / run27.py, E8
quant_llmc.py, and the analyses analyze14.py, analyze21b.py, analyze18.py (vLLM part), analyze26.py, analyze27.py.

  quantize  compressed-tensors checkpoints with llm-compressor 0.14 in the side/llmc image (CPU; AWQ needs CUDA):
            FP8_DYNAMIC (W8A8), GPTQ_W4A16 / AWQ_W4A16 (calibration prompts: E8 calib_rerank.txt BEIR-train reranker
            prompts, E27 MS MARCO prompts), KV_FP8; lm_head kept in 16 bit
  run       one src/vllm.Job per arm (side/vllm_worker.py): the arm table below is E14 queue.sh (compiled mode, the
            Qwen3 rerankers on FlashInfer with 2 GiB KV, mxbai-large FLASH_ATTN 4 GiB, Qwen3-Embedding-8B 2 GiB); the
            other models' FP8 arms (E21/E26/E18) use the same worker kinds with their recorded settings
            (configs: experiments' summary records `cfg`). bf16 arm "a" is the reference, "b" the noise rerun.
  report    FP8 W8A8 verdicts: pipeline/cells.py recomputes every FP8 record the paper used from the per-candidate
            scores into results/side.json (`fp8|...`, 14 of 16 records; RankZephyr and Qwen3-Embedding-4B stay stored)

usage:
  python side/vllm_formats.py quantize --src HF_DIR --out models/hf_quant/X-FP8_DYNAMIC --scheme FP8_DYNAMIC [--execute]
  python side/vllm_formats.py run --arm v06:c_w8a8 [--execute]          (GPU, under tools/with_gpu.sh)
  python side/vllm_formats.py report
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "side"))
from _common import fmt, side  # noqa: E402

GiB = 1 << 30
ALL = ["dl19j", "dl20j", "dl21j", "dl22j", "dl23j", "dl19b", "dl20b", "dl21b", "dl22b", "dl23b"]
Q06, Q4B, MXL, Q8B = "Qwen/Qwen3-Reranker-0.6B", "Qwen/Qwen3-Reranker-4B", "mixedbread-ai/mxbai-rerank-large-v2", \
    "Qwen/Qwen3-Embedding-8B"
QW = dict(kind="qwen3", attn="FLASHINFER", kv_bytes=2 * GiB, mml=2048, mns=128, mbt=16384, kv_dtype="auto")
MX = dict(kind="mx", attn="FLASH_ATTN", kv_bytes=4 * GiB, mml=4096, mns=128, mbt=16384)
EM = dict(kind="emb", attn="FLASH_ATTN", kv_bytes=2 * GiB, mml=1024, mns=128, mbt=8192)
# E14 queue.sh: (rmodel, arm) -> config; "e_" arms are eager, "c_" compiled (vLLM's default mode)
ARMS = {
    ("v06", "c_bf16_a"): dict(QW, model=Q06), ("v06", "c_bf16_b"): dict(QW, model=Q06),
    ("v06", "c_w8a8"): dict(QW, model="/q/Qwen3-Reranker-0.6B-FP8_DYNAMIC", tok=Q06),
    ("v06", "c_fp8on"): dict(QW, model=Q06, quant="fp8"),
    ("v4b", "c_bf16_a"): dict(QW, model=Q4B), ("v4b", "c_bf16_b"): dict(QW, model=Q4B),
    ("v4b", "c_w8a8"): dict(QW, model="/q/Qwen3-Reranker-4B-FP8_DYNAMIC", tok=Q4B),
    ("mxl", "c_bf16_a"): dict(MX, model=MXL), ("mxl", "c_bf16_b"): dict(MX, model=MXL),
    ("mxl", "c_w8a8"): dict(MX, model="/q/mxbai-large-v2-FP8", tok=MXL),
    ("q8b", "c_bf16_a"): dict(EM, model=Q8B), ("q8b", "c_bf16_b"): dict(EM, model=Q8B),
    ("q8b", "c_w8a8"): dict(EM, model="/q/Qwen3-Embedding-8B-FP8_DYNAMIC", tok=Q8B),
}
NEED = {"v06": 9000, "v4b": 17000, "mxl": 12000, "q8b": 23000}


def quantize(a):
    cmd = ["docker", "run", "--rm", "--name", "nfr-exp-r2-llmc", "--cpus", "4", "--memory", "20g",
           "-e", "CUDA_VISIBLE_DEVICES=", "-e", "OMP_NUM_THREADS=4", "-v", f"{Path(a.src).resolve()}:/src:ro",
           "-v", f"{Path(a.out).resolve().parent}:/out", "-v", f"{REPO / 'side/llmc'}:/llmc:ro"]
    if a.calib:
        cmd += ["-v", f"{Path(a.calib).resolve()}:/calib.txt:ro"]
    cmd += ["--entrypoint", "python3", a.image, "/llmc/quant_llmc.py", "/src", f"/out/{Path(a.out).name}", a.scheme]
    if a.calib:
        cmd += ["/calib.txt", str(a.ncalib)]
    print(" ".join(cmd))
    if a.execute:
        subprocess.run(cmd, check=True)


def run(a):
    from vllm import Job   # src/vllm.py (host side)
    m, arm = a.arm.split(":")
    cfg = dict(ARMS[(m, arm)], rmodel=m, arm=arm, eager=arm.startswith("e_"), sets=a.sets.split(","), out=f"/out/{m}/{arm}")
    job = Job(f"vllm-{m}-{arm}", cfg, out_dir=a.out, mounts={a.quant_dir: "/q", a.sets_dir: "/sets"},
              need_mib=NEED.get(m, 12000), cap_mib=NEED.get(m, 12000) + 3000)
    print(" ".join(job.argv()))
    if a.execute:
        print(job.run())


def report(a):
    for k, r in side("fp8|").items():
        ok = "matches stored" if r["check"]["identical"] else f"differs {r['check']['diff']}"
        print(f"{k:34s} {fmt(r['value'])}  ({r['stored_source']}: {ok})")
    print("stored only: RankZephyr-7B (E9 fi_bf16_a / fi_w8a8 with E8's DL19/20 base), Qwen3-Embedding-4B (E21 vectors)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("quantize")
    q.add_argument("--src", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--scheme", required=True, choices=["FP8_DYNAMIC", "W4A16", "GPTQ_W4A16", "AWQ_W4A16", "KV_FP8"])
    q.add_argument("--calib")
    q.add_argument("--ncalib", type=int, default=256)
    q.add_argument("--image", default="nfr-e8-llmc:0.14")
    q.add_argument("--execute", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True, help="rmodel:arm, e.g. v06:c_w8a8 (see ARMS)")
    r.add_argument("--sets", default=",".join(ALL))
    r.add_argument("--sets-dir", default=str(REPO / "data/sets"))
    r.add_argument("--quant-dir", default=str(REPO / "models/hf_quant"))
    r.add_argument("--out", default=str(REPO / "results/raw_vllm"))
    r.add_argument("--execute", action="store_true")
    sub.add_parser("report")
    a = ap.parse_args()
    {"quantize": quantize, "run": run, "report": report}[a.cmd](a)


if __name__ == "__main__":
    main()
