"""Shared helpers of the side checks: run-side commands (pipeline/run.py, pipeline/build.py) under the GPU lock, and
reading the side checks that pipeline/cells.py recomputed into results/side.json.

GPU steps are only printed unless --execute is given, so a side script can be read as the exact list of runs that
produced its inputs. Every GPU command goes through tools/with_gpu.sh (one slot per arm).
"""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UV = ["uv", "run", "--no-project", "--with", "numpy", "--with", "pyyaml", "--with", "transformers==5.3.0",
      "--with", "tokenizers==0.22.2", "--with", "jinja2==3.1.6", "--with", "ftfy==6.3.1"]


def run_cmd(model: str, config: str, dataset: str, gguf: str, lora: str | None = None, *extra: str) -> list[str]:
    """pipeline/run.py command line of one arm (GPU)."""
    cmd = [*UV, "python", "pipeline/run.py", "--model", model, "--config", config, "--dataset", dataset, "--gguf", gguf]
    if lora:
        cmd += ["--lora", lora]
    return cmd + list(extra)


def build_cmd(step: str, *args: str) -> list[str]:
    """pipeline/build.py command line (CPU)."""
    return ["uv", "run", "--no-project", "--with", "pyyaml", "python", "pipeline/build.py", step, *args]


def execute(cmds: list[list[str]], go: bool, gpu: bool = True) -> None:
    """Print the commands; with go=True run them one after the other (GPU ones under tools/with_gpu.sh)."""
    for c in cmds:
        full = (["tools/with_gpu.sh"] + c) if gpu else c
        print(" ".join(shlex.quote(x) for x in full), flush=True)
        if go:
            r = subprocess.run(full, cwd=REPO)
            if r.returncode:
                sys.exit(f"failed ({r.returncode}): {' '.join(c[:12])} ...")


def side(prefix: str = "", path: Path = REPO / "results/side.json") -> dict:
    """Side checks recomputed by pipeline/cells.py, filtered by name prefix."""
    if not path.exists():
        raise SystemExit(f"{path} missing: run pipeline/cells.py first (it writes results/side.json)")
    return {k: v for k, v in json.loads(path.read_text())["checks"].items() if k.startswith(prefix)}


def fmt(v: dict) -> str:
    return (f"{v['delta']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]" + ("" if v.get("tost") else " (not equivalent)")
            + (f", n {v['n']}" if v.get("n") else ""))
