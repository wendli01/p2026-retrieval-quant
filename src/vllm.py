"""vLLM runs with the same safety rules as src/llamacpp.py (start rule, kill-watchdog, memory limit, pmon by PID).

Two forms, as the experiments used them:

  Job      one blocking throwaway container that runs a worker script with vLLM's offline `LLM` class
           (E9 vq9.py, E10 vr.py, E12 vr12.py, E14/E15 run14.py, E17 vembed.py, E27 run27.py: runner="pooling",
           prefix caching off, seed 0; `enforce_eager` False = vLLM's default compiled mode as in E14, True = E9/E10/E12's
           eager runs). The worker here is side/vllm_worker.py; its config is one JSON argument.
  Server   `vllm serve` for clients that talk HTTP (E6 harness.py: RankZephyr via /v1/completions, jina-reranker-v3 via
           /rerank); waits for /health.

Image vllm/vllm-openai:latest as run (the experiments logged vLLM 0.30 in their VLLM_VERSION lines; pin the digest
when re-running). Container name nfr-exp-r2-<tag>; the HF cache is mounted read-only with HF_HUB_OFFLINE=1, the
repository at /repo (read-only) and the output directory at /out.

usage:
    from vllm import Job      # (src/ on sys.path)
    Job("v06-c_w8a8", {"kind": "qwen3", "model": "...", "sets": [...], ...}, out_dir="results/raw", need_mib=9000).run()
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from llamacpp import (MEMORY, PREFIX, REPO, TOTAL_MAX_MIB, VRAM_LIMIT_MIB, Monitor, gpu_used_mib, post, sh)

IMAGE = os.environ.get("VLLM_IMAGE", "vllm/vllm-openai:latest")
HF_CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))


class _Guarded:
    """Start rule + watchdog + monitor around one container (shared by Job and Server)."""

    def __init__(self, tag: str, need_mib: int, cap_mib: int, log_dir: Path | None):
        self.name = f"{PREFIX}-{re.sub(r'[^a-zA-Z0-9_.-]', '-', tag)}"
        self.need, self.cap = need_mib, cap_mib
        self.log_dir = Path(log_dir) if log_dir else REPO / "logs/run"
        self.record: dict = {}
        self.wd = self.mon = None

    def _start_guards(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        used = gpu_used_mib()
        if used + self.need > VRAM_LIMIT_MIB:
            raise SystemExit(f"REFUSE {self.name}: GPU holds {used} MiB, arm needs {self.need} MiB "
                             f"(> {VRAM_LIMIT_MIB} MiB together)")
        self.record["gpu_used_before_mib"] = used
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._wdlog = open(self.log_dir / "watchdog.log", "a")
        self.wd = subprocess.Popen([str(REPO / "tools/watchdog.sh")], stdout=self._wdlog, stderr=subprocess.STDOUT,
                                   env={**os.environ, "NAME_PREFIX": self.name, "CAP_MIB": str(self.cap),
                                        "TOTAL_MAX_MIB": str(TOTAL_MAX_MIB)})
        self.mon = Monitor(self.name, self.log_dir / f"{self.name}.pmon")

    def _stop_guards(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        if self.mon:
            self.mon.stop()
            self.record.update(vram_peak_mib=self.mon.peak, gpu_total_peak_mib=self.mon.total_peak)
        if self.wd:
            self.wd.terminate()
            self.wd.wait()
            self._wdlog.close()

    def _mounts(self, out_dir: Path | None, extra: dict | None) -> list[str]:
        m = ["-v", f"{HF_CACHE}:/root/.cache/huggingface:ro", "-v", f"{REPO}:/repo:ro"]
        if out_dir:
            m += ["-v", f"{Path(out_dir).resolve()}:/out"]
        for host, cont in (extra or {}).items():
            m += ["-v", f"{Path(host).resolve()}:{cont}:ro"]
        return m


class Job(_Guarded):
    """Blocking offline vLLM job: `python3 /repo/side/vllm_worker.py CONFIG_JSON` in one throwaway container.

    cfg      worker config (see side/vllm_worker.py): kind, model, tok, sets, eager, quant, kv_dtype, attn, kv_bytes,
             gmu, mml, mns, mbt, sets_dir (container path), out (container path under /out)
    mounts   {host dir: container dir} read-only extras (local quantized checkpoints, set files)
    """

    def __init__(self, tag: str, cfg: dict, out_dir: str | Path, mounts: dict | None = None, need_mib: int = 0,
                 cap_mib: int = 20000, log_dir: Path | None = None, worker: str = "/repo/side/vllm_worker.py"):
        super().__init__(tag, need_mib, cap_mib, log_dir)
        self.cfg, self.out_dir, self.mounts, self.worker = cfg, Path(out_dir), mounts, worker

    def argv(self) -> list[str]:
        return ["docker", "run", "--rm", "--name", self.name, "--gpus", "all", "--ipc=host", "--memory", MEMORY,
                "-e", "HF_HUB_OFFLINE=1", *self._mounts(self.out_dir, self.mounts), "--entrypoint", "python3", IMAGE,
                self.worker, json.dumps(self.cfg)]

    def run(self) -> dict:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._start_guards()
        log = self.log_dir / f"{self.name}.log"
        t0 = time.time()
        try:
            with open(log, "w") as fh:
                rc = subprocess.run(self.argv(), stdout=fh, stderr=subprocess.STDOUT).returncode
        finally:
            self._stop_guards()
        text = log.read_text(errors="replace")
        self.record.update(argv=self.argv(), rc=rc, wall_s=time.time() - t0, cfg=self.cfg,
                           vllm_version=(re.findall(r"VLLM_VERSION (\S+)", text) or [None])[0],
                           compiled=bool(re.search(r"Compiling a graph", text)))
        if rc:
            raise RuntimeError(f"{self.name} exit {rc}; see {log}")
        return self.record


class Server(_Guarded):
    """`vllm serve MODEL ARGS` context manager (E6 harness.Server): post() talks to the running server."""

    def __init__(self, tag: str, model: str, args: str | list[str], port: int = 8000, mounts: dict | None = None,
                 env: dict | None = None, need_mib: int = 0, cap_mib: int = 20000, log_dir: Path | None = None,
                 boot_s: int = 900):
        super().__init__(tag, need_mib, cap_mib, log_dir)
        self.model, self.port, self.mounts, self.env, self.boot_s = model, port, mounts, env or {}, boot_s
        self.args = args.split() if isinstance(args, str) else list(args)
        self.served, self.ip = model, None

    def argv(self) -> list[str]:
        envs = [x for k, v in {"HF_HUB_OFFLINE": "1", **self.env}.items() for x in ("-e", f"{k}={v}")]
        return ["docker", "run", "-d", "--name", self.name, "--gpus", "all", "--ipc=host", "--memory", MEMORY, *envs,
                *self._mounts(None, self.mounts), IMAGE, self.model, "--port", str(self.port), *self.args]

    def __enter__(self) -> "Server":
        self._start_guards()
        try:
            subprocess.run(self.argv(), check=True, capture_output=True)
            self.ip = sh(["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                          self.name]).strip()
            t0 = time.time()
            while time.time() - t0 < self.boot_s:
                try:
                    urllib.request.urlopen(f"http://{self.ip}:{self.port}/health", timeout=3)
                    break
                except Exception:  # noqa: BLE001
                    if sh(["docker", "inspect", "-f", "{{.State.Running}}", self.name]).strip() != "true":
                        raise RuntimeError(f"{self.name} died during boot")
                    time.sleep(2)
            else:
                raise RuntimeError(f"{self.name} not healthy after {self.boot_s} s")
            self.record.update(argv=self.argv(), boot_s=time.time() - t0)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        try:
            r = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / f"{self.name}.server.log").write_text((r.stdout + r.stderr)[-400000:])
        finally:
            self._stop_guards()
        return False

    def post(self, path: str, payload: dict, timeout: int = 1800) -> dict:
        return post(self.ip, self.port, path, payload, timeout)
