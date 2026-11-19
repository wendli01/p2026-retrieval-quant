"""One throwaway llama.cpp server container per arm, with the safety rules every run of the paper used.

  image      ghcr.io/ggml-org/llama.cpp:full-cuda-b9246 (all llama.cpp arms), or the local build of b9246 + upstream
             PR #27715 for the Qwen3-Embedding arms from E39 on (docker/llama.cpp/, tag nfr-llamacpp:b9246-pr27715)
  name       nfr-exp-r2-<tag> (the watchdog matches this prefix; any stale container of the same name is removed first)
  start rule refuse to start when the GPU already holds more than VRAM_LIMIT_MIB - need_mib (30,500 MiB in total)
  watchdog   tools/watchdog.sh on this container's name: kills it above cap_mib of its own VRAM or above
             TOTAL_MAX_MIB on the whole card; started before the container, stopped by PID afterwards
  monitor    optional `nvidia-smi pmon` logger and a 0.5 s sampler of the container's VRAM; stopped by PID
  limits     --memory 20g for the container; host-side clients use at most 4 CPU threads where they parallelise
  GPU lock   not taken here: run the whole command under tools/with_gpu.sh (one slot per arm)

The server argv is the one recorded in the arms' argv records (configs/models.yaml `run.argv`); `-m /m/<gguf>` comes
first, an adapter is inserted as `--lora /m/<file>` either right after `-m` (E49/E70 position) or at the end of the
flags (E39-E45/E51 position: the position does not change the numbers, both are recorded for exactness).

usage:
    with Server("q06-f16", gguf="models/gguf/Qwen3-Reranker-0.6B-F16.gguf", argv=[...], need_mib=6000) as srv:
        body = srv.post("/v1/rerank", {...})
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
IMAGES = {
    "b9246": "ghcr.io/ggml-org/llama.cpp:full-cuda-b9246",
    "b9246-pr27715": "nfr-llamacpp:b9246-pr27715",   # built by docker/llama.cpp/build.sh (E19)
}
PREFIX = "nfr-exp-r2"
VRAM_LIMIT_MIB = int(os.environ.get("VRAM_LIMIT_MIB", "30500"))   # used + need must stay below this at start
TOTAL_MAX_MIB = int(os.environ.get("TOTAL_MAX_MIB", "31450"))     # watchdog: kill when the whole card exceeds this
MEMORY = os.environ.get("CONTAINER_MEMORY", "20g")
PORT = 8090


def sh(cmd: list[str] | str) -> str:
    """stdout of a command (list argv, or a shell string)."""
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True)
    return r.stdout


def gpu_used_mib() -> int:
    """Memory in use on GPU 0 (MiB); raises if nvidia-smi gives no number (do not start blind)."""
    v = sh(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]).split()
    if not v or not v[0].isdigit():
        raise RuntimeError(f"nvidia-smi unusable: {v[:3]}")
    return int(v[0])


def container_mib(name: str) -> int:
    """VRAM (MiB) held by the processes of container `name`."""
    pids = {l.strip() for l in sh(["docker", "top", name, "-eo", "pid"]).splitlines()[1:] if l.strip()}
    tot = 0
    for l in sh(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).splitlines():
        p, _, m = l.partition(",")
        if p.strip() in pids and m.strip().isdigit():
            tot += int(m)
    return tot


def post(ip: str, port: int, path: str, payload: dict, timeout: int = 1800) -> dict:
    """POST JSON to http://ip:port/path, return the decoded reply."""
    req = urllib.request.Request(f"http://{ip}:{port}{path}", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


class Monitor:
    """Peak VRAM of one container and of the card (0.5 s), plus an optional `nvidia-smi pmon` log; stop() ends both
    (the pmon process by its PID)."""

    def __init__(self, name: str, pmon_log: Path | None = None):
        self.name, self.peak, self.total_peak = name, 0, 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._pmon = self._pf = None
        if pmon_log:
            pmon_log.parent.mkdir(parents=True, exist_ok=True)
            self._pf = open(pmon_log, "w")
            self._pmon = subprocess.Popen(["nvidia-smi", "pmon", "-s", "um", "-d", "1", "-o", "T"], stdout=self._pf,
                                          stderr=subprocess.STDOUT)
        self._t.start()

    def _run(self):
        while not self._stop.wait(0.5):
            try:
                self.peak = max(self.peak, container_mib(self.name))
                self.total_peak = max(self.total_peak, gpu_used_mib())
            except Exception:  # noqa: BLE001  (sampling only)
                pass

    def stop(self):
        self._stop.set()
        self._t.join()
        if self._pmon:
            self._pmon.terminate()
            try:
                self._pmon.wait(10)
            except subprocess.TimeoutExpired:
                self._pmon.kill()
            self._pf.close()


class Server:
    """Context manager for one llama.cpp server container (see the module docstring for the rules).

    gguf      path of the GGUF file (its directory is mounted read-only at /m)
    argv      server flags after `-m` (list or string), e.g. "-c 8192 -b 3072 -ub 3072 -fa on -ngl 99 --reranking ..."
    lora      optional adapter GGUF (same directory as `gguf`, or its own read-only mount /a)
    lora_pos  "after_m" (E49 ll49 / E70 rz70) or "end" (E39-E45, E51)
    need_mib  expected peak VRAM of this arm (start rule); cap_mib: watchdog cap for this container
    gpu       False runs the same image on the CPU (no --gpus; used for CPU cross-checks)
    """

    def __init__(self, tag: str, gguf: str | Path, argv, image: str = "b9246", lora: str | Path | None = None,
                 lora_pos: str = "after_m", need_mib: int = 0, cap_mib: int = 9800, port: int = PORT,
                 log_dir: Path | None = None, pmon: bool = True, gpu: bool = True, cpus: int | None = None):
        self.name = f"{PREFIX}-{re.sub(r'[^a-zA-Z0-9_.-]', '-', tag)}"
        self.gguf, self.lora = Path(gguf).resolve(), (Path(lora).resolve() if lora else None)
        self.argv = shlex.split(argv) if isinstance(argv, str) else list(argv)
        self.image = IMAGES.get(image, image)
        self.lora_pos, self.need, self.cap, self.port = lora_pos, need_mib, cap_mib, port
        self.log_dir = Path(log_dir) if log_dir else REPO / "logs/run"
        self.pmon, self.gpu, self.cpus = pmon, gpu, cpus
        self.ip = None
        self.record: dict = {}

    # ------------------------------------------------------------------ argv
    def docker_argv(self) -> list[str]:
        mounts = ["-v", f"{self.gguf.parent}:/m:ro"]
        lora_arg = []
        if self.lora:
            if self.lora.parent == self.gguf.parent:
                lora_arg = ["--lora", f"/m/{self.lora.name}"]
            else:
                mounts += ["-v", f"{self.lora.parent}:/a:ro"]
                lora_arg = ["--lora", f"/a/{self.lora.name}"]
        server = ["-m", f"/m/{self.gguf.name}"]
        if self.lora_pos == "after_m":
            server += lora_arg + self.argv
        else:
            server += self.argv + lora_arg
        dev = ["--gpus", "all"] if self.gpu else ["-e", "CUDA_VISIBLE_DEVICES="]
        cpu = ["--cpus", str(self.cpus)] if self.cpus else []
        return ["docker", "run", "-d", "--name", self.name, *dev, "--memory", MEMORY, *cpu, *mounts, self.image,
                "--server", *server, "--host", "0.0.0.0", "--port", str(self.port)]

    # ------------------------------------------------------------------ lifecycle
    def __enter__(self) -> "Server":
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        self.wd = self.mon = None
        if self.gpu:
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
        cmd = self.docker_argv()
        self.record.update(argv=cmd, image=self.image, gguf=self.gguf.name, lora=self.lora.name if self.lora else None)
        t0 = time.time()
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            self.ip = sh(["docker", "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                          self.name]).strip()
            for _ in range(1800):
                try:
                    urllib.request.urlopen(f"http://{self.ip}:{self.port}/health", timeout=2)
                    break
                except Exception:  # noqa: BLE001
                    if sh(["docker", "inspect", "-f", "{{.State.Running}}", self.name]).strip() != "true":
                        raise RuntimeError(f"{self.name} died during boot:\n{self.logs()[-3000:]}")
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"{self.name} not healthy after 900 s")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        self.record["boot_s"] = time.time() - t0
        if self.gpu:
            self.mon = Monitor(self.name, self.log_dir / f"{self.name}.pmon" if self.pmon else None)
        return self

    def logs(self) -> str:
        r = subprocess.run(["docker", "logs", self.name], capture_output=True, text=True)
        return r.stdout + r.stderr

    def __exit__(self, *exc):
        try:
            log = self.logs()
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / f"{self.name}.server.log").write_text(log[-400000:])
            self.record.update(parse_log(log))
        finally:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            if self.mon:
                self.mon.stop()
                self.record.update(vram_peak_mib=self.mon.peak, gpu_total_peak_mib=self.mon.total_peak)
            if self.wd:
                self.wd.terminate()
                self.wd.wait()
                self._wdlog.close()
        return False

    def post(self, path: str, payload: dict, timeout: int = 1800) -> dict:
        return post(self.ip, self.port, path, payload, timeout)


def parse_log(log: str) -> dict:
    """Buffer sizes and context facts from a llama.cpp server log (as the experiments recorded them)."""
    g = lambda pat, f=float: (lambda m: f(m.group(1)) if m else None)(re.search(pat, log))  # noqa: E731
    return {"weights_mib": g(r"CUDA0 model buffer size =\s*([\d.]+)"),
            "kv_mib": g(r"CUDA0 KV buffer size =\s*([\d.]+)"),
            "compute_mib": g(r"CUDA0 compute buffer size =\s*([\d.]+)"),
            "n_ctx": g(r"llama_context: n_ctx\s*=\s*(\d+)", int),
            "n_seq_max": g(r"n_seq_max\s*=\s*(\d+)", int),
            "file_type": (lambda m: m.group(1).strip() if m else None)(re.search(r"file type\s*=\s*(.+)", log))}
