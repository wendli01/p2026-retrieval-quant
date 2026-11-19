#!/usr/bin/env bash
# Run one GPU arm while holding one of this repo's GPU slots. The command must block until its container has
# exited and been removed (no `docker run -d` that returns early).
# Slots (user decision 2026-11-13): at most 2 of this study's arms at once, a 3rd only while the GPU is not busy
# (mean utilisation over a 30 s sample < 95%). Slot 1 is the old repo-wide lock file (.gpu.lock), so callers of the
# previous single-lock version still queue on it. While the file .gpu.slot3_open exists, slot 3 is taken without the
# utilisation check (user decision 2026-11-17 08:50: third lane open; remove the file to restore the check). Each experiment's own start rule (VRAM) and watchdog still apply.
# usage: [GPU_LOCK_DIR=dir] tools/with_gpu.sh <command...>
set -euo pipefail
R="${GPU_LOCK_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"   # lock files live here (share them with any other user of the card)
UTIL_MAX=${GPU_UTIL_MAX:-95}
busy() {  # 0 (true) if mean GPU utilisation over 15 samples (2 s apart) is >= UTIL_MAX or unreadable
  local s=0 n=0 u
  for _ in $(seq 15); do
    u=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    [[ "$u" =~ ^[0-9]+$ ]] || return 0
    s=$((s + u)); n=$((n + 1)); sleep 2
  done
  [ $((s / n)) -ge "$UTIL_MAX" ]
}
echo "[with_gpu] waiting for a GPU slot ($(date +%T))" >&2
while :; do
  exec 9>"$R/.gpu.lock";  if flock -n 9; then slot=1; break; fi; exec 9>&-
  exec 9>"$R/.gpu.lock2"; if flock -n 9; then slot=2; break; fi; exec 9>&-
  exec 9>"$R/.gpu.lock3"
  if flock -n 9; then
    if [ -e "$R/.gpu.slot3_open" ] || ! busy; then slot=3; break; fi
    flock -u 9
  fi
  exec 9>&-
  sleep 20
done
echo "[with_gpu] acquired slot $slot ($(date +%T)); GPU used: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" >&2
"$@"
