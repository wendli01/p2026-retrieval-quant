#!/bin/bash
# Kill-watchdog for the throwaway GPU containers of this repository (copied from the experiments' watchdog.sh; the
# container prefix and limits are parameters). Kills a container whose name starts with NAME_PREFIX if
#  (a) its processes hold more than CAP_MIB of VRAM, or
#  (b) the GPU as a whole holds more than TOTAL_MAX_MIB (protects other processes sharing the card).
# Started and stopped (by PID) by src/llamacpp.py and src/vllm.py; one watchdog per server.
# usage: NAME_PREFIX=nfr-exp-r2-x CAP_MIB=9800 TOTAL_MAX_MIB=31450 tools/watchdog.sh
NAME_PREFIX=${NAME_PREFIX:-nfr-exp-r2}
CAP_MIB=${CAP_MIB:-9800}
TOTAL_MAX_MIB=${TOTAL_MAX_MIB:-31450}
while true; do
  for name in $(docker ps --format '{{.Names}}' | grep "^${NAME_PREFIX}"); do
    pids=$(docker top $name -eo pid 2>/dev/null | tail -n +2 | tr -d ' ')
    [ -z "$pids" ] && continue
    used=0
    while IFS=, read -r p m; do
      p=$(echo $p | tr -d ' '); m=$(echo $m | tr -d ' ')
      if echo "$pids" | grep -qx "$p"; then used=$((used + m)); fi
    done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
    total=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if [ "$used" -gt "$CAP_MIB" ] || [ "$total" -gt "$TOTAL_MAX_MIB" ]; then
      echo "$(date +%T) KILL $name container=${used} MiB gpu_total=${total} MiB"
      docker kill $name >/dev/null 2>&1
    fi
  done
  sleep 0.5
done
