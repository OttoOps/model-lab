#!/usr/bin/env bash
# Preemptive VRAM killer for unattended GPU jobs on the 32GB 5090 under WSL2/WDDM.
#
# WHY: when VRAM is exhausted, WDDM spills to host and the spill segfaults the NVIDIA
# driver, taking the whole box down (see memory project_kto-training-oom-...). A clean
# OOM-kill of the offending process is FAR preferable. This guard polls VRAM and, if it
# stays above THRESH for CONSEC polls, SIGKILLs the single largest GPU compute process
# BY PID (never pkill-by-name). It is a backstop, not the primary control
# (that is vLLM --gpu-memory-utilization / training --mem-fraction).
#
# Usage: scripts/ops/vram_guard.sh [thresh_mib] [consec] [poll_s]  (defaults 31000 3 10)
#        nohup scripts/ops/vram_guard.sh > /tmp/vram-guard.log 2>&1 &
set -uo pipefail
THRESH="${1:-31000}"     # 32607 total; trip well before exhaustion
CONSEC="${2:-3}"
POLL="${3:-10}"
LOG_PREFIX="[vram-guard]"
echo "$LOG_PREFIX start thresh=${THRESH}MiB consec=$CONSEC poll=${POLL}s total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)MiB"
count=0
while true; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
  [ -z "$used" ] && { echo "$LOG_PREFIX WARN nvidia-smi gave no reading"; sleep "$POLL"; continue; }
  if [ "$used" -gt "$THRESH" ]; then
    count=$((count + 1))
    echo "$LOG_PREFIX $(date '+%H:%M:%S') DANGER used=${used}MiB > ${THRESH} ($count/$CONSEC)"
    if [ "$count" -ge "$CONSEC" ]; then
      # Largest GPU compute app by used_memory -> its PID. PID-precise SIGKILL.
      read -r pid pmem < <(nvidia-smi --query-compute-apps=pid,used_memory \
        --format=csv,noheader,nounits 2>/dev/null | sort -t, -k2 -n | tail -1 | tr ',' ' ')
      if [ -n "${pid:-}" ]; then
        echo "$LOG_PREFIX KILLING largest GPU pid=$pid (${pmem}MiB) at used=${used}MiB"
        kill -KILL "$pid" 2>/dev/null && echo "$LOG_PREFIX killed $pid" || echo "$LOG_PREFIX kill $pid failed"
      else
        echo "$LOG_PREFIX WARN over threshold but no compute-app PID found"
      fi
      count=0
    fi
  else
    [ "$count" -gt 0 ] && echo "$LOG_PREFIX $(date '+%H:%M:%S') recovered used=${used}MiB"
    count=0
  fi
  sleep "$POLL"
done
