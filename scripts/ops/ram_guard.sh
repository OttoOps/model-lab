#!/usr/bin/env bash
# Preemptive HOST-RAM killer for unattended evals on the 31GiB WSL2 box.
#
# WHY: the eval execs untrusted model-generated REPL code in-process; a runaway
# allocation can exhaust system RAM, and the kernel's GLOBAL OOM-killer then tears
# down the entire WSL2 VM (incident 2026-06-29: a worker hit ~27.6GB, crashed the
# box). This guard watches MemAvailable and, before the kernel acts, SIGKILLs the
# largest-RSS eval process BY PID (never pkill-by-name). It is the BACKSTOP; the
# primary control is the per-worker RLIMIT_AS cap (PREHEND_WORKER_MEM_CAP_GB in
# benchmark.py _worker_entry). Distinct from scripts/ops/vram_guard.sh (that guards GPU
# VRAM for training; this guards host RAM for evals).
#
# Usage: scripts/ops/ram_guard.sh [floor_mib] [consec] [poll_s] [pattern]
#   floor_mib : kill if MemAvailable < this (default 3500)
#   consec    : consecutive sub-floor polls before acting (default 2)
#   poll_s    : seconds between polls (default 5 - the climb can be fast)
#   pattern   : egrep of cmdline to target (default the eval driver/workers)
# Log to a PERSISTENT path (NOT /tmp - wiped on WSL restart, which destroyed the
# forensics last time): pass via > /srv/src/model-lab/runs/logs/ram-guard.log
set -uo pipefail
FLOOR="${1:-3500}"
CONSEC="${2:-2}"
POLL="${3:-5}"
PATTERN="${4:-corpus_niah_ab|benchmark\.py|run_one_task|prehend}"
total=$(awk '/MemTotal/{print int($2/1024)}' /proc/meminfo)
echo "[ram-guard] start floor=${FLOOR}MiB consec=$CONSEC poll=${POLL}s MemTotal=${total}MiB pattern=/$PATTERN/"
count=0
while true; do
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "${avail:-999999}" -lt "$FLOOR" ]; then
    count=$((count + 1))
    echo "[ram-guard] $(date '+%H:%M:%S') LOW MemAvailable=${avail}MiB < ${FLOOR} ($count/$CONSEC)"
    if [ "$count" -ge "$CONSEC" ]; then
      # Largest-RSS process matching the eval pattern. ps rss is in KiB.
      read -r pid rss cmd < <(ps -eo pid,rss,args --sort=-rss 2>/dev/null \
        | grep -E "$PATTERN" | grep -v grep | grep -v ram_guard | head -1)
      if [ -n "${pid:-}" ]; then
        echo "[ram-guard] KILLING eval pid=$pid rss=$((rss/1024))MiB at MemAvailable=${avail}MiB :: ${cmd:0:90}"
        kill -KILL "$pid" 2>/dev/null && echo "[ram-guard] killed $pid" || echo "[ram-guard] kill $pid failed"
      else
        echo "[ram-guard] WARN low memory but no eval-pattern process found (not killing system procs)"
      fi
      count=0
    fi
  else
    [ "$count" -gt 0 ] && echo "[ram-guard] $(date '+%H:%M:%S') recovered MemAvailable=${avail}MiB"
    count=0
  fi
  sleep "$POLL"
done
