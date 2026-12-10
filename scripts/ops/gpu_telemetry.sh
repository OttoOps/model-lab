#!/usr/bin/env bash
# GPU telemetry sampler for training runs.
#
# WHY: nvidia-smi (and DCGM) CANNOT see the WSL2 sysmem SPILL - memory.used caps at total and looks
# fine. The spill's fingerprint is power.draw COLLAPSING (observed 2026-06-02: ~450W -> ~160W) and
# utilization dropping WHILE memory.used is pinned at total and temp stays low (a starved GPU
# stalling on PCIe page migration, not a busy one). So WATCH POWER + UTIL, not just VRAM.
#
# Implementation: a single `nvidia-smi --loop` process (NOT a background shell loop), PID-tracked,
# so it obeys the project process-management rule (track PIDs; kill before new jobs).
#
#   scripts/ops/gpu_telemetry.sh start [csv_path]   # begin sampling (every 2s) to a CSV
#   scripts/ops/gpu_telemetry.sh stop               # stop the sampler
#   scripts/ops/gpu_telemetry.sh watch              # live tail of power/util/mem from the active CSV
#
# Typical use, wrapping a training run:
#   scripts/ops/gpu_telemetry.sh start
#   LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 .venv/bin/python -m model_lab.gemma4_moe_fused.train_sft ... &
#   ... watch power stay high; if it collapses while mem is pinned, that's the spill ...
#   scripts/ops/gpu_telemetry.sh stop

set -euo pipefail

DIR="$(cd "$(dirname "$0")/../.." && pwd)/logs"
PIDF="$DIR/gpu_telemetry.pid"
CURF="$DIR/gpu_telemetry.current"   # path of the CSV the active sampler is writing
FIELDS="timestamp,power.draw,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.sm,clocks.mem,pstate"
HEADER="timestamp,power_W,temp_C,util_gpu_pct,util_mem_pct,mem_used_MiB,mem_total_MiB,clk_sm_MHz,clk_mem_MHz,pstate"

cmd="${1:-}"
case "$cmd" in
  start)
    mkdir -p "$DIR"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      echo "already running (PID $(cat "$PIDF") -> $(cat "$CURF" 2>/dev/null))"; exit 0
    fi
    csv="${2:-$DIR/gpu_telemetry-$(date +%Y%m%d-%H%M%S).csv}"
    echo "$HEADER" > "$csv"
    # single nvidia-smi loop process every 2s; noheader so each line is one clean sample
    nohup nvidia-smi --query-gpu="$FIELDS" --format=csv,noheader,nounits -l 2 >> "$csv" 2>&1 &
    echo $! > "$PIDF"; echo "$csv" > "$CURF"
    echo "telemetry PID $(cat "$PIDF") -> $csv  (sampling every 2s; watch power_W + util, not just VRAM)"
    # every GPU job gets the disk watchdog too - checkpoint-heavy runs fill the disk silently
    bash "$(dirname "$0")/disk_watchdog.sh" start 2>/dev/null || true
    ;;
  stop)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
      kill "$(cat "$PIDF")" 2>/dev/null || true
      echo "stopped PID $(cat "$PIDF") ($(cat "$CURF" 2>/dev/null))"
      rm -f "$PIDF"
    else
      echo "not running"; rm -f "$PIDF"
    fi
    ;;
  watch)
    csv="$(cat "$CURF" 2>/dev/null || true)"
    [ -n "$csv" ] && [ -f "$csv" ] || { echo "no active telemetry CSV (run 'start' first)"; exit 1; }
    echo "tailing $csv  (Ctrl-C to stop watching; sampler keeps running)"
    tail -n 5 -f "$csv"
    ;;
  *)
    echo "usage: $0 start [csv_path] | stop | watch"; exit 1
    ;;
esac
