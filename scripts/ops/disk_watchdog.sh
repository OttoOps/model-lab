#!/usr/bin/env bash
# Disk space watchdog - logs free space every 60s, warns at threshold.
# Usage: scripts/ops/disk_watchdog.sh start [threshold_gb]
#        scripts/ops/disk_watchdog.sh stop
#        scripts/ops/disk_watchdog.sh status

LOGFILE="logs/disk_watchdog.log"
PIDFILE="/tmp/disk_watchdog.pid"
THRESHOLD_GB="${2:-20}"
WATCH_PATH="${DISK_WATCH_PATH:-$(cd "$(dirname "$0")/../.." && pwd)/.models}"
mkdir -p "$WATCH_PATH" || { echo "[disk-watchdog] cannot use $WATCH_PATH" >&2; exit 1; }

case "${1:-status}" in
  start)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "[disk-watchdog] already running (PID $(cat "$PIDFILE"))"
      exit 0
    fi
    mkdir -p "$(dirname "$LOGFILE")"
    (
      echo "[disk-watchdog] started at $(date -Iseconds), threshold=${THRESHOLD_GB}GB"
      while true; do
        avail_kb=$(df --output=avail "$WATCH_PATH" | tail -1 | tr -d ' ')
        avail_gb=$((avail_kb / 1048576))
        used_kb=$(df --output=used "$WATCH_PATH" | tail -1 | tr -d ' ')
        used_gb=$((used_kb / 1048576))
        total_kb=$(df --output=size "$WATCH_PATH" | tail -1 | tr -d ' ')
        total_gb=$((total_kb / 1048576))
        pct=$((used_kb * 100 / total_kb))
        models_gb=$(du -s "$WATCH_PATH" 2>/dev/null | cut -f1)
        models_gb=$((models_gb / 1048576))
        ts=$(date +%H:%M:%S)
        if [ "$avail_gb" -lt "$THRESHOLD_GB" ]; then
          echo "[$ts] WARNING: ${avail_gb}GB free (threshold ${THRESHOLD_GB}GB) | .models=${models_gb}GB | disk ${used_gb}/${total_gb}GB (${pct}%)"
        else
          echo "[$ts] ${avail_gb}GB free | .models=${models_gb}GB | disk ${used_gb}/${total_gb}GB (${pct}%)"
        fi
        sleep 60
      done
    ) >> "$LOGFILE" 2>&1 &
    echo $! > "$PIDFILE"
    echo "[disk-watchdog] started PID $! -> $LOGFILE (threshold ${THRESHOLD_GB}GB)"
    ;;
  stop)
    if [ -f "$PIDFILE" ]; then
      pid=$(cat "$PIDFILE")
      if kill -0 "$pid" 2>/dev/null; then
        kill "$pid"
        echo "[disk-watchdog] stopped PID $pid"
      else
        echo "[disk-watchdog] PID $pid already dead"
      fi
      rm -f "$PIDFILE"
    else
      echo "[disk-watchdog] not running"
    fi
    ;;
  status)
    if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
      echo "[disk-watchdog] running (PID $(cat "$PIDFILE"))"
      tail -3 "$LOGFILE" 2>/dev/null
    else
      echo "[disk-watchdog] not running"
    fi
    ;;
esac
