#!/usr/bin/env bash
# Convenience launcher for Trajectory Studio (src/model_lab/studio).
#
# Runs the studio in the FOREGROUND with the project venv from any cwd (Ctrl-C stops it;
# no background server with write endpoints lingers). If the target port already serves
# a studio, prints that URL and exits 0 instead of failing the bind; a busy port that is
# NOT a studio is an error, not a silent takeover.
#
#   scripts/ops/trajectory-studio.sh                       # root=trajectories, port 8765
#   scripts/ops/trajectory-studio.sh --root trajectories/sft --port 9000
#
# All arguments pass through to `python -m model_lab.studio` unchanged.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"

PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || { echo "error: $PY not found; create the venv first (see .github/CONTRIBUTING.md)" >&2; exit 1; }

port=8765
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --port) port="${args[$((i + 1))]:?--port needs a value}" ;;
    --port=*) port="${args[$i]#--port=}" ;;
  esac
done

if page=$(curl -sf --max-time 2 "http://127.0.0.1:${port}/" 2>/dev/null); then
  if grep -q "Trajectory Studio" <<<"$page"; then
    echo "already running: http://127.0.0.1:${port}/"
    exit 0
  fi
  echo "error: port ${port} is in use by something that is not Trajectory Studio" >&2
  exit 1
fi

exec "$PY" -m model_lab.studio "$@"
