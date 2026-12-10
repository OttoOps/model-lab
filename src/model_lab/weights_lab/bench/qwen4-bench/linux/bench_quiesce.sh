#!/usr/bin/env bash
# bench_quiesce.sh: cleanly pause competing C/C++/CUDA builds during short GPU benchmark windows,
# with fail-safe thawing on normal exit, signals, OR SIGKILL (via detached watchdog).
#
# Usage:
#   bench_quiesce.sh run [--max-secs=300] -- CMD...
#   bench_quiesce.sh thaw [TOKEN]                      # manual or watchdog thaw
#   bench_quiesce.sh status
set -euo pipefail

RT_DIR="${XDG_RUNTIME_DIR:-/tmp/qwen4-quiesce-$(id -u)}/qwen4-quiesce"
STATE_UNITS="$RT_DIR/frozen.units"
STATE_PIDS="$RT_DIR/stopped.pids"
STATE_TOKEN="$RT_DIR/holder.token"
LOCK="$RT_DIR/quiesce.lock"
mkdir -p "$RT_DIR"

discover_build_units() {
  # Always include cc-build.slice if active
  if [ "$(systemctl --user is-active cc-build.slice 2>/dev/null || true)" = "active" ]; then
    echo "cc-build.slice"
  fi
  # Also include any running transient user services whose ExecStart runs cmake/ninja/make/nvcc builds
  local u exec_line slice
  while read -r u _; do
    [ -n "$u" ] || continue
    case "$u" in
      *build*.service)
        slice=$(systemctl --user show "$u" -p Slice --value 2>/dev/null || true)
        [ "$slice" = "cc-build.slice" ] && continue  # already covered by freezing cc-build.slice
        exec_line=$(systemctl --user show "$u" -p ExecStart --value 2>/dev/null || true)
        if printf '%s' "$exec_line" | grep -qE 'cmake|ninja|nvcc|cc-build|make'; then
          echo "$u"
        fi
        ;;
    esac
  done < <(systemctl --user list-units --type=service --state=running --no-pager --plain --no-legend 2>/dev/null || true)
}

discover_loose_build_pids() {
  # Find any C/C++/CUDA compiler/ninja processes owned by current user NOT already frozen and NOT in cargo-lane.slice
  local pid comm state cg
  while read -r pid comm state; do
    [ -n "$pid" ] || continue
    case "$state" in T*) continue ;; esac
    case "$comm" in
      ninja|cmake|nvcc|cicc|ptxas|cudafe++|cc1plus|cc1|ccache)
        cg=$(awk -F: '$1=="0"{print $3}' "/proc/$pid/cgroup" 2>/dev/null || true)
        case "$cg" in *cargo-lane.slice*) continue ;; esac
        if [ -n "$cg" ] && [ -r "/sys/fs/cgroup${cg}/cgroup.events" ]; then
          grep -q '^frozen 1$' "/sys/fs/cgroup${cg}/cgroup.events" 2>/dev/null && continue
        fi
        echo "$pid"
        ;;
    esac
  done < <(ps -u "$(id -u)" -o pid=,comm=,stat= 2>/dev/null || true)
}

do_thaw() {
  local want_token="${1:-}"
  if [ -n "$want_token" ] && [ -f "$STATE_TOKEN" ]; then
    local cur_token
    cur_token=$(cat "$STATE_TOKEN" 2>/dev/null || true)
    [ "$cur_token" = "$want_token" ] || return 0
  fi
  if [ -f "$STATE_UNITS" ]; then
    while read -r u; do
      [ -n "$u" ] || continue
      systemctl --user thaw "$u" 2>/dev/null || true
    done < "$STATE_UNITS"
    rm -f "$STATE_UNITS"
  fi
  if [ -f "$STATE_PIDS" ]; then
    while read -r p; do
      [ -n "$p" ] || continue
      kill -CONT "$p" 2>/dev/null || true
    done < "$STATE_PIDS"
    rm -f "$STATE_PIDS"
  fi
  rm -f "$STATE_TOKEN"
}

cmd="${1:-status}"
[ $# -gt 0 ] && shift

case "$cmd" in
  thaw)
    do_thaw "${1:-}"
    echo "[quiesce] thawed"
    ;;
  status)
    echo "cc-build.slice: active=$(systemctl --user is-active cc-build.slice 2>/dev/null || echo inactive) freezer=$(systemctl --user show cc-build.slice -p FreezerState --value 2>/dev/null || echo n/a)"
    [ -f "$STATE_UNITS" ] && echo "frozen units: $(tr '\n' ' ' < "$STATE_UNITS")" || echo "frozen units: none"
    [ -f "$STATE_PIDS" ] && echo "stopped pids: $(tr '\n' ' ' < "$STATE_PIDS")" || echo "stopped pids: none"
    ;;
  run)
    MAX_SECS=300
    while [ $# -gt 0 ]; do
      case "$1" in
        --max-secs=*) MAX_SECS="${1#*=}"; shift ;;
        --max-secs)   MAX_SECS="${2:?}"; shift 2 ;;
        --)           shift; break ;;
        *)            break ;;
      esac
    done
    [ $# -gt 0 ] || { echo "usage: bench_quiesce.sh run [--max-secs=300] -- CMD..." >&2; exit 64; }

    exec 8>>"$LOCK"
    flock 8

    # Thaw any leftover state from a dead prior holder
    do_thaw

    TOKEN="$$-$(date +%s%N)"
    printf '%s\n' "$TOKEN" > "$STATE_TOKEN"

    mapfile -t UNITS < <(discover_build_units)
    : > "$STATE_UNITS"
    for u in "${UNITS[@]+"${UNITS[@]}"}"; do
      [ -n "$u" ] || continue
      if systemctl --user freeze "$u" 2>/dev/null; then
        echo "$u" >> "$STATE_UNITS"
      fi
    done

    # Brief settle so kernel marks frozen cgroups, then catch any loose builds outside systemd units
    sleep 0.05
    mapfile -t PIDS < <(discover_loose_build_pids)
    : > "$STATE_PIDS"
    for p in "${PIDS[@]+"${PIDS[@]}"}"; do
      [ -n "$p" ] || continue
      if kill -STOP "$p" 2>/dev/null; then
        echo "$p" >> "$STATE_PIDS"
      fi
    done

    HOLDER_PID=$$
    WD_UNIT="qwen4-quiesce-wd-${HOLDER_PID}"
    SELF="$(readlink -f "$0")"
    # Independent fail-safe watchdog: survives SIGKILL of holder and guarantees thaw
    systemd-run --user --quiet --unit="$WD_UNIT" -- bash -c "
      deadline=\$(( \$(date +%s) + ${MAX_SECS} ))
      while kill -0 ${HOLDER_PID} 2>/dev/null; do
        [ \$(date +%s) -ge \$deadline ] && break
        sleep 0.5
      done
      $(printf '%q' "$SELF") thaw $(printf '%q' "$TOKEN") >/dev/null 2>&1 || true
    " 2>/dev/null || true

    cleanup() {
      do_thaw "$TOKEN"
      systemctl --user stop "${WD_UNIT}.service" 2>/dev/null || true
    }
    trap cleanup EXIT INT TERM

    rc=0
    "$@" 8>&- || rc=$?
    exit "$rc"
    ;;
  *)
    echo "usage: bench_quiesce.sh {run [--max-secs=300] -- CMD... | thaw [TOKEN] | status}" >&2
    exit 64
    ;;
esac
