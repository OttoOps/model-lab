#!/usr/bin/env bash
# usage: [PROFILE=serve-262k] measure.sh <session-dir> <a: model[:drafter]> <b: model[:drafter]> [band.json]
set -uo pipefail
S=$(realpath -m "$1"); A=$2; B=$3; BAND=${4:-}
PROFILE=${PROFILE:-serve-262k}
PAIRS=${PAIRS:-4}
BENCH_PAIRS=${BENCH_PAIRS:-2}
NEED=${GPU_NEED:-26000}
WAIT=${GPU_WAIT:-86400}
REPO=$(cd "$(dirname "$0")/../../../.." && pwd)
PY=${PY:-$REPO/.venv/bin/python}
cd "$REPO"

[ -z "$BAND" ] || [ -f "$BAND" ] || { echo "FAILED no band at $BAND"; exit 1; }
[ -z "$BAND" ] || "$PY" -c 'import json, sys; r = json.load(open(sys.argv[1])).get("rows"); sys.exit(not (isinstance(r, list) and r))' "$BAND" \
  || { echo "FAILED band $BAND has no rows"; exit 1; }

wait_quiet() {
  "$PY" -m model_lab.weights_lab.speedrun quiet --timeout "${QUIET_TIMEOUT:-3600}"
}

"$PY" -m model_lab.weights_lab.speedrun init --session "$S" --a "$A" --b "$B" --profile "$PROFILE" \
  || { echo FAILED init; exit 1; }

fail=0
run_pair() {
  local cmd=$1 prefix=$2 i=$3 rc
  "$PY" -m model_lab.weights_lab.speedrun done --session "$S" --kind "$prefix" --index "$i" && return 0
  for attempt in $(seq 1 "${RETRIES:-3}"); do
    wait_quiet
    gpu-policy run --need "$NEED" --wait="$WAIT" -- "$PY" -m model_lab.weights_lab.speedrun "$cmd" --session "$S" --index "$i"
    rc=$?
    [ "$rc" -eq 0 ] && return 0
    [ "$rc" -eq 3 ] || { echo "PAIR_FAILED $prefix $i rc=$rc"; return 1; }
    echo "PAIR_CONTENDED $prefix $i attempt $attempt"
  done
  echo "PAIR_FAILED $prefix $i contended ${RETRIES:-3} times"
  return 1
}

for i in $(seq 0 $((PAIRS - 1))); do
  run_pair pair server "$i" || { fail=1; break; }
done
if [ "$fail" -eq 0 ]; then
  for i in $(seq 0 $((BENCH_PAIRS - 1))); do
    run_pair bench-pair bench "$i" || { fail=1; break; }
  done
fi

if [ -n "$BAND" ]; then
  "$PY" -m model_lab.weights_lab.band compare "$S" --band "$BAND" || fail=1
else
  "$PY" -m model_lab.weights_lab.band build "$S" --out "$S" || fail=1
fi
[ "$fail" -eq 0 ] && { echo DONE; exit 0; }
echo FAILED
exit 1
