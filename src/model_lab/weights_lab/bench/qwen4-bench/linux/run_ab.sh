#!/usr/bin/env bash
# usage: run_ab.sh <name> <envA> <envB>  (four pair-atomic pairs, order AB BA AB BA)
set -uo pipefail
export QB=${QB:-$HOME/qwen4-bench}
export PATH="/usr/local/cuda-13.2/bin:$PATH"
cd "$QB"
N=$1; A=$2; B=$3
E='LLAMA_SPEC_EARLY=1 OT_EXTRA=^token_embd\.weight$=CUDA0'
WAIT_S=${GPU_WAIT:-3600}
rm -f "$QB/linux/$N.result" "$QB/linux/$N.summary"

{
  for sfx in "" "r" "s" "t"; do
    tA="${N}0${sfx}"
    tB="${N}1${sfx}"
    first="${tA}=$A $E"; second="${tB}=$B $E"
    case "$sfx" in r|t) first="${tB}=$B $E"; second="${tA}=$A $E" ;; esac
    # Hold the GPU lane across the (A, B) pair so no sibling job splits A from B,
    # while releasing the lane between pairs for fair multiplexing across threads.
    gpu-policy run --need 26000 --wait="$WAIT_S" -- \
      env BENCH="$QB/hc/bench2.sh" bash "$QB/opt/sweep.sh" "$first" "$second" \
      || echo "PAIR_FAILED ${tA}/${tB}"
  done
} > "$QB/linux/$N.log" 2>&1

for t in "${N}0" "${N}1" "${N}0r" "${N}1r" "${N}0s" "${N}1s" "${N}0t" "${N}1t"; do
  echo "$t $(grep -E '^(short_code_g|short_math_g|smoke_budget_s|long_76k_g)' "opt/bench_$t.out" 2>/dev/null | awk '{printf "%s ", $4}') mlen $(grep -E '^(short_code_g|short_math_g|smoke_budget_s|long_76k_g)' "opt/bench_$t.out" 2>/dev/null | awk '{printf "%s ", $5}') $(grep -E '^(short_code_g|short_math_g|smoke_budget_s|long_76k_g)' "opt/bench_$t.out" 2>/dev/null | awk '{print $7}' | tr '\n' ' ') drop=$(grep -c 'gated decode dropped' "hc/hc_$t.log" 2>/dev/null || echo 0)"
done > "$QB/linux/$N.result"
echo DONE >> "$QB/linux/$N.result"

# Companion statistical summary (pair-by-pair delta + hash check + host_serial noise check)
python3 - "$QB/linux/$N.result" "$QB/hc" "$N" > "$QB/linux/$N.summary" 2>&1 <<'PY' || true
import re, statistics as st, sys
res_path, hc_dir, n = sys.argv[1:4]
rows = {}
for line in open(res_path):
    parts = line.split()
    if len(parts) >= 15 and parts[0] != "DONE":
        rows[parts[0]] = {
            "cyc": [float(x) for x in parts[1:5]],
            "hashes": parts[10:14],
            "drop": parts[14],
        }
cases = ["code", "math", "smoke", "long"]
pairs = [(f"{n}0", f"{n}1"), (f"{n}0r", f"{n}1r"), (f"{n}0s", f"{n}1s"), (f"{n}0t", f"{n}1t")]
if not all(a in rows and b in rows for a, b in pairs):
    print("INCOMPLETE RUN")
    sys.exit(0)

exp_hashes = rows[f"{n}0"]["hashes"]
hash_ok = all(rows[t]["hashes"] == exp_hashes for p in pairs for t in p)
print(f"=== A/B SUMMARY [{n}] hashes_match={hash_ok} hashes={' '.join(exp_hashes)} ===")
for i, c in enumerate(cases):
    deltas = [rows[b]["cyc"][i] - rows[a]["cyc"][i] for a, b in pairs]
    pcts = [100.0 * (rows[b]["cyc"][i] - rows[a]["cyc"][i]) / rows[a]["cyc"][i] for a, b in pairs]
    a_med = st.median(rows[a]["cyc"][i] for a, _ in pairs)
    b_med = st.median(rows[b]["cyc"][i] for _, b in pairs)
    wins = sum(1 for d in deltas if d < 0)
    losses = sum(1 for d in deltas if d > 0)
    pair_str = " ".join(f"{d:+.2f}" for d in deltas)
    print(f"  {c:<6} A_med={a_med:.2f} B_med={b_med:.2f} med_pct={st.median(pcts):+5.2f}%  pairs=[{pair_str}]  win={wins}/{len(pairs)} loss={losses}/{len(pairs)}")

# Report host_serial median per run to spot CPU contention noise
hs = []
for a, b in pairs:
    for t in (a, b):
        vals = []
        try:
            for ln in open(f"{hc_dir}/hc_{t}.log", errors="replace"):
                m = re.search(r"host_serial=(\d+)us", ln)
                if m: vals.append(int(m.group(1)))
        except OSError:
            pass
        hs.append(f"{t}:{st.median(vals):.0f}us" if vals else f"{t}:?")
print("  host_serial_med:", " ".join(hs))
PY
