#!/bin/bash
# Safe snapshot of hard-to-regenerate corpus-NIAH artifacts to PERSISTENT disk.
#
# Why: benchmarks/ and the generated task/trajectory JSON are gitignored, and /tmp is
# wiped on WSL2 reboot. This rsyncs the valuable, expensive-to-recompute artifacts
# (eval results, deterministic task sets, generated trajectories, model checkpoints)
# into a TIMESTAMPED, append-only dir under ~/snapshots/model-lab so nothing is lost.
#
# Usage: scripts/ops/snapshot_corpus_niah.sh <label>
#   label = a short tag for this snapshot, e.g. eval | trajectories | sft-ckpt | dpo-ckpt
# NEVER deletes anything (no --delete); each run is a fresh timestamped dir.
set -euo pipefail
cd "$(dirname "$0")/../.."
LABEL="${1:-snapshot}"
TS="$(date +%Y%m%d-%H%M%S)"
DEST=~/snapshots/model-lab/"${TS}_${LABEL}"
mkdir -p "$DEST"
echo "Snapshot -> $DEST"

copy() {  # copy <src-glob-or-dir> <subdir-in-dest>  (silently skips missing)
  local src="$1" sub="$2"
  if compgen -G "$src" >/dev/null 2>&1 || [ -e "$src" ]; then
    mkdir -p "$DEST/$sub"
    rsync -a $src "$DEST/$sub/" 2>/dev/null && echo "  + $sub: $src"
  fi
}

# 1. corpus-NIAH eval/A-B results (small JSON; the expensive run output)
copy "benchmarks/*corpus_niah*"  results
copy "benchmarks/*icd10_niah*"   results
# 2. deterministic task sets (regenerable but pin them for exact reproducibility)
copy "eval_tasks/corpus_niah.json" tasks
copy "eval_tasks/icd10_niah.json"  tasks
copy "tasks/corpus_niah.json"      tasks
# 3. generated trajectories + SFT data + run results (expensive generation output)
copy "trajectories/raw"            trajectories
copy "trajectories/results"        trajectories
copy "trajectories/sft"            trajectories
copy "trajectories/dpo"            trajectories
# 4. model checkpoints (SFT/DPO adapters/merges) - the irreplaceable training output
copy "outputs"                     checkpoints
copy "checkpoints"                 checkpoints
copy "models"                      checkpoints

# Manifest: git SHA + tree of what was captured, for provenance.
{
  echo "snapshot: $TS  label: $LABEL"
  echo "repo: $(git rev-parse --short HEAD) ($(git rev-parse --abbrev-ref HEAD))"
  echo "host: $(hostname)  date: $(date -Iseconds)"
  echo "---"
  du -sh "$DEST"/* 2>/dev/null || true
} > "$DEST/MANIFEST.txt"
cat "$DEST/MANIFEST.txt"
echo "Snapshot complete: $DEST"
