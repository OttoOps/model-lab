# Trajectory Studio

Localhost SPA for browsing, visualizing, and editing the JSONL files under
`trajectories/` (raw RLM trajectories, KTO/SFT training data) without loading
whole files into memory.

## Run

    scripts/ops/trajectory-studio.sh                           # root=trajectories, port 8765
    scripts/ops/trajectory-studio.sh --root trajectories/sft --port 9000

The launcher works from any cwd, uses the project venv, reuses an already-running
studio on the target port (prints its URL), and refuses a port held by anything else.
Direct invocation is equivalent:

    .venv/bin/python -m model_lab.studio            # root=trajectories, port 8765
    .venv/bin/python -m model_lab.studio --root trajectories --port 8765

Open the printed URL. No dependencies beyond the stdlib; safe to run while
training jobs are active (touches only files you edit).

## Capabilities

- Streams records via a byte-offset line index; 17MB single-line records and
  gzipped archives are fine. String fields over 64KB arrive truncated and
  lazy-load in 256KB chunks.
- Dialect-aware views: raw trajectory iterations (timeline, per-iteration
  timing, "new messages only" prompt delta), KTO pairs (label badge + one-click
  server-side flip), SFT messages, generic JSON tree.
- Editing (plain .jsonl only, never .gz): whole-record JSON edit, delete,
  restore. Every write is a chunked splice to a temp file followed by an atomic
  rename; the prior version is kept as `<file>.bak` (restore swaps them). A
  stale check (mtime+size) returns 409 instead of clobbering files modified
  behind the UI.

## Tests

    .venv/bin/python -m pytest tests/test_trajstudio_*.py -q

Read-only tests exercise real files under `trajectories/`; write tests only
touch pytest temp dirs.
