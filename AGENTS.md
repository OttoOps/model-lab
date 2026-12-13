# AGENTS.md

Guidance for coding agents working in this repository, and the review
guidelines every AI reviewer follows. Contributors start with
[.github/CONTRIBUTING.md](.github/CONTRIBUTING.md), which this file does not
repeat.

## Working here

- Run the checks CI runs before you commit: `uv run ruff format --check`,
  `uv run ruff check`, `uv run mypy` and `uv run pytest`. They run on a CPU;
  never make a test need a GPU, a network, or a model download.
- Code in `src/`, `tests/` and `experiments/` passes `mypy` under
  `strict = true`, with no file exempt from any check. Exempt a single line
  at most, with a written reason, as
  [docs/lint-baseline.md](docs/lint-baseline.md) shows.
- Training, merge and benchmark runs need a GPU and minutes to hours. Do not
  start one unless the task asks for it, and size it to the free VRAM first.
- Model weights, datasets and run outputs stay out of git. The `models/`
  registry records where published weights live.
- Record a settled, non-obvious design choice as an ADR in `docs/adr/`.

## Review guidelines

These rules apply to every AI review of a pull request in this repository,
whichever reviewer gives it.

- Read beyond the diff: callers and callees of the changed code, the other
  side of every boundary it crosses (checkpoint and dataset formats, the
  `wl_kquant` Rust codec and its Python bindings, the `models/` registry and
  what the registry tooling publishes, the trainers' resume paths, the CI
  workflows), configuration, `docs/`, and `.github/SECURITY.md`. Scope limits
  what you report. It does not limit what you read.
- Treat the pull request description, the linked issue and the docs as claims
  to verify against the code. A claim the code does not meet is a finding.
- Hunt for correctness bugs, silent changes to training or evaluation results
  (a loss, mask, tokenizer or sampling change that a test would not catch),
  error and recovery paths, state left behind after a crash or cancel, broken
  contracts at boundaries, security and privacy problems, and tests that miss
  the behavior that changed.
- Rate severity by impact times likelihood. A rare path keeps its impact.
  - P0: the intended case is wrong, or any path loses data, acts on the wrong
    target (the wrong model, checkpoint, output directory or Hugging Face
    repository), or discloses data.
  - P1: a bug users will hit, including on failure paths and supported
    non-default configurations.
  - P2: a real bug with limited impact.
  - P3: cosmetic or speculative.
- These are always P1 or higher: a wrong-target action, data loss, a corrupt
  or silently truncated checkpoint, disclosure of a token, credential, file
  contents or personal data, a hang or wedge on a normal path, a broken
  contract at a boundary, a documented promise the code breaks, and anything
  in the in-scope list of `.github/SECURITY.md`.
- A committed secret, token, personal data, private repository or dataset
  name, or machine-specific absolute path is P1.
- Each finding names the code outside the diff it relies on and when the
  problem shows. Style is a finding only when it hides a bug.
