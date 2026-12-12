# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `model_lab.merge.extract_text_tower`, `model_lab.merge.quant_w4a16_ct`,
  `model_lab.ops.vram_probe_unified`, `model_lab.opsd.gen_traj`,
  `model_lab.opsd.killtest` and `model_lab.tasks.augment_tasks` now fail when
  closing a JSON file fails, such as `ENOSPC` on a full disk. Before, they
  printed an ignored-exception warning and carried on, so
  `extract_text_tower` could exit 0 with a truncated `config.json` and
  `augment_tasks` with a truncated task file.

## [0.1.1] - 2026-12-10

### Fixed

- `model_lab.rlm.generate` reads `.env` from the working directory, as it
  already did `.env.secrets`. An installed copy looked next to its own module
  and missed the project's `.env`.
- `harvest_positives` in `model_lab.rlm.build_format_dpo` takes a `raw_dir`,
  so a caller can name its teacher trajectories instead of relying on the
  working directory.

## [0.1.0] - 2026-12-10

### Added

- The `model_lab` package: RLM trajectory generation, grading and data
  conversion; task generators; SFT, DPO and KTO dataset builders; QLoRA
  trainers for fused-MoE models on a single GPU; LoRA and SLERP merge tools;
  evaluation and statistics; the weights lab and its `wl_kquant` Rust codec;
  the `models/` registry tooling; and Trajectory Studio.
- GPU, disk and RAM guard scripts in `scripts/ops/`.
- Runbooks, write-ups, design specs, research notes and ADRs in `docs/`, and
  `docs/references.md` linking the papers the project builds on.
- A CPU test suite, and CI that runs `ruff`, `mypy` and `pytest` on every pull
  request.
- `py.typed`, so projects that install the package type-check against it.
