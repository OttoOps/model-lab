# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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
