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
- The `model_lab.data` builders `build_citation_pairs`,
  `build_confab_negatives`, `build_confab_span_dpo_pairs`,
  `build_corpus_dpo_pairs`, `build_corrected_dpo`, `build_corrected_kto`,
  `build_engagement_dpo_pairs`, `build_kto_data`, `build_slicing_pairs`,
  `build_v05_dataset` and `mine_stutter_pairs` now fail when closing a file
  fails, such as `ENOSPC` on a full disk. Before, they printed an
  ignored-exception warning and exited 0, so a pair file or the
  `build_confab_negatives` burned-code list could be left truncated.
  `build_confab_negatives` and `build_corrected_kto` now also close their
  `--log` file when the run ends, and fail if that close fails.
- The `model_lab.eval` commands `detect_drift`, `eval_degradation`,
  `eval_full_logit_bias`, `eval_logit_bias_smoke`, `mcnemar_models`,
  `paired_bootstrap`, `score_gold_accuracy`, `score_results` and
  `v05_gate_verdict` now fail when closing a file fails, such as `ENOSPC` on
  a full disk. Before, they printed an ignored-exception warning and exited 0,
  so `score_results` could leave `trajectories/results/run_results.json`
  truncated, and `eval_degradation --json` and `detect_drift --json` could
  leave a truncated report. `v05_gate_verdict` treats a trace file whose
  close fails like one it cannot read: it leaves that file out of the
  strategy mix.
- The `model_lab.experiments` commands `probe_output_conditioning`,
  `probe_snapshot_degradation` and `spill_experiment`, and the
  `experiments/voxcpm-pacelab/band_trend.py` script, now fail when closing a
  file fails, such as `ENOSPC` on a full disk. Before, they printed an
  ignored-exception warning and carried on, so `probe_output_conditioning`
  could exit 0 with a truncated `--out` report, `probe_snapshot_degradation`
  with a truncated degradation curve, and `band_trend.py` with a truncated
  `band_trend_last.json`. `probe_output_conditioning` closes its `--log` file
  when the run ends, and `spill_experiment` closes its per-step CSV when
  training ends and its copy of the `nvidia-smi` output file once the process
  has started; both files still keep every line written before a crash. When
  closing the `nvidia-smi` file fails, `spill_experiment` runs the same
  cleanup as after a training crash before it fails: it tells its memory
  sampler to stop, sends `SIGTERM` to `nvidia-smi`, and sends `SIGKILL` if
  `nvidia-smi` has not exited after 3 seconds. A close error while it reads
  that file back for the chart still only skips the chart.
  `ab_chunked_softcap` and `verify_dpo_grad` now also fail when closing their
  training data fails, and so do `model_lab.data.build_confab_negatives` and
  `model_lab.data.build_corrected_kto` when closing the KTO prompts or eval
  tasks that their held-out check reads fails.
- The `model_lab.gemma4_unified` trainers `train_cpt`, `train_dpo`,
  `train_kto`, `train_orpo` and `train_sft` now close their training log
  (`/tmp/training.log`, or `logs/cpt_training.log` for `train_cpt`) when the
  run ends or crashes, and fail if that close fails. Before, only garbage
  collection closed the log, so a close error printed an ignored-exception
  warning and the run still exited 0. Every line is still flushed as it is written,
  so a crash or a VRAM-watchdog stop keeps the lines already logged.
  `train_dpo` and `train_orpo` now also fail when closing their `--data`
  pairs file fails.
- The fused MoE trainers `model_lab.gemma4_moe_fused.train_sft`,
  `model_lab.gemma4_moe_fused.train_dpo` and
  `model_lab.qwen35_moe_fused.train_sft` now close `/tmp/training.log` when
  the run ends or crashes, and fail if that close fails. Before, only garbage
  collection closed the log, so a close error printed an ignored-exception
  warning and the run still exited 0. Every line is still flushed as it is
  written, so a crash or a VRAM-watchdog stop keeps the lines already logged.
  `gemma4_moe_fused.train_dpo` now also fails when closing its `--data` pairs
  file fails.
- `experiments/voxcpm-pacelab/band_trend.py` now skips a wav shorter than one
  STFT frame (2048 samples) and names it and its sample count on stderr, so
  it still reports the other files. Before, such a file stopped the run with
  an `AttributeError` before any row printed or `band_trend_last.json` was
  written.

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
