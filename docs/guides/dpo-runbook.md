# DPO runbook (student = gemma-4-19B-A4B-text-REAP, KB-grounded)

Goal: build DPO preference pairs and train a preference LoRA to fix the student's weak spots
(chiefly multihop and non-termination). Pairs are **chosen = teacher success** vs
**rejected = student failure** on the same task.

> **Order: SFT first, then DPO.** See `sft-runbook.md`. DPO is a preference nudge that assumes the
> model already does the task; train it on the **SFT checkpoint** (`.models/gemma-4-19B-REAP-sft-fused`,
> the merged-fused SFT model), not the raw base.

> **Trainer:** the real DPO trainer is `src/model_lab/gemma4_moe_fused/train_dpo.py` (plain transformers+TRL+PEFT
> over the fused MoE 4-bit model; see `moe-4bit-port.md`). The old `unsloth_dpo.py` was **deleted
> 2026-06-02** - Unsloth cannot load the custom fused-MoE (`MoeFusedLinear`) format.

We already have the **chosen** side: the verified-correct teacher trajectories in `trajectories/raw`
(graded against `trajectories/results/run_results.json`). The missing ingredient is the **rejected**
side: the student's own failed attempts, which needs a benchmark run of the student model.

> **GPU monitors are required for every GPU-touching step in this runbook** (benchmark, generate,
> train). Start `scripts/ops/gpu_telemetry.sh` first.

## Prerequisite - serve the student

The student is served by the WSL2 **llama-server router** on `localhost:8080` (NOT the retired
Windows LM Studio endpoint). Load the SFT checkpoint's GGUF explicitly (the router runs
`--no-models-autoload`):

    /srv/src/inference-server/scripts/llama-server.sh start
    /srv/src/inference-server/scripts/llama-server.sh load gemma-4-19b-reap-sft

Per-model ctx/parallel are set in `/srv/models/rlm-models.ini` (sft = 32768/1). Match the
client `--concurrency` to the slot count.

## Step 1 - harvest the student's failures (rejected set)

    python -m model_lab.rlm.benchmark --model gemma-4-19b-reap-sft --url http://localhost:8080/v1 \
        --tasks-dir tasks/kb_train --concurrency 1

- `--tasks-dir tasks/kb_train` scopes the run to the 7 KB task files (351 tasks); plain `tasks/`
  also contains synthetic files. `--concurrency` runs N tasks in parallel via a process pool - set it
  to the server slot count (sft = 1).
- Writes `benchmarks/gemma-4-19b-reap-sft/{,.json}` and `.../raw/*.jsonl` (graded, with `correct`).
  Resumable: re-running skips completed task ids.
- To target the highest-value rejected data first (the student is weakest there), filter with
  `--tasks multihop`. sentiment/policy/niah the student mostly passes, so they yield few pairs.
- Time: large-context tasks are slow; multihop especially. Expect a long run.

## Step 2 - build the pairs

    python -m model_lab.rlm.convert_to_dpo --bad-dir benchmarks/gemma-4-19b-reap-sft/raw

Writes `trajectories/sft/dpo_pairs.json` (with `task_id`, for inspection) and `dpo_pairs_trl.json`
(TRL format, the trainer's input). `--good-dir` defaults to `trajectories/raw`.

The script grades both sides via the shared grader and only keeps **chosen = CORRECT teacher** x
**rejected = INCORRECT student** pairs, and **drops runaway rejecteds** (`--max-rejected-chars`,
default 20000):

- **`--max-rejected-chars 20000`** drops student non-termination spirals (here 8 pairs at 44K-93K
  chars / 13.5K-30K tokens). A spiral is a useless DPO negative: `train_dpo.py` drops it as
  over-length anyway, and a truncating consumer would keep only its sane early iterations - teaching
  the model to disprefer reasonable reasoning. Set `--max-rejected-chars 0` to disable.
- **`good_has_final` / `answer['ready']`** - `build_dpo_pairs` accepts the typed-tool completion
  marker `answer['ready']=True` (our trajectories have no "FINAL" string), so it does not yield 0.

Current KB-grounded pool: 313 correct teacher x 116 failed student -> 98 raw pairs -> **90 clean
pairs** after the runaway filter (contradict 28, multihop 29, realism 19, sentiment 9, policy 5;
niah's 4 were all runaways).

### Alternative / complementary: within-data pairs (no extra run)

    python -m model_lab.rlm.build_validation_dpo

Builds pairs from correct vs incorrect trajectories already in `trajectories/raw` + `results`
(full-trajectory, divergence-point, and synthetic-correction pairs). Lower volume, needs no model.

## Step 3 - train the DPO LoRA

    python -m model_lab.gemma4_moe_fused.train_dpo \
        --model .models/gemma-4-19B-REAP-sft-fused \
        --data trajectories/sft/dpo_pairs_trl.json \
        --output .models/gemma-4-19B-REAP-dpo
        # [--max-pairs 2 --max-steps 1]   # smoke test first

- `--max-length 8192` (default) matches the SFT ctx and the MoE-port VRAM envelope. The trainer
  **drops** any pair whose prompt+completion exceeds it (it never truncates the prompt). KB prompts
  are ~3200-3731 tok, so the prior `4096` default dropped all but 5/90 pairs; 8192 keeps 88/90 (the
  2 dropped have rejecteds >8192 tok - long wrong answers, not spirals).
- Why not `trl.DPOTrainer`: its double forward (policy + adapter-disabled reference) destabilises the
  fused-MoE gradient-checkpointing recompute. `train_dpo.py` precomputes the reference logps once
  (adapter disabled = frozen SFT base, single forward) and trains with one forward per side. Full
  rationale in the `train_dpo.py` module docstring.
- A hard VRAM cap (`--mem-fraction 0.90`) makes the run OOM cleanly instead of spilling into Windows
  shared memory (the PCIe-thrash crawl). The KB run instead uses `--mem-fraction 0` (cap DISABLED, so
  the longest 8192-tok pairs spill gracefully rather than OOM) plus `--empty-cache-pairs 1`; this needs
  48GB WSL2 RAM.

### Checkpointing and resume (no Trainer, so it is manual)

`train_dpo.py` is a hand-rolled loop with **no HF Trainer**, so it does its own checkpointing. The full
KB run is 33 optimizer steps over ~2-3 hours (the long pairs spill, so ~36s/pair); a kill with no
checkpoint loses the entire run (the final adapter is only written at the very end). Always run with
checkpointing:

    PYTHONUNBUFFERED=1 LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 PYTHONPATH=. \
      .venv/bin/python -m model_lab.gemma4_moe_fused.train_dpo \
        --model .models/gemma-4-19B-REAP-sft-kb-fused --data trajectories/sft/dpo_pairs_trl.json \
        --output .models/gemma-4-19B-REAP-dpo-kb \
        --max-length 8192 --mem-fraction 0 --empty-cache-pairs 1 \
        --save-every 2 --keep-last 3        # checkpoint every 2 steps (~10min), keep 3 newest

- Every `--save-every` steps it writes `--output/checkpoint-<step>/` = the LoRA adapter
  (`save_pretrained`, standalone-mergeable like the SFT checkpoints) + `trainer_state.pt` (optimizer +
  scheduler + step/pair counters + the precomputed ref-logps). Writes are atomic (tmp dir -> rename),
  so a kill mid-write never corrupts a checkpoint. `--keep-last K` prunes older ones.
- **Resume** a killed run with `--resume auto` (latest checkpoint under `--output`) or
  `--resume <dir>`. Resume RESTORES optimizer/scheduler/step and REUSES the stored ref-logps, so it
  skips the ~3min precompute and continues the *exact* trajectory (verified bit-identical: a step
  re-run from its prior checkpoint reproduced the same loss/margin to the digit). Resume requires the
  **same** `--data` / `--max-length` / `--max-pairs` as the original run (a ref-logp count mismatch
  aborts with a clear error).
- Like SFT, a mid-run `checkpoint-<step>` is independently mergeable - if the final adapter overfits,
  merge an earlier checkpoint instead (pass the checkpoint dir as `--adapter` to `model_lab.gemma4_moe_fused.merge`).

## Step 4 - export and evaluate

Merge the DPO adapter and export to GGUF via the llama.cpp path in `docs/guides/export-runbook.md`
(`model_lab.gemma4_moe_fused.merge` -> `convert_hf_to_gguf.py` -> `llama-quantize Q6_K`; the old
`quantize_dpo.py` was deleted 2026-06-02 - it used Unsloth's `FastLanguageModel`, which cannot load
the fused-MoE). Serve as `gemma-4-19b-reap-dpo` and re-benchmark on the eval split to confirm the
multihop / non-termination gains.
