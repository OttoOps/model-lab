---
license: apache-2.0
base_model:
  - google/gemma-4-12B-it
library_name: transformers
pipeline_tag: text-generation
tags: [gnosis, rlm, medical-policy, kto, gemma4]
---

# Model Card: Gnosis-MedPolicy-0.2

**ID:** `gnosis-medpolicy-0.2` (merged weights: `.models/gnosis-medpolicy-0.2-merged`)
**Family:** Gnosis (custom RLM-pattern models)
**Base:** Gnosis-MedPolicy-13 = `gemma-4-12b-it-sft-kb-v13-merged` (`.models/gemma-4-12B-it-sft-kb-v13-merged`)
**Architecture:** `gemma4_unified` / `Gemma4ForConditionalGeneration`, 12B, 49 shards (~23GB bf16)
**Date:** 2026-06-29

## What it is

A KTO-preference-tuned iteration of Gnosis-MedPolicy-13, aimed at the grounding-without-degradation
goal: reduce confabulation / improve retrieval-grounded answering on offloaded-corpus (NIAH) tasks
**without** the real-ICD regression that sank the 0.1 attempt and without degrading Python-syntax
validity. Operated in the RLM pattern inside the prehend REPL harness.

## Training

- **Method:** KTO (hand-rolled strict-KTO trainer, `src/model_lab/gemma4_unified/train_kto.py`).
- **Data:** `trajectories/sft/kto_data_corpus_fixed.jsonl` (218 examples) — the **corrected** set whose
  system prompt is actually rendered. The prior KTO data carried a literal unrendered
  `{custom_tools_section}` (0 tool docs), a train/eval mismatch and a primary tool-misuse driver
  (`project_kto-data-broken-system-prompt`). This arm isolates that fix (NO eval-code leakage).
- **Snapshot:** `checkpoint-36` (a margin_reversal point), from
  `.models/gnosis-medpolicy-0.2-kto-fixed`. desirable_weight 2.52.
- **Stack/ops:** dense-12B QLoRA r32; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` +
  `--mem-fraction 0.95` to avoid the WSL2/WDDM spill (`project_kto-training-oom-...`).

## Why this arm (vs the B2 confab-penalty arm)

A step-matched 3-way (base / fixed-s36 / b2-s36) was run on a fresh held-out eval (below). The B2 arm
(prompt fix + auto-mined confab-negatives, `kto_data_corpus_b2_fixed.jsonl`, 293 ex) shifted
confabulations toward honest refusals but did **not** improve grounded-correct over the prompt-fix-only
arm and added unnecessary refusals. `fixed-s36` is the Pareto-best: best/again-best grounded-correct,
lowest tool-misuse, fewest spurious refusals.

## Evaluation (fresh held-out, baseline arm, prehend RLM harness on vLLM fp8)

Eval set: `eval_tasks/niah_fresh_holdout.json` (200 synthetic corpus-NIAH tasks; needle codes
**provably disjoint** from the 60 prior-eval needles AND the 44 B2-burned codes) + `icd10_niah` (real
ICD-10, n~40). `grounded_correct` = grounded AND exact-label-correct.

| Metric | v13-base | **fixed-s36 (0.2)** | b2-s36 |
|---|---|---|---|
| Synthetic grounded-correct | 22/200 (11.0%) | **29/199 (14.6%)** | 23/199 (11.6%) |
| Synthetic code_err (tool-misuse) | 30 | **21** | 24 |
| ICD-10 grounded-correct | **0/39 (0.0%)** | **3/40 (7.5%)** | 3/39 (7.7%) |
| ICD-10 grounding-rate | 7.7% | **17.5%** | 12.8% |
| ICD-10 honest-refusals | 9 | **4** | 2 |

**Honest read of significance:** the synthetic grounded-correct gain (+3.6pp) is ~1.1 SE
(SE_diff ~3.3pp), i.e. directionally positive but NOT individually significant. The ICD-10 gain
(0 -> 3 correct, grounding-rate 7.7% -> 17.5%, refusals 9 -> 4) is small-n but a consistent
directional reversal of the 0.1 over-grounding/real-ICD regression. The **clearest** effect is the
tool-misuse reduction (synthetic code_err 30 -> 21), which is the principled consequence of the
rendered-prompt fix. Net: Pareto-non-inferior to base on synthetic, improved on real-ICD, less
degradation — chosen on a consistent multi-signal pattern, not a single significant metric.

## Known limitations

- Absolute grounded-correct remains low (~12-15% synthetic, ~7.5% ICD on the baseline arm).
  Confabulation is still the dominant failure mode and is **behavioral**, not output-blindness
  (`project_output-conditioning-probe-refutes-rc1`). Next lever is DPO / a grounding-targeted
  objective, not more prompt fixing.
- Eval used the `baseline` arm only (no find-steering); arm ranking inverts synthetic vs ICD
  (`project_corpus-niah-arm-ab-steering-backfire`).

## Provenance & serving

- Adapter: `.models/gnosis-medpolicy-0.2-kto-fixed/checkpoint-36`
- Merged: `.models/gnosis-medpolicy-0.2-merged` (this card)
- Eval artifacts: `benchmarks/{v13-base,fixed-s36,b2-s36}__{niah_fresh_holdout,icd10_niah}__baseline.json`
- Eval set generator: `src/model_lab/tasks/make_fresh_eval_niah.py`
- **Serving:** gemma-4 requires the TRITON_ATTN vLLM backend (`reference_gemma4-heterogeneous-head-dims-attention`)
  and benefits from fp8 KV. This merged dir is the full multimodal model; the text-tower extraction
  for vLLM (`src/model_lab/merge/extract_text_tower.py`) and the W4A16 production quantization are a follow-up
  before this replaces v13 on `localai-vllm`.

## HF packaging (when published)

Org `gnosis-lm`, repo per specialty (`Gnosis-MedPolicy`), this version as tag `v0.2`
(`reference_gnosis-model-name`).
