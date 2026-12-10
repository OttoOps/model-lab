---
status: "accepted"
date: "2026-06-01"
deciders: "potto"
---

# SLERP merge with our own tooling, not mergekit

## Context and Problem Statement

After fine-tuning, we SLERP-merge (spherical linear interpolation) the trained model
with the original instruct model to recover general capabilities lost during training
(per Lu et al. CPT+SLERP). SLERP operates on full HF weights, so the LoRA adapter
must first be merged into full weights. What tooling performs the LoRA-merge and the
SLERP merge for a Gemma 4 model?

## Considered Options

- **Our own scripts:** `src/model_lab/merge/merge_lora_lowmem.py` (shard-by-shard LoRA merge,
  ~500MB peak RAM) + `src/model_lab/merge/slerp_merge.py` (per-layer `t` scheduling).
- **mergekit** (0.1.4).

## Decision Outcome

Chosen option: **our own scripts**. mergekit 0.1.4 does **not** support
`Gemma4UnifiedForConditionalGeneration` (pydantic error on architecture detection),
so it cannot merge our model at all. Our scripts handle Gemma 4 correctly:

- `src/model_lab/merge/merge_lora_lowmem.py` - shard-by-shard LoRA merge into full HF weights
  (~500MB peak RAM, not 24GB); required before SLERP since SLERP needs full weights.
- `src/model_lab/merge/slerp_merge.py` - SLERP-merge two full HF models with per-layer `t`
  scheduling; supports preset schedules (`variant-g`, `uniform-03/05/07`) and `--t`
  for uniform `t`; auto-patches `config.json` architectures for llama.cpp.

The mergekit-format YAML `configs/slerp-sft-instruct.yaml` is kept for reference only.

### Consequences

- Good, because the Gemma 4 architecture merges correctly and the low-mem LoRA merge
  fits in ~500MB instead of 24GB.
- Bad, because we maintain our own merge tooling instead of an off-the-shelf tool.

## More Information

- `src/model_lab/merge/merge_lora_lowmem.py`, `src/model_lab/merge/slerp_merge.py`,
  `configs/slerp-sft-instruct.yaml` (reference only).
- `docs/guides/export-runbook.md` SLERP section.
- Lu et al. CPT+SLERP paper.
