# Brief: turn the fused-MoE QLoRA work into reusable skill(s)

For a future agent (use `skill-creator` or `si:extract`) to package the proven training procedure
into installable skill(s). The procedural content already exists in this repo's docs — this brief
says how to package it, not what it is. Do NOT rewrite the procedures; point the skill at the docs.

## Source material (the skill bodies are mostly these, condensed)

- `docs/blog/moe-4bit-agent-playbook.md` — generalized port procedure + failure→cause map (PRIMARY).
- `docs/blog/moe-4bit-agent-checklist.md` — linear verification gates + non-negotiable rules (PRIMARY).
- `docs/blog/moe-4bit-casestudy.md` — worked example + reasoning (reference, not in the skill body).
- `gemma4_moe_fused/` — the working implementation to cite as the reference port.

## Recommended: two skills

### Skill 1 — `fused-moe-4bit-qlora` (generalized, the valuable one)
Make an MoE model QLoRA-trainable on one GPU when bitsandbytes won't quantize its fused experts.
- **Trigger (description field, optimize for recall):** when a MoE model 4-bit load offloads to
  CPU/disk / OOMs on a GPU big enough for its 4-bit size; mentions of fused/3D `experts.*` tensors,
  `Gemma*Experts`/`*MoeSparse*`, `device_map` offload of an MoE, or "can't QLoRA this MoE".
- **Body:** the playbook's §0-7 (recognize → reference repo → GATE 0 kernels-on-this-GPU →
  fused module → checkpoint rename vs convert → transformers-version quantizer override → LoRA +
  the four hard rules) + the checklist's gate sequence. Keep the failure→cause table verbatim.
- **Bundle as references/** (skill resources): the checklist, and a pointer to woct0rdho's repo.
- **Keep it rigid** on: GATE 0 before coding, verify-each-gate, the four hard rules, train-on-
  safetensors-not-GGUF. These are the parts that cost hours when skipped.

### Skill 2 — `train-rlm-gemma` (project-specific runner; optional, lower value)
Run SFT/DPO on this repo's fused gemma-4 19B.
- **Trigger:** "train/SFT/DPO the 19B", "run the rlm trainer", in this repo.
- **Body:** invoke `src/model_lab/gemma4_moe_fused/train_sft.py` (and the future DPO runner) with the proven flags;
  the four hard rules; the length-filter + batch-1 + max_length guidance; the shared-memory-spill
  watch; checkpoint/resume. Point at `docs/guides/sft-runbook.md` + `docs/guides/dpo-runbook.md`.

## What MUST end up in any skill body (the hard-won, non-obvious bits)

1. **GATE 0 first:** run the reference repo's `test_moe_fused_linear.py` + `_bwd.py` on the actual
   GPU before writing integration. New SM arch (e.g. Blackwell sm_120) may fail; "out of resource:
   shared memory" autotune lines are BENIGN.
2. **The transformers-5 quantizer is 2 overrides** (`param_needs_quantization` +
   `_process_model_before_weight_loading`); the quantize op is generic — don't reproduce the v4 hooks.
3. **The four hard rules** (gradient checkpointing on / no expandable_segments / TORCHDYNAMO_DISABLE
   / batch_size=1 for big vocab). Each is a distinct failure signature — include the signatures.
4. **Drop, don't truncate** over-long examples (truncation cuts the completion = the target).
5. **WDDM shared-memory spill** masks OOM on WSL/Windows — a "working" run may be PCIe-thrashing;
   watch dedicated VRAM vs shared GPU memory.
6. **Checkpoint-layout check** decides rename vs convert (gemma already-fused = rename).

## How to validate the skill after creating it
Re-run the gate sequence from the checklist against `gemma4_moe_fused/` as the known-good example;
the skill should reproduce the 8 gates (kernels → parity → load 11GB no-offload → LoRA backward →
SFT smoke). Use `skill-creator`'s eval/benchmark to test the description triggers on phrasings like
"my MoE QLoRA offloads to CPU" without false-firing on dense-model OOMs.

## Note
Skill 1 is the reusable asset (works for Qwen3-Next, GLM-4.x-Flash, future MoEs per woct0rdho's
README). Skill 2 is convenience. If only building one, build Skill 1.
