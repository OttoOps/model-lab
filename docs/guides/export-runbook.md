# Export runbook: SFT adapter -> merged GGUF (gemma-4 19B fused-MoE)

Turns the fused-MoE QLoRA SFT adapter into a Q6_K GGUF that LM Studio / llama.cpp can run.
Proven 2026-05-30. All four artifacts verified.

## Why this is not `peft merge_and_unload`

The expert LoRA lives on `LoraMoeFusedLinear`, whose `merge()` is `NotImplementedError` upstream
(`qwen3_moe_fused/lora.py`). So we merge at the **state-dict level** (CPU, shard-by-shard, low RAM)
and unfuse the expert keys in the same pass. See `src/model_lab/gemma4_moe_fused/merge.py`.

Key facts that make it work:
- Merge math: `W' = W + (alpha/r)*delta`. `delta = B@A` (2D: attn + dense mlp),
  `delta = bmm(B,A)` (3D fused experts). All scalings = `alpha/r = 2.0` (no rslora).
- llama.cpp's Gemma4 converter wants the **original fused expert layout**:
  `model.layers.{i}.experts.{gate_up,down}_proj` as a 3D tensor with **no** `.weight` suffix
  (`convert_hf_to_gguf.py` `filter_tensors`). Our fused base added that suffix
  (`src/model_lab/gemma4_moe_fused/convert.py`), so the merge strips it back off (the "unfuse" step).
- The converter is registered under `Gemma4ForConditionalGeneration` only (not `...ForCausalLM`),
  so `merge.py` rewrites `config.json` `architectures` to that string. The flat gemma-4 text config
  needs no `text_config` nesting (converter uses root hparams directly).

## Tooling on this box

- Converter (has GEMMA4): `/srv/src/oss/llama.cpp/convert_hf_to_gguf.py` (build b9048+).
  Run with its bundled gguf-py on PYTHONPATH to avoid a version mismatch with the venv's `gguf`.
- Quantize / run (prebuilt, **CPU-only** build): `~/.unsloth/llama.cpp/llama-quantize`,
  `.../llama-cli` (build b9352). CPU-only is fine for a smoke test; use a CUDA llama.cpp / LM Studio
  for real GPU inference.

## Pipeline (each step gated; ~15 min total, CPU + disk bound)

```bash
# 1. Merge LoRA into base + unfuse expert keys -> GGUF-ready HF dir (~37GB, ~10 min)
.venv/bin/python -m model_lab.gemma4_moe_fused.merge \
    --base    .models/gemma-4-19B-REAP-fused \
    --adapter .models/gemma-4-19B-REAP-sft \
    --output  .models/gemma-4-19B-REAP-sft-merged
# asserts merged_keys == adapter targets (265); unfuses 60 expert keys (30 layers x 2)

# 2. HF -> bf16 GGUF (~37GB, ~2 min). Bundled gguf-py on PYTHONPATH.
PYTHONPATH=/srv/src/oss/llama.cpp/gguf-py .venv/bin/python \
    /srv/src/oss/llama.cpp/convert_hf_to_gguf.py \
    .models/gemma-4-19B-REAP-sft-merged \
    --outfile .models/gemma-4-19B-REAP-sft.bf16.gguf --outtype bf16

# 3. Quantize -> Q6_K (~17GB, ~90s). Q6_K is required for json_schema structured output
#    (reference_structured-output-constraints memo: lower quants make Gemma degenerate).
~/.unsloth/llama.cpp/llama-quantize \
    .models/gemma-4-19B-REAP-sft.bf16.gguf \
    .models/gemma-4-19B-REAP-sft.Q6_K.gguf  Q6_K
# WARNING "60 of 658 tensors required fallback quantization" is EXPECTED + benign:
# the 60 expert tensors (704-dim not divisible by the Q6_K superblock) fall back to q8_0.

# 4. Verify it loads + answers (CPU build; pipe a turn + /exit)
printf 'What is the capital of France? Answer in one sentence.\n/exit\n' | \
    ~/.unsloth/llama.cpp/llama-cli \
    -m .models/gemma-4-19B-REAP-sft.Q6_K.gguf --jinja -c 4096 --temp 0 -n 220
# Verified: emits the channel/thinking trace then "The capital of France is Paris." (exit 0)
```

## Artifacts

- `.models/gemma-4-19B-REAP-sft-merged/` - merged HF, unfused, converter-ready (~37GB)
- `.models/gemma-4-19B-REAP-sft.bf16.gguf` - full-precision GGUF (37GB)
- `.models/gemma-4-19B-REAP-sft.Q6_K.gguf` - **the LM Studio deliverable (17GB)**

The merged HF dir and bf16 GGUF are intermediates; delete to reclaim ~74GB once Q6_K is validated.

---

## SLERP merge export (12B dense, proven 2026-06-08)

SLERP merge blends a fine-tuned model with the original instruct model to recover general
capability lost during fine-tuning (per Lu et al. domain adaptation paper). Uses our custom
`src/model_lab/merge/slerp_merge.py` because mergekit 0.1.4 does not support Gemma 4's architecture.

**Prerequisites:** two full HF model dirs (not LoRA adapters). If the fine-tuned model is a
LoRA adapter, merge it first with `src/model_lab/merge/merge_lora_lowmem.py`.

```bash
# 1. Merge LoRA adapter into base (if needed; skip if already full weights)
.venv/bin/python -m model_lab.merge.merge_lora_lowmem \
    --base google/gemma-4-12B-it-qat-q4_0-unquantized \
    --adapter .models/gemma-4-12B-sft \
    --output .models/gemma-4-12B-sft-merged

# 2. SLERP merge with original instruct model (Variant G from the paper)
.venv/bin/python -m model_lab.merge.slerp_merge \
    --model-a google/gemma-4-12B-it-qat-q4_0-unquantized \
    --model-b .models/gemma-4-12B-sft-merged \
    --output .models/gemma-4-12B-sft-slerp \
    --schedule variant-g
# slerp_merge.py auto-patches config.json architectures for llama.cpp

# 3. HF -> bf16 GGUF (~24GB, ~40s)
PYTHONPATH=/srv/src/oss/llama.cpp/gguf-py .venv/bin/python \
    /srv/src/oss/llama.cpp/convert_hf_to_gguf.py \
    .models/gemma-4-12B-sft-slerp \
    --outfile .models/gemma-4-12B-sft-slerp.bf16.gguf --outtype bf16

# 4. Quantize -> Q4_0 (~6.5GB, ~30s; matches QAT training objective)
~/.unsloth/llama.cpp/llama-quantize \
    .models/gemma-4-12B-sft-slerp.bf16.gguf \
    .models/gemma-4-12B-sft-slerp.Q4_0.gguf Q4_0

# 5. Delete intermediates to reclaim ~48GB
rm -f .models/gemma-4-12B-sft-slerp.bf16.gguf
# rm -rf .models/gemma-4-12B-sft-merged  # if no longer needed
# rm -rf .models/gemma-4-12B-sft-slerp   # HF dir, if no longer needed
```

**Schedule presets** (`src/model_lab/merge/slerp_merge.py --schedule <name>`):
- `variant-g` - paper's best; non-monotonic progression (default)
- `uniform-05` - flat t=0.5 everywhere (50/50 blend)
- `uniform-03` - bias toward instruct (70% instruct / 30% fine-tuned)
- `uniform-07` - bias toward fine-tuned (30% instruct / 70% fine-tuned)
- `--t <float>` - override: arbitrary uniform t

**SLERP config YAML** is stored at `configs/slerp-sft-instruct.yaml` for reference
(mergekit format, not used by `slerp_merge.py`).

---

## Caveats / next

- Final "in LM Studio" sanity check on a real RLM task is the user's GUI step. Watch for overfit
  (see handoff "OVERFIT WATCH"); if over-baked, re-merge from `checkpoint-210`/`-240`:
  `--adapter .models/gemma-4-19B-REAP-sft/checkpoint-210`.
- `merge.py` rejects `use_rslora=True` (scaling would be `alpha/sqrt(r)`); extend `_scaling_for` if
  a future adapter uses it.
