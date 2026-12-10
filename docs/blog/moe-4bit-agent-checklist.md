# Agent checklist: fused-MoE 4-bit QLoRA port

Companion to `moe-4bit-agent-playbook.md`. A linear gate sequence — do not advance past a failing
gate. Each gate is cheap relative to what it protects.

## Preflight decision

```
MoE model won't 4-bit load on a GPU big enough for its 4-bit size?
└─ Inspect safetensors header: experts = 3-D nn.Parameter (E,out,in), not nn.Linear?
   ├─ NO  -> this playbook does not apply; debug normally.
   └─ YES -> sum(expert.numel())*2 bytes  >  GPU_GB - 6 ?
            ├─ NO  -> something else is wrong (check device_map, other tenants).
            └─ YES -> proceed. This is the fused-MoE quant gap.

Do you have HF safetensors (NOT just GGUF)?
   ├─ NO  -> obtain/produce HF weights first (GGUF is untrainable here).
   └─ YES -> continue.

Can you tolerate renting a 48GB+ GPU if kernels fail on your arch?  (fallback plan)
```

## Gate sequence

- [ ] **G0 Kernels on this GPU.** `PYTHONPATH=<repo> python test_moe_fused_linear.py` and
      `..._bwd.py` → both print `True` + small rtol/atol. ("out of resource: shared memory"
      autotune lines = benign.) FAIL → stop, rent bigger GPU.
- [ ] **G1 Fused module + forward parity.** Subclass experts → two `MoeFusedLinear` (fuse-gate-up
      ⇒ chunk(2)); rebind class global; own `forward`. Compare to naive loop w/ shared weights →
      ~0 diff.
- [ ] **G2 Checkpoint layout.** Already `(E,out,in)` ⇒ key RENAME `experts.X`→`experts.X.weight`;
      else use repo `convert.py`. New dir; copy config/tokenizer; rewrite index weight_map.
- [ ] **G3 4-bit load fits.** Override `Bnb4BitHfQuantizer.param_needs_quantization` (accept the
      fused-4bit type) + `_process_model_before_weight_loading` (also swap `MoeFusedLinear→4bit`).
      Add transformers-version import shims (e.g. `OutputRecorder`). Load `device_map={"":0}` →
      experts are 4-bit type, all params `cuda:0` (no offload), VRAM≈0.5×params+overhead, finite
      logits.
- [ ] **G4 LoRA + backward.** `patch_lora_config()`; target attn/dense + experts (experts smaller
      rank). `prepare_model_for_kbit_training(use_gradient_checkpointing=True)` +
      `gradient_checkpointing_enable(use_reentrant=False)`. Forward+backward → gradient reaches an
      expert-LoRA param. (`lora_A grad==0` at step1 = expected.)
- [ ] **G5 SFT smoke.** `--max-steps 2` end-to-end (data→template→tokenize→2 optim steps) clean,
      then full run.

## Non-negotiable rules

1. Gradient checkpointing ON (`use_reentrant=False`). Off ⇒ backward OOM (`ops.cu`).
2. `PYTORCH_CUDA_ALLOC_CONF` must NOT contain `expandable_segments` ⇒ `device not ready`.
3. Apply ALL monkeypatches (experts rebind, quantizer override, lora config) BEFORE
   `from_pretrained` / `get_peft_model`.
4. Train on HF safetensors, never GGUF.
5. Reuse upstream kernels/quantize/lora unchanged; only write the per-arch experts module + the
   transformers-version quantizer override + import shims.

## Benign noise (do not chase)

- `Autotuning failed with out of resource: shared memory …` — autotuner pruning, fine.
- PEFT `Unsupported layer type 'MoeFusedLinear4bit'` — stats helper, dispatch still works.
- `Skipping import of cpp extensions due to incompatible torch version` (bnb) — functional ops work.
- `Mismatch between tokenized prompt and the start of tokenized prompt+completion` (TRL) —
  inspect once; usually harmless boundary-tokenization, masking still by length.

## What "done" looks like (gemma-4 19B reference numbers)

experts 34 GB bf16 → ~8.5 GB nf4 · full model loads 11.2 GB · 60 fused-4bit modules · LoRA 375 M
trainable (1.9%) · 8192 ctx with headroom on a 32 GB card.
