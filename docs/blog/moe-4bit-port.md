# Gemma-4 MoE 4-bit QLoRA port (enable local SFT/DPO of the 19B on a 32GB 5090)

## Why this exists

The pruned 19B student (`gemma-4-19B-A4B-text-REAP`, `model_type=gemma4_text`) stores its MoE
experts as fused 3D `nn.Parameter`s, NOT `nn.Linear`:

    Gemma4TextExperts.gate_up_proj : (E=96, 2*I=1408, H=2816)   bf16
    Gemma4TextExperts.down_proj    : (E=96, H=2816,   I=704)    bf16

bitsandbytes 4-bit only replaces `nn.Linear` -> `Linear4bit`, so it NEVER quantizes these bare
Parameters. The experts are ~17.1B params = **~34 GB bf16**, which alone exceeds the 32 GB 5090, so
`device_map="auto"` spills them to CPU/disk ("Some modules are dispatched on the CPU or the disk").
This is true even in transformers 5.5 (its "fused MoE kernels" are a SPEED optimization, not
quantization). Unsloth's own gemma-4 guide confirms: "26B-A4B LoRA needs >40GB". QLoRA toggle,
context length, batch size do NOT move this floor.

Fix = quantize the fused experts to nf4 (~34GB -> ~8.5GB) so the whole model fits with room for LoRA
+ 8192-ctx activations. We port woct0rdho's `transformers-qwen3-moe-fused` technique to gemma-4.

## Reference: $QWEN3_MOE_FUSED_REPO (Apache-2.0)

Provides (model-agnostic, REUSE AS-IS):
- `qwen3_moe_fused.modular_qwen3_moe_fused.MoeFusedLinear` - nn.Module wrapping a 3D weight
  `(E, out, in)`; `forward(input, m_offsets)` -> Triton grouped GEMM `moe_fused_linear`.
- `qwen3_moe_fused.kernels.indexing.get_expert_offsets_and_idx(selected_experts, E)` ->
  `(m_offsets, sort_idx, inv_sort_idx)` for sorting tokens by expert.
- `qwen3_moe_fused.quantize.layer.MoeFusedLinear4bit` - Params4bit weight; forward dequant->grouped GEMM.
- `qwen3_moe_fused.quantize.quantizer.patch_bnb_quantizer()` - patches HF `Bnb4BitHfQuantizer` so a
  4-bit `from_pretrained` replaces any `MoeFusedLinear` -> `MoeFusedLinear4bit` (GENERIC, catches gemma's too).
- `qwen3_moe_fused.lora.patch_lora_config()` + `fast_lora` - per-expert stacked LoRA on MoeFusedLinear.

### VERIFIED on the 5090 (sm_120 Blackwell), 2026-05-30
`test_moe_fused_linear.py` PASSED: bf16 grouped GEMM and nf4 4-bit grouped GEMM both correct
(mean_rtol 0.0070, max_atol 0.031). The many "out of resource: shared memory Required ~141KB,
Hardware limit 101376" lines are BENIGN autotune pruning (3090/4090 tile configs too big for the
5090's 99KB smem); a valid config is still selected. Kernels may be a bit slower than on a 4090 but
are correct - fine for a ~270-step SFT run. Stack: transformers 5.5.0, torch 2.10.0+cu128,
triton 3.6.0, bitsandbytes 0.49.2, unsloth 2026.5.8.

## Gemma-4 is EASIER than Qwen3

Qwen3 stores experts per-expert separately -> woct0rdho's `convert.py` unfuses/refuses them. Gemma is
ALREADY in `(E, out, in)` fused layout matching `MoeFusedLinear.weight`. So:
- NO value conversion. Only a key RENAME: checkpoint `...experts.gate_up_proj` -> module
  `...experts.gate_up_proj.weight` (because the Parameter becomes `MoeFusedLinear.weight`). Same for down_proj.
- Gemma fuses gate+up into ONE tensor (out=2I). woct0rdho's Qwen block uses SEPARATE gate_proj/up_proj.
  So gemma uses ONE `MoeFusedLinear(H, 2I, E)` then `.chunk(2, -1)` -> act(gate)*up, then
  `MoeFusedLinear(I, H, E)` down. Activation = gemma `hidden_activation` (gelu_pytorch_tanh), NOT silu.
- Router (`Gemma4TextRouter`: norm, proj, scale, per_expert_scale) and the per-layer DENSE
  `Gemma4TextMLP` (normal nn.Linear) stay UNTOUCHED - router is tiny bf16; dense MLP bnb-quantizes normally.
  Router already returns top_k_index/top_k_weights with normalization + per_expert_scale baked in.

### Gemma expert forward (transformers 5.5, modeling_gemma4.py:1244)
`Gemma4TextExperts.forward(hidden_states (M,H), top_k_index (M,K), top_k_weights (M,K))`. Fused version
mirrors `Qwen3MoeFusedSparseMoeBlock.forward`: expand hidden (M,H)->(M*K,H), flatten top_k_index->(M*K),
`get_expert_offsets_and_idx`, sort, grouped-GEMM gate_up -> chunk(2) -> act(gate)*up -> grouped-GEMM
down, unsort, reshape (M,K,H), weight by top_k_weights, sum over K.

## Build steps (status)

1. [DONE] De-risk kernels on 5090 - PASSED.
2. [DONE] `gemma4_moe_fused/` package in model-lab:
   - `_kernels.py`: sys.path shim to QWEN_REPO + re-exports + transformers-5.5 compat shim
     (OutputRecorder moved to transformers.utils.output_capturing).
   - `modular.py`: `Gemma4MoeFusedExperts(Gemma4TextExperts)` (two MoeFusedLinear, fused forward:
     expand->sort->grouped GEMM gate_up->chunk->act(gate)*up->down->unsort->weighted sum) +
     `patch_gemma4_experts()` (rebinds g4.Gemma4TextExperts; our subclass bypasses the v5
     @use_experts_implementation forward dispatcher cleanly). Forward parity vs naive = EXACT.
   - `quantizer.py`: `patch_bnb_quantizer_v5()` = 2 overrides on Bnb4BitHfQuantizer
     (param_needs_quantization recognizes MoeFusedLinear4bit -> also fixes param_element_size->0.5
     device-map planning; _process_model_before_weight_loading also swaps MoeFusedLinear->4bit).
     v5's Bnb4bitQuantize op is generic over Params4bit, so NO quantize-op change needed.
   - `convert.py`: key rename `experts.{gate_up,down}_proj` -> `...weight` (pure rename, gemma already
     fused-layout). `verify_load.py`: the smoke test.
3. [DONE] Fused checkpoint built: `.models/gemma-4-19B-REAP-fused` (60 expert keys renamed, 11 shards).
4. [DONE] 4-bit load smoke test PASSED (2026-05-30): 60 MoeFusedLinear4bit modules, ALL params on
   cuda:0 (no offload), **VRAM 11.19 GB**, forward logits (1,5,262144) bf16 finite. The original
   "dispatched on CPU/disk" error is GONE. ~21GB headroom for LoRA + 8192-ctx activations + optimizer.
5. [IN PROGRESS] LoRA path PROVEN (2026-05-30): patch_lora_config wraps all 60 expert modules as
   LoraMoeFusedLinear; get_peft_model -> 375M trainable (1.89%); forward+backward runs, grads flow
   through the expert grouped-GEMM. TWO HARD RULES: (a) gradient checkpointing is MANDATORY
   (prepare_model_for_kbit_training(use_gradient_checkpointing=True) + gradient_checkpointing_enable(
   use_reentrant=False)) else dequantized experts (~34GB) are retained for backward -> OOM; (b) do
   NOT set PYTORCH_CUDA_ALLOC_CONF=expandable_segments (caused "CUDA device not ready"). The PEFT
   "Unsupported layer type MoeFusedLinear4bit" warning is BENIGN (stats helper; custom dispatch via
   _custom_modules still wraps it). The backward Triton kernels are also verified correct on the 5090
   (test_moe_fused_linear_bwd.py: grad_input max_atol 0.002, grad_weight exact).
   REMAINING: the SFT runner. trl 0.24.0; use prompt/completion format (each example is exactly
   system,user,assistant -> prompt=[system,user], completion=[assistant]) so loss is assistant-only
   automatically (no generation-tag template needed). Train on trajectories/sft/training_data_sharegpt.json
   (720 ex), hyperparameters in sft-runbook.md (3 epochs, ctx 8192). plain transformers+TRL+PEFT
   (no Unsloth). gemma-4 chat template ACCEPTS system role natively (<|turn>system).
6. [TODO] Export merged -> GGUF for LM Studio; then DPO (dpo-runbook.md) on the SFT ckpt.

6b. [DONE] SFT pipeline smoke (2 steps) PASSED: loss 6.47->3.93, acc 0.41->0.58, adapter saved.
    Completion-only masking VERIFIED: loss target = assistant action (18-121 tok), prompt masked.
    TWO MORE OPERATIONAL RULES learned: (c) set TORCHDYNAMO_DISABLE=1 + SFTConfig torch_compile=False
    - gemma-4 @use_kernelized_func triggers TorchInductor which HANGS (41min, 16 compile workers,
      stuck at step 0) on top of the custom Triton MoE kernels; force eager. (d) batch_size=1 -
      the 262144 vocab makes logits the bottleneck (~vocab*seq*2B x2 for grad); batch 2 @ 8192
      ~= 17GB logits -> OOM. batch 1 + grad_accum 8 keeps effective batch 8. First training step is
      slow (~11min one-time backward/LoRA-kernel autotune, then disk-cached); warm steps ~seconds.
    Run the full SFT: python -m model_lab.gemma4_moe_fused.train_sft --output .models/gemma-4-19B-REAP-sft

## Risks status
- [CLEARED] 5090/sm_120 kernels - correct.
- [CLEARED] transformers 5.5 vs repo v4 - only OutputRecorder shim + the 2-override v5 quantizer needed; load works.
- [OPEN] PEFT LoRA on the fused experts (patch_lora_config) under this PEFT version - next to verify.
- [OPEN] Unsloth integration (fallback: plain transformers+PEFT+bnb, no Unsloth).
- 5090 kernel speed acceptable.
