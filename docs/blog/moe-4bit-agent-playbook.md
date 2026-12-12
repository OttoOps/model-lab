# Agent playbook: port fused-MoE 4-bit QLoRA to a new MoE architecture

Audience: an autonomous coding agent (Claude Opus class). Goal: make a Mixture-of-Experts model
QLoRA-trainable on a single GPU when stock bitsandbytes refuses to quantize its experts and the
model overflows VRAM / offloads to CPU/disk. This is the generalized procedure; the gemma-4 19B
case is the worked example. Optimize for: verify-in-isolation, fail fast, exact error signatures.

## 0. Recognize that this playbook applies

Trigger signals (any of):
- `Some modules are dispatched on the CPU or the disk` when loading an MoE model in 4-bit, on a
  GPU that should be big enough for a 4-bit model of that param count.
- A 4-bit load uses far more VRAM than `0.5 bytes × params` predicts.
- `config._experts_implementation` / `Gemma*Experts` / `*MoeSparse*` / 3D `experts.*` tensors.
- `OSError: config file at '….gguf' is not a valid JSON file` (someone tried to train on a GGUF;
  GGUF is inference-only for the HF/Unsloth training stack — not this playbook's fix, but the same
  underlying "you can't train this as-is" situation).

Root cause to confirm (do this, do not assume): the experts are stored as bare 3-D `nn.Parameter`
of shape `(num_experts, out, in)`, NOT `nn.Linear`. bitsandbytes only converts `nn.Linear ->
Linear4bit`, so the experts stay in compute dtype (bf16) and dominate memory.

```python
# Confirm via the safetensors header (no weight load):
import json, struct

with open(shard0, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(n))
# look for keys like "...experts.gate_up_proj" / "...experts.down_proj" with 3-D shape, bf16
```

Memory math to quote back: `sum(expert_tensor.numel()) × 2 bytes`. If that exceeds (GPU_GB −
~6 GB headroom), the experts MUST be quantized; context-length / batch-size cannot help (those are
activation memory; this is weights). Cross-check against the vendor's own fine-tuning guide if it
exists (e.g. Unsloth: "A4B LoRA needs >40GB").

## 1. Get a reference implementation

`woct0rdho/transformers-qwen3-moe-fused` (Apache-2.0). Clone it. Model-agnostic, REUSE AS-IS:
- `qwen3_moe_fused.modular_qwen3_moe_fused.MoeFusedLinear` — `nn.Module` over a 3-D weight
  `(E, out, in)`; `forward(input, m_offsets)` = Triton grouped GEMM.
- `qwen3_moe_fused.kernels.indexing.get_expert_offsets_and_idx(selected_experts, E)` ->
  `(m_offsets, sort_idx, inv_sort_idx)`.
- `qwen3_moe_fused.quantize.layer.MoeFusedLinear4bit` — `Params4bit` weight; forward = dequant ->
  grouped GEMM.
- `qwen3_moe_fused.quantize.quantizer` — bnb quantizer hooks (v4-targeted; you may need to re-do
  for transformers 5 — see step 4).
- `qwen3_moe_fused.lora` — `LoraMoeFusedLinear` + `patch_lora_config()` (PEFT custom module).

Note the repo "mainly supports Transformers 4". On Transformers 5 you will re-implement the
quantizer hook and add small shims. The kernels themselves are version-independent.

## 2. GATE 1 — kernels work on THIS GPU (do before writing anything)

Run the repo's own tests from the repo dir with `PYTHONPATH=.`:
```
python test_moe_fused_linear.py        # forward grouped GEMM + nf4
python test_moe_fused_linear_bwd.py    # backward dx + dw
```
Pass = the `True` lines + small rtol/atol. `Autotuning failed with out of resource: shared memory,
Required ~N, Hardware limit M` lines are BENIGN (autotuner pruning oversized tile configs for your
SM's smem budget; a valid config is still chosen). FAIL on a new GPU arch (e.g. sm_120 Blackwell)
= stop and escalate to a bigger rented GPU; do not proceed.

## 3. Write the fused experts module (per-architecture)

Find the model's expert class and decoder usage:
```
grep -n "class .*Experts\|gate_up_proj\|down_proj\|self.experts\|self.router" modeling_<arch>.py
```
Determine: expert tensor names + shapes, whether gate&up are FUSED (one `(E,2I,H)` tensor → one
`MoeFusedLinear`, then `.chunk(2)`) or SEPARATE (two tensors → two `MoeFusedLinear`); the
activation fn; how the decoder calls experts (signature + whether hidden is `(M,H)` flat or
`(B,S,H)`); how the router returns top-k indices/weights.

Subclass the expert class. Replace the bare `Parameter`s with `MoeFusedLinear(in, out, E)` of the
matching shape. Re-implement forward as the canonical fused MoE:
```python
M, H = hidden.shape
K = top_k_index.shape[-1]
x = hidden.unsqueeze(1).expand(M, K, H).reshape(M * K, H)
sel = top_k_index.reshape(M * K)
m_offsets, sort_idx, inv = get_expert_offsets_and_idx(sel, num_experts)
x = x[sort_idx]
gate, up = self.gate_up_proj(x, m_offsets).chunk(2, -1)  # or two separate calls
x = act(gate) * up
x = self.down_proj(x, m_offsets)
x = x[inv].view(M, K, H)
return (x * top_k_weights.to(x.dtype).unsqueeze(-1)).sum(1).to(hidden.dtype)
```
Keep router + any dense/shared MLP untouched (router is tiny bf16; dense MLP is `nn.Linear` →
bnb quantizes it normally).

Inject by rebinding the module global BEFORE `from_pretrained`:
`modeling_<arch>.<ExpertsClass> = <YourFusedExperts>`. The decoder resolves the name at
construction. Defining your own `forward` bypasses any transformers-5 experts-interface dispatcher
(`@use_experts_implementation`). If that decorator stashes attributes (`self.config`, flags) that
other code reads, set `self.config = config` in your `__init__`.

GATE 2 — forward parity: compare your fused forward to an inline naive expert loop with SHARED
weights on tiny random inputs. Require near-zero diff.

## 4. Checkpoint layout: rename vs convert

Inspect whether the checkpoint experts are already `(E, out, in)` (then it is a pure key RENAME:
`...experts.X` -> `...experts.X.weight`, because the tensor now lives in a module as `.weight`) or
stored per-expert (then use the repo's `convert.py` to fuse). Write the new checkpoint to a new dir;
copy config/tokenizer/index verbatim, rewriting the index `weight_map` keys.

## 5. Quantizer hook — branch on transformers version

Inspect `transformers/quantizers/quantizer_bnb_4bit.py`:
- If `param_needs_quantization` exists and `bnb_keys` / `create_quantized_param` do NOT → you are on
  **transformers 5**. The load path is refactored and CLEANER. Override exactly two methods on
  `Bnb4BitHfQuantizer`:
  1. `param_needs_quantization(self, model, param_name)`: return
     `isinstance(module, (bnb.nn.Linear4bit, MoeFusedLinear4bit)) and name != "bias"`. This ALSO
     fixes `param_element_size` → 0.5 bytes → the device-map planner counts experts as nf4, so the
     offload disappears.
  2. `_process_model_before_weight_loading`: call the original (does `nn.Linear → Linear4bit`), then
     recursively swap remaining `MoeFusedLinear → MoeFusedLinear4bit` under `init_empty_weights()`,
     setting `new_module.source_cls = MoeFusedLinear` and `requires_grad_(False)`.
  The per-param quantize op (`Bnb4bitQuantize.convert`) is GENERIC over `Params4bit`
  (`Params4bit(value, **old.__dict__).to(device)`); NO change needed — your fused 4-bit layer's
  weight is already a `Params4bit`, and bnb quantizes 3-D tensors.
- If `bnb_keys` / `create_quantized_param` exist → transformers 4; use the repo's `patch_bnb_quantizer`
  closer to as-is.

Compat shims you may need (transformers moved things between v4/v5): `OutputRecorder` is now in
`transformers.utils.output_capturing` (re-bind into `transformers.utils.generic` before importing
the upstream repo). Add others as `ImportError`s surface — re-bind, don't fork.

GATE 3 — 4-bit load: load fused checkpoint with `BitsAndBytesConfig(load_in_4bit, nf4,
double_quant, bf16 compute)`, `device_map={"":0}`. Assert: N expert modules are `MoeFusedLinear4bit`;
`{p.device}` == `{cuda:0}` (NO cpu/disk); VRAM ≈ `0.5×params + overhead`; logits finite. If experts
still bf16/offloaded → your `param_needs_quantization` override did not take (check the class/method
name and that the patch ran before `from_pretrained`).

## 6. LoRA + training

`patch_lora_config()` registers `MoeFusedLinear -> LoraMoeFusedLinear` via PEFT `_custom_modules`
(isinstance-matches the 4-bit subclass). PEFT may warn `Unsupported layer type 'MoeFusedLinear4bit'`
— BENIGN (a stats helper; the real dispatch still wraps it). Target both attention/dense
(`q,k,v,o,gate,up,down` → `Linear4bit`, std PEFT) and the fused experts (`gate_up_proj`, `down_proj`
→ `LoraMoeFusedLinear`); give experts a smaller rank via `rank_pattern` (they are ~all the params).

TWO HARD RULES (each cost real debugging):
- **Gradient checkpointing is MANDATORY.** Else the dequantized experts (~all of the model) are
  retained across all layers for backward → OOM (`out of memory at … ops.cu`). Use
  `prepare_model_for_kbit_training(use_gradient_checkpointing=True)` +
  `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`.
- **Never set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** It causes
  `CUDA driver error: device not ready` (deferred async fault) in the bnb/Triton path.

GATE 4 — LoRA backward: apply LoRA, forward+backward on a few tokens, confirm a gradient reaches an
expert-LoRA param (it is not None). `grad_norm==0` on `lora_A` at step 1 is EXPECTED (`lora_B`
zero-init). If OOM here → gradient checkpointing is off. If `device not ready` → expandable_segments
is set, or re-run with `CUDA_LAUNCH_BLOCKING=1` to pin a real kernel fault.

Data/loss: if your SFT examples are single-turn `(system,user,assistant)`, map to TRL
**prompt/completion** (`prompt=[system,user]`, `completion=[assistant]`) for automatic
assistant-only loss without needing a `{% generation %}` chat template. Verify the chat template
accepts the `system` role (`tokenizer.apply_chat_template`).

## 7. Failure → cause quick map

| Symptom | Cause | Fix |
|---|---|---|
| `dispatched on CPU/disk` at load | experts unquantized (bf16) overflow | the whole port; check GATE 3 |
| `config file at '….gguf' is not valid JSON` | training stack handed a GGUF | use HF safetensors, not GGUF |
| kernel test fails on GPU | unsupported SM arch | rent 48GB+ GPU; abandon local |
| `out of memory at … ops.cu` in backward | no gradient checkpointing | enable it (use_reentrant=False) |
| `CUDA driver error: device not ready` | `expandable_segments` set / async kernel fault | unset it; CUDA_LAUNCH_BLOCKING=1 to localize |
| PEFT `Unsupported layer type` | benign stats helper | ignore |
| `ImportError OutputRecorder` (or similar) | transformers v4→v5 move | re-bind the symbol via shim |
| 4-bit load still huge / offloads | `param_needs_quantization` override didn't run | patch before from_pretrained; check names |

## 8. Stack that worked (record yours)

transformers 5.5.0, torch 2.10.0+cu128, triton 3.6.0, bitsandbytes 0.49.2, peft 0.19.1, trl 0.24.0;
RTX 5090 (sm_120, 32 GB). Result: gemma-4 19B-A4B, 34 GB bf16 experts → ~8.5 GB nf4, full model
loads at 11.2 GB, QLoRA (375 M trainable, 1.9%) trains with 8192 context and headroom.
