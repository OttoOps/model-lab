# Tutorial: making a fused-MoE model 4-bit QLoRA-trainable on a single GPU

This is the story and the how-to of getting a pruned **gemma-4 19B A4B (MoE)** model to
QLoRA-fine-tune on a single 32 GB RTX 5090, after it refused to even load. It is written to be
read top to bottom by a human who wants to understand both *why* the standard tools failed and
*how* the fix is built. The companion `moe-4bit-agent-playbook.md` is the terse, procedural
version for an AI agent.

---

## 1. The symptom

Loading the model for QLoRA training (4-bit base + LoRA adapters) produced:

```
Some modules are dispatched on the CPU or the disk. Make sure you have enough GPU RAM
to fit the quantized model. ... set llm_int8_enable_fp32_cpu_offload=True ...
```

QLoRA was selected. The GPU was empty (29 GB free of 32). Reducing the context length did
nothing. The model "opened fine" in LM Studio and on the Hugging Face site. So why does a
4-bit load of a ~19B model overflow a 32 GB card?

## 2. The root cause: MoE experts are not `nn.Linear`

Mixture-of-Experts models store the expert FFNs as **fused 3D tensors**, not as `nn.Linear`
layers. Inspecting the checkpoint (read the safetensors header, do not load weights):

```
model.layers.0.experts.gate_up_proj   shape [96, 1408, 2816]   bf16
model.layers.0.experts.down_proj      shape [96, 2816, 704]    bf16
```

These are `nn.Parameter`s of shape `(num_experts, out_features, in_features)`, driven by a
custom batched matmul (a Python `for` loop over experts in stock transformers).

**bitsandbytes 4-bit quantization works by replacing `nn.Linear` modules with `Linear4bit`.**
A bare 3D `nn.Parameter` is not an `nn.Linear`, so bnb walks straight past it. The experts
**stay in bf16** no matter what the "load_in_4bit / QLoRA" switch says.

Now the arithmetic. Per layer the experts hold:

```
gate_up: 96 × 1408 × 2816 = 380.6M params
down:    96 × 2816 ×  704 = 190.3M params
                    total ≈ 571M params/layer
```

Across 30 layers that is **~17.1B params = ~34 GB in bf16** — and that is **88% of the whole
model**. 34 GB alone exceeds the 32 GB card, before attention, embeddings, LoRA, or one byte
of activations. So `device_map="auto"` does the only thing it can: it spills the unquantizable
experts to CPU/disk. That is the error.

This is not specific to one tool. It is true even in transformers 5.5, whose "fused MoE
kernels" are a *speed* optimization (avoiding the Python expert loop) and do nothing about
quantization. Unsloth's own gemma-4 guide states the matching fact: "31B QLoRA works with
22 GB and **26B-A4B LoRA needs >40 GB**" — the dense 31B quantizes; the A4B MoE does not.

Two dead ends worth naming so you don't chase them:

* **"Train on the GGUF."** Unsloth Studio (and the HF training stack) cannot train on GGUF —
  GGUF is inference-only there. The classic tell is `OSError: config file at '…​.gguf' is not a
  valid JSON file`: the HF loader was handed a binary GGUF where it expected `config.json`.
* **"Lower the context length / batch size."** Those touch *activation* memory during a step.
  The 34 GB floor is *weights*, present before any activation exists. They cannot help.

## 3. The fix in one sentence

Replace the bare 3D expert `Parameter`s with a module type that bitsandbytes *can* quantize and
that has a real GPU kernel — a **fused grouped-GEMM linear** — and teach the transformers-5.5
loader to quantize it. Then the 34 GB of experts become ~8.5 GB of nf4 and the whole model fits.

The grouped-GEMM kernels and the quantizable layer already exist, written by **woct0rdho** in
`transformers-qwen3-moe-fused` (Apache-2.0) for Qwen3-MoE. The job is to *port* them to gemma-4.

### Why gemma-4 is the easy case

woct0rdho's `MoeFusedLinear` stores its weight as exactly `(num_experts, out, in)`. Qwen3
checkpoints store experts *separately per expert*, so his code has to un-fuse/re-fuse them.
**gemma-4 is already in `(E, out, in)` layout** — identical to what `MoeFusedLinear` wants. So
the entire "conversion" is a **key rename**: `experts.gate_up_proj` →
`experts.gate_up_proj.weight` (because the tensor now lives inside a module as `.weight`). The
tensor values are untouched. The only real architectural difference is that gemma **fuses
gate+up** into one tensor (so you `.chunk(2)` after the first matmul) and uses `gelu_pytorch_tanh`.

## 4. Building it, stage by stage (each stage is independently verified)

The whole thing is ~5 small files plus three throwaway verification scripts. The discipline that
made this tractable: **prove each layer in isolation before stacking the next one.** Every stage
below has a cheap test that gates the next.

### Stage 0 — De-risk the kernels on your GPU *first*

The 5090 is Blackwell (sm_120); woct0rdho's kernels were tuned for 3090/4090. Before writing a
line of integration, run the repo's own kernel tests on your card:

```
PYTHONPATH=/path/to/transformers-qwen3-moe-fused python test_moe_fused_linear.py      # forward
PYTHONPATH=/path/to/transformers-qwen3-moe-fused python test_moe_fused_linear_bwd.py  # backward
```

Both passed on the 5090 (forward `max_atol≈0.03`, backward `grad_weight` exact). The wall of
`Autotuning failed with out of resource: shared memory, Required ~141KB, Hardware limit 101376`
lines are **benign** — Triton's autotuner is *pruning* tile configs sized for the 4090's larger
shared-memory budget and keeping the ones that fit the 5090's 99 KB. If these tests fail, stop —
the local approach is dead and you should rent a 48 GB+ GPU instead.

### Stage 1 — The fused experts module (forward parity)

Subclass the model's expert class, swap the two bare `Parameter`s for two `MoeFusedLinear`, and
re-implement the forward as: expand each token to its K experts → sort tokens by expert →
grouped-GEMM `gate_up` → `.chunk(2)` → `act(gate)*up` → grouped-GEMM `down` → unsort → weight by
the router's top-k weights → sum over K. (See `src/model_lab/gemma4_moe_fused/modular.py`.)

Inject it by **rebinding the class global** before `from_pretrained`:
`modeling_gemma4.Gemma4TextExperts = Gemma4MoeFusedExperts`. The decoder layer looks up that
name at construction time, so every MoE layer picks up the fused version. Because your subclass
defines its own `forward`, it cleanly bypasses transformers-5.5's `@use_experts_implementation`
dispatcher wrapper.

**Gate:** compare the fused forward against an inline naive expert loop with shared weights.
We got `max_abs_diff = 0`.

### Stage 2 — Rename the checkpoint keys

A tiny script reads each safetensors shard, appends `.weight` to any key ending in
`.experts.gate_up_proj` / `.experts.down_proj`, copies everything else verbatim, and rewrites the
index. Pure rename (gemma is already fused-layout). 60 keys for 30 layers. (See
`src/model_lab/gemma4_moe_fused/convert.py`; output `.models/gemma-4-19B-REAP-fused`.)

### Stage 3 — Teach transformers 5.5 to quantize the fused layer

This is the only genuinely fiddly part, because transformers **5** refactored the load-time
quantization path away from the v4 internals woct0rdho's patch targets (`bnb_keys`,
`create_quantized_param` — both gone). But v5 turns out to be *cleaner*. Two facts:

1. `Bnb4BitHfQuantizer.param_needs_quantization(model, param_name)` drives **both** the per-param
   quantize op **and** `param_element_size` (which returns 0.5 bytes for quantized params). That
   second one is what the **device-map planner** uses to size the model. So making this method
   recognize the fused 4-bit layer fixes *both* the actual quantization *and* the offload — the
   planner now counts the experts as nf4 (~8.5 GB) instead of bf16 (~34 GB).
2. v5's per-param quantize op, `Bnb4bitQuantize.convert`, is **generic**: it does
   `Params4bit(value, **old_value.__dict__).to(device)` via `get_module_from_name` /
   `get_parameter_or_buffer`, with no assumption that the module is a `Linear4bit`. Our fused
   4-bit layer's weight already *is* a `Params4bit`, and bnb quantizes 3D tensors fine. So the
   quantize op needs **zero changes**.

So the whole v5 adaptation is **two method overrides** (`src/model_lab/gemma4_moe_fused/quantizer.py`):
`param_needs_quantization` (also accept the fused 4-bit layer) and
`_process_model_before_weight_loading` (after the stock `nn.Linear → Linear4bit` pass, also swap
`MoeFusedLinear → MoeFusedLinear4bit`).

One compatibility shim is also needed: `OutputRecorder` moved from `transformers.utils.generic`
to `transformers.utils.output_capturing` between v4 and v5; the upstream repo imports it from the
old path, so we re-bind it before importing the repo (`src/model_lab/gemma4_moe_fused/_kernels.py`).

**Gate:** load the fused checkpoint in 4-bit with `device_map={"":0}` and assert: experts are now
the 4-bit fused type, **all** params on `cuda:0` (no offload), VRAM well under 32 GB, finite
logits. We got **60 fused-4bit modules, 11.2 GB, all on GPU, finite logits.** The original
"dispatched on CPU/disk" error is gone.

### Stage 4 — LoRA on the experts, and a backward pass

woct0rdho's `patch_lora_config()` registers a custom PEFT module (`LoraMoeFusedLinear`) that wraps
the frozen 4-bit expert base with trainable bf16 `MoeFusedLinear` adapters (LoRA A and B, stacked
per expert). Because our fused forward already passes the sort offsets (`m_offsets`) down to the
sublayers, the generic adapter forward works without the Qwen-specific fast-LoRA patch.

This stage surfaced the **two operational rules** that cost the most to learn:

* **Gradient checkpointing is mandatory.** Without it, the dequantized expert weights for all 30
  layers (~34 GB) are kept alive for the backward pass → OOM (`out of memory at … ops.cu`). Turn
  it on (`prepare_model_for_kbit_training(use_gradient_checkpointing=True)` +
  `gradient_checkpointing_enable(use_reentrant=False)`); the gemma decoder layer is already a
  `GradientCheckpointingLayer`, so each layer's experts are dequantized, used, and freed one at a
  time.
* **Do NOT set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.** It produced
  `CUDA driver error: device not ready` (a deferred async fault) in the bnb/Triton path. Removing
  it fixed the run. It was a red herring I added while chasing the OOM.

Also benign: PEFT warns `Unsupported layer type 'MoeFusedLinear4bit' encountered`. That comes from
a stats helper that does not recognize the type; the *actual* adapter dispatch goes through PEFT's
`_custom_modules` map (registered by `patch_lora_config`) and `isinstance`-matches the subclass, so
the experts do get wrapped. Ignore the warning.

**Gate:** apply LoRA, run forward+backward on a few tokens, confirm a gradient reaches an
expert-LoRA parameter. We got **60 expert-LoRA modules, 375 M trainable (1.9%)**, backward OK.
(A `grad_norm = 0` on a `lora_A` at step 1 is *expected* — `lora_B` is zero-initialized, so on the
first step the gradient lands on `lora_B`, not `lora_A`.)

### Stage 5 — The SFT run

Plain `transformers + TRL + PEFT` (no Unsloth — that is an optimization to add later, not a
dependency). The training data is per-step trajectories, each exactly `(system, user,
assistant)`; map them to TRL's **prompt/completion** format (`prompt=[system,user]`,
`completion=[assistant]`) so the loss is computed **only on the assistant action** automatically,
without needing a chat template with `{% generation %}` tags. The gemma-4 chat template accepts
the `system` role natively. Hyperparameters live in `sft-runbook.md`. See
`src/model_lab/gemma4_moe_fused/train_sft.py`.

## 5. The mental model to keep

* MoE memory is dominated by experts; experts are not `nn.Linear`; therefore the off-the-shelf
  4-bit path silently skips ~all of the model. Everything else follows from that one fact.
* The fix is *mechanical*, not magical: give the experts a quantizable module with a real kernel,
  then make the loader's "does this param get quantized?" predicate say yes. That predicate also
  silently controls the device-map sizing, which is why fixing it makes the offload disappear.
* Port-to-a-new-architecture difficulty is mostly about checkpoint layout. If the model already
  stores experts as `(E, out, in)` (gemma-4 does), it is a rename. If it stores them per-expert
  (Qwen3 does), it is a real conversion.
* Verify every layer in isolation with a cheap test. The kernels, the forward math, the load, and
  the backward are four independent things that can each break for unrelated reasons; testing them
  together turns a 10-minute fix into a 2-hour guessing game.

## 6. File map

```
gemma4_moe_fused/
  _kernels.py     re-exports woct0rdho's MoeFusedLinear / MoeFusedLinear4bit / sort helper;
                  + the OutputRecorder v5 compat shim
  modular.py      Gemma4MoeFusedExperts (fused forward) + patch_gemma4_experts()
  quantizer.py    patch_bnb_quantizer_v5() — the 2 Bnb4BitHfQuantizer overrides
  convert.py      checkpoint key rename -> fused layout
  verify_load.py  Stage-3 gate (4-bit load fits, no offload, finite logits)
  verify_lora.py  Stage-4 gate (LoRA + backward, grads reach experts)
  train_sft.py    Stage-5 SFT runner
docs/
  moe-4bit-port.md          living design/status doc
  moe-4bit-tutorial.md      this file
  moe-4bit-agent-playbook.md  the agent version
  moe-4bit-agent-checklist.md decision/verification gates
```
