# Case study: making a pruned gemma-4 MoE QLoRA-trainable on one 32 GB GPU

A complete account — the problem, how we found the *real* problem, the solution space, the
solution we crafted, the code we wrote, and the tests we built to prove every piece. Written so a
human can follow not just *what* the fix is but *how it was arrived at*, including the wrong turns,
because the wrong turns are where most of the learning is.

The terse versions live in `moe-4bit-tutorial.md` (how-to) and `moe-4bit-agent-playbook.md` /
`moe-4bit-agent-checklist.md` (for an AI agent). This file is the long story.

---

## 0. The goal and the setup

We are training an open-weights model to behave as a Recursive Language Model (RLM) orchestrator:
given a query and a large context it cannot see directly, write Python in a REPL, query sub-LLMs,
and assemble an answer. The student is a **REAP-pruned gemma-4 26B-A4B**, cut to ~19B by dropping
experts (`gemma-4-19B-A4B-text-REAP`, 96 experts, 30 layers, hidden 2816, MoE intermediate 704,
vocab 262144). We had:

- A verified-correct **SFT dataset** (720 per-step trajectories).
- An **RTX 5090** (Blackwell, sm_120, 32 GB) in WSL2; a separate Windows install of Unsloth Studio.
- A plan: SFT the student, then DPO it.

The student existed on disk as GGUF (for LM Studio inference) and, as we eventually found, as HF
safetensors in the REAP output tree. That distinction turns out to matter a lot.

## 1. The symptom

Loading the model to fine-tune produced:

```
Some modules are dispatched on the CPU or the disk. Make sure you have enough GPU RAM to fit
the quantized model. ... set llm_int8_enable_fp32_cpu_offload=True ...
```

The facts that made this *confusing*:
- QLoRA / 4-bit was already selected.
- The GPU was empty: 29 GB free of 32.
- Lowering the context length changed nothing.
- The model loaded fine in LM Studio and rendered fine on the Hugging Face website.

A ~19B model in 4-bit should be ~10-11 GB. Why does it overflow a 32 GB card?

## 2. Diagnosis, part 1 — ruling out the easy answers

The first instinct ("it's loading in 16-bit, not 4-bit") was wrong: QLoRA was confirmed on, and
`nvidia-smi` showed the card almost entirely free, so it wasn't "something else is hogging memory."

The second instinct ("reduce context length") is a category error worth stating clearly: context
length and batch size control **activation** memory *during* a training step. The error fires at
**load time**, before any activation exists. The thing overflowing is **weights**. No
activation-side knob can move a weights-side floor.

### The Unsloth Studio detour (and a useful red herring)

We briefly believed Unsloth Studio could train directly on the GGUF. It cannot. Checking Unsloth's
own documentation settled it: *"GGUF format models are excluded from training — they are inference
only."* The matching error signature, if you try, is:

```
OSError: config file at '….gguf' is not a valid JSON file
```

That is the HF/transformers loader being handed a binary GGUF where it expects a `config.json`.
LM Studio loads GGUF fine because llama.cpp reads all metadata from inside the GGUF; the HF
*training* stack needs a real HF directory. So: **train on HF safetensors, never GGUF.** This was a
detour, but it taught the GGUF-vs-HF distinction that mattered later.

## 3. Diagnosis, part 2 — the real root cause

The decisive move was to stop theorizing and **look at the tensors**. Reading the safetensors
header (no weight load) showed the experts are not `nn.Linear` layers but **fused 3-D
`nn.Parameter`s**:

```
model.layers.0.experts.gate_up_proj   shape [96, 1408, 2816]   bf16
model.layers.0.experts.down_proj      shape [96, 2816,  704]   bf16
```

And bitsandbytes 4-bit quantization works by **replacing `nn.Linear` modules with `Linear4bit`**.
A bare 3-D `nn.Parameter` is not an `nn.Linear`, so bnb walks straight past it. The experts stay
bf16 regardless of the "load_in_4bit" switch.

The arithmetic made it concrete:

```
per layer:  96·1408·2816 (gate_up) + 96·2816·704 (down) ≈ 571 M params
× 30 layers ≈ 17.1 B params ≈ 34 GB in bf16  =  88% of the whole model
```

34 GB of unquantizable weights on a 32 GB card → `device_map="auto"` spills them to CPU/disk.
*That* is the error. We confirmed this is not tool-specific: even in transformers 5.5 the experts
are raw `nn.Parameter`s (its "fused MoE kernels" are a *speed* optimization, not quantization), and
Unsloth's own gemma-4 guide states the matching number: *"31B QLoRA works with 22 GB and 26B-A4B
LoRA needs >40 GB"* — the dense 31B quantizes; the A4B MoE does not.

Root cause in one line: **MoE memory is dominated by experts; experts are not `nn.Linear`;
therefore the off-the-shelf 4-bit path silently skips ~all of the model.**

## 4. The solution space

Three real options, each with a different cost:

1. **Rent a 48 GB+ cloud GPU.** The bf16 experts (34 GB) fit, QLoRA the rest. Cleanest, but off-box
   and recurring.
2. **Prune harder.** Re-run REAP at higher compression so the bf16 experts fit in 32 GB. Local, but
   degrades quality and invalidates the DPO pairs already built against the 96-expert model.
3. **Port a fused-MoE 4-bit technique** so the experts *become* quantizable. Local, keeps the model,
   but it is real engineering.

We chose **(3)**. The enabling fact: a reference implementation already exists —
`woct0rdho/transformers-qwen3-moe-fused` (Apache-2.0) — which quantizes fused MoE experts for
**Qwen3** MoE. The task became *porting* it to gemma-4.

## 5. Understanding the reference

The repo provides three model-agnostic pieces we could reuse unchanged:

- `MoeFusedLinear` — an `nn.Module` wrapping a 3-D weight `(num_experts, out, in)` whose
  `forward(input, m_offsets)` calls a Triton **grouped-GEMM** kernel (the efficient batched
  expert matmul).
- `MoeFusedLinear4bit` — the same, but the weight is a bitsandbytes `Params4bit`; its forward
  dequantizes then runs the grouped GEMM.
- `get_expert_offsets_and_idx(selected_experts, E)` — sorts tokens by expert for coalesced access.
- `patch_lora_config()` — registers a custom PEFT layer (`LoraMoeFusedLinear`) so LoRA can wrap the
  fused experts (frozen 4-bit base + trainable bf16 stacked adapters).
- A bitsandbytes quantizer patch — but written for **transformers 4**, which mattered (see §7).

## 6. Why gemma-4 was the easy case

`MoeFusedLinear` stores its weight as exactly `(E, out, in)`. Qwen3 checkpoints store experts
*separately per expert*, so the repo has to un-fuse/re-fuse them. **gemma-4 is already in
`(E, out, in)` layout.** So the entire "conversion" collapses to a **key rename** —
`experts.gate_up_proj` → `experts.gate_up_proj.weight` (the tensor now lives in a module as
`.weight`) — with the values untouched. The only architectural differences: gemma **fuses gate+up**
into one tensor (so `.chunk(2)` after the first matmul) and uses `gelu_pytorch_tanh`.

## 7. Crafting the solution

Four parts. Each was small; the difficulty was in *finding* the right small thing.

### 7.1 The fused experts module

Subclass `Gemma4TextExperts`, replace the two bare `Parameter`s with two `MoeFusedLinear`
(`gate_up`: H→2I, `down`: I→H), and re-implement the forward as the canonical fused MoE:
expand each token to its K experts → sort by expert → grouped-GEMM `gate_up` → `.chunk(2)` →
`act(gate)*up` → grouped-GEMM `down` → unsort → weight by the router's top-k weights → sum over K.

Injection by **rebinding the class global** before `from_pretrained`:
`modeling_gemma4.Gemma4TextExperts = Gemma4MoeFusedExperts`. The decoder layer resolves that name
at construction, so every MoE layer picks up the fused version. A subtlety we had to discover:
transformers 5.5 wraps the expert class with an `@use_experts_implementation` decorator that
replaces `forward` with a dispatcher and `__init__` with one that stashes `self.config`. Because
our subclass defines its **own** `forward`, it bypasses the dispatcher cleanly — but we set
`self.config = config` in `__init__` so nothing downstream that reads it breaks.

### 7.2 The checkpoint rename

A small script reads each safetensors shard, appends `.weight` to keys ending in
`.experts.gate_up_proj` / `.experts.down_proj`, copies all other files verbatim, and rewrites the
index `weight_map`. Pure rename — 60 keys for 30 layers.

### 7.3 The transformers-5.5 quantizer (the one genuinely tricky part)

The reference quantizer patch targets transformers-4 internals (`bnb_keys`,
`create_quantized_param`) that **no longer exist in v5**. We could not downgrade — gemma-4 modeling
only ships in transformers 5. So we read v5's `Bnb4BitHfQuantizer` and found the refactor is
actually *cleaner*, hinging on two facts:

1. `param_needs_quantization(model, param_name)` drives **both** the per-param quantize op **and**
   `param_element_size` (which returns 0.5 bytes for quantized params). That second consumer is the
   **device-map planner**. So teaching this one predicate to recognize the fused 4-bit layer fixes
   *both* the real quantization *and* the offload — the planner now sizes the experts as nf4
   (~8.5 GB) instead of bf16 (~34 GB).
2. v5's per-param quantize op, `Bnb4bitQuantize.convert`, is **generic**:
   `Params4bit(value, **old_value.__dict__).to(device)`, located via `get_module_from_name` /
   `get_parameter_or_buffer`, with no assumption the module is a `Linear4bit`. Our fused 4-bit
   layer's weight already *is* a `Params4bit`, and bnb quantizes 3-D tensors. So the quantize op
   needs **zero changes**.

The whole v5 adaptation therefore reduced to **two method overrides**: `param_needs_quantization`
(also accept the fused 4-bit type) and `_process_model_before_weight_loading` (after the stock
`nn.Linear → Linear4bit` pass, also swap `MoeFusedLinear → MoeFusedLinear4bit`).

### 7.4 Compatibility shims

The upstream repo imports `OutputRecorder` from `transformers.utils.generic`; in v5 it moved to
`transformers.utils.output_capturing`. We re-bind it into the old location before importing the
repo — a one-line shim, not a fork. (Rule of thumb: when porting v4 code to v5, expect a few moved
symbols; re-bind, don't fork.)

## 8. The work — the package

```
gemma4_moe_fused/
  _kernels.py     re-export woct0rdho's MoeFusedLinear/MoeFusedLinear4bit/sort helper + the shim
  modular.py      Gemma4MoeFusedExperts (fused forward) + patch_gemma4_experts()
  quantizer.py    patch_bnb_quantizer_v5() — the 2 Bnb4BitHfQuantizer overrides
  convert.py      checkpoint key rename -> fused layout
  verify_load.py  / verify_lora.py  — the test gates below
  train_sft.py    the SFT runner
```

About 5 small source files plus throwaway verification scripts. Reuse-to-new-code ratio was high by
design: the kernels, the 4-bit layer, and the LoRA layer are all upstream and unchanged.

## 9. The testing — proving every layer in isolation

The discipline that kept this tractable: **each stage has a cheap test that gates the next.** The
kernels, the forward math, the 4-bit load, and the backward are four independent things that can
each break for unrelated reasons. Testing them together turns a 10-minute fix into a 2-hour guess.

| Gate | What it proves | Test built | Result |
|---|---|---|---|
| G0 forward kernel | Triton grouped-GEMM works on sm_120 | run repo's `test_moe_fused_linear.py` | PASS (max_atol ~0.03) |
| G0 backward kernel | grad_dx / grad_dw work on sm_120 | run repo's `test_moe_fused_linear_bwd.py` | PASS (grad_weight exact) |
| G1 forward parity | fused experts == reference math | fused vs inline naive loop, shared weights | **max_abs_diff = 0** |
| G2 checkpoint rename | keys map to the fused module | run `convert.py`, count renames | 60 keys, 11 shards |
| G3 4-bit load | experts quantized, fits, no offload | `verify_load.py`: assert types/devices/VRAM/logits | **60 fused-4bit, 11.2 GB, all cuda:0, finite** |
| G4 LoRA backward | gradients flow through expert grouped-GEMM | `verify_lora.py`: apply LoRA, fwd+bwd, check grad | 60 expert-LoRA, 375 M trainable, grad OK |
| G5 SFT smoke | full pipeline end-to-end | `train_sft.py --max-steps 2` | loss 6.47→3.93, adapter saved |
| (extra) masking | loss targets the assistant action only | tokenize prompt vs full, compare to completion | completion = assistant action; prompt masked |

The most important early test was **G0 on the actual GPU**. The 5090 is Blackwell; woct0rdho's
kernels were tuned for 3090/4090. Had they failed on sm_120, the whole local approach was dead and
we'd have gone to cloud — so we ran it *before writing any integration*. (The wall of
`out of resource: shared memory, Required ~141 KB, Hardware limit 101376` lines during that test are
**benign** — Triton's autotuner pruning oversized tile configs for the 5090's smaller shared-memory
budget and keeping the ones that fit.)

## 10. The debugging detours — four rules, each learned by failing

The happy path above hides four real failures encountered while standing the pipeline up. Each one
became a permanent rule baked into `train_sft.py`.

1. **Backward OOM → gradient checkpointing is mandatory.** The first LoRA backward died with
   `out of memory at … ops.cu`. Cause: without checkpointing, the dequantized expert weights for
   all 30 layers (~34 GB) are retained for backward. Fix:
   `prepare_model_for_kbit_training(use_gradient_checkpointing=True)` +
   `gradient_checkpointing_enable(use_reentrant=False)` — recompute each layer's experts on the
   fly, freeing them between layers.

2. **`CUDA driver error: device not ready` → never use `expandable_segments`.** While chasing the
   OOM we had added `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. It produced a deferred async
   CUDA fault in the bnb/Triton path. To prove the kernels themselves were innocent we re-ran the
   isolated backward kernel test on the 5090 (it passed), confirming the allocator setting was the
   culprit. Removing it fixed the run. (`CUDA_LAUNCH_BLOCKING=1` was used to localize the fault.)

3. **Silent 41-minute hang → disable torch.compile.** The first real `train_sft` run sat at step 0
   for 41 minutes holding the whole GPU. Investigation found it was *not* OOM-killed — the process
   was alive with **16 TorchInductor compile workers** spawned. gemma-4's `@use_kernelized_func`
   triggers `torch.compile`, which hangs on top of the custom Triton MoE kernels. Fix:
   `TORCHDYNAMO_DISABLE=1` (before importing torch) + `torch_compile=False` — force eager; the
   kernels are already Triton and need no inductor. (We killed the hung process and confirmed the
   GPU freed before retrying — leaked GPU memory was itself a trap.)

4. **Logit-memory OOM → batch 1 + a length filter.** With a 262144-token vocab, the logits are the
   memory bottleneck: `vocab × seq × 2 bytes`, doubled for the gradient. At batch 2 / 8192 ctx
   that is ~17 GB just for logits. Dropping to **batch 1** (grad-accum 8 to keep effective batch 8)
   fixed the steady case, but a single very long example still threatened an OOM mid-run. Measuring
   the real token lengths (median 882, **max 7056** — higher than a char-based estimate suggested)
   showed a handful of deep-trajectory steps were the danger. Since completions are tiny (median 66
   tokens — all the length is in the re-embedded history prompt), we added a **pre-filter that drops
   examples over `max_length`** rather than truncating (truncation could cut the short completion,
   which is the training target), and set `max_length=3072` (drops ~4%). We also switched to
   **step-30 checkpointing** so any future crash costs ≤30 steps, not the whole run.

The pattern across all four: a confusing top-level symptom (OOM, "device not ready", a hang) whose
real cause was one layer down, found by **isolating the suspected component** (re-run the kernel
test alone; check whether the process is actually dead; read the process tree for compile workers;
measure the real token lengths) rather than tweaking blindly.

## 11. Results

The model that would not load now trains on the 5090:

- Experts: **34 GB bf16 → ~8.5 GB nf4**; whole model loads at **11.2 GB**, entirely on-GPU, no
  offload.
- QLoRA: **375 M trainable (1.9%)** across attention, dense MLP, and the fused experts.
- Forward math exact; forward+backward verified; SFT smoke trained (loss fell, adapter saved) with
  completion-only loss confirmed on the assistant action.
- Full 3-epoch SFT run launched (270 optimizer steps, ~48 s/step, ETA ~3.5 h) with the four rules
  applied and periodic checkpointing.

Stack of record: transformers 5.5.0, torch 2.10.0+cu128, triton 3.6.0, bitsandbytes 0.49.2,
peft 0.19.1, trl 0.24.0; RTX 5090 (sm_120, 32 GB).

## 12. Lessons

- **Look at the bytes before theorizing.** The entire diagnosis turned on reading a safetensors
  header and one multiplication. Hours of "is it 16-bit? is it the context length?" dissolved the
  moment we saw the expert shapes.
- **Know which memory you're fighting.** Weights vs activations vs logits vs allocator-reserved are
  four different budgets with four different knobs. The original offload was weights; the later OOM
  was logits; the "device not ready" was the allocator. Mislabeling any one sends you to the wrong
  knob.
- **Port difficulty is mostly checkpoint layout.** gemma-4 already storing experts as `(E,out,in)`
  turned a "real conversion" into a "rename." Always check the layout first.
- **Newer isn't always harder.** transformers 5's quantizer refactor *removed* the v4 hooks the
  reference relied on, but its replacement reduced our work to two method overrides. Read the new
  API before assuming you must reproduce the old one.
- **Gate every layer.** Four independent failure surfaces (kernels, math, load, backward) plus four
  operational traps (checkpointing, allocator, compile, logits) — the only reason this converged is
  that each was isolated and tested on its own, on the actual target GPU, before being stacked.
