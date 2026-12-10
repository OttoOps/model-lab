# SFT data runbook (student = gemma-4-19B-A4B-text-REAP)

Goal: teach the pruned 19B student the RLM orchestration protocol (examine metadata,
write REPL code, interpret results, recurse, emit the answer) by behavior-cloning the
verified-correct teacher trajectories. SFT runs **first**; DPO (see `dpo-runbook.md`)
refines preferences on top of the SFT checkpoint.

## The data: one example PER STEP, not per trajectory

The RLM harness is **stateless**. At every orchestration step it rebuilds the entire
running transcript into the prompt and makes a fresh call shaped as:

    system: orchestrator system prompt
    user:   context metadata + step prompt (already re-embeds all prior code + REPL output)
    -> assistant: the next code block (or final answer)

So the faithful SFT unit is one `(system, user, assistant)` triple **per step** - exactly
the message list the model sees at inference - not one stitched multi-turn conversation.

> History (2026-05-30): the converter used to stitch each trajectory into a single
> mega-conversation. That (a) prepended a phantom `RLM_SYSTEM_PROMPT` the harness never
> sends, (b) re-appended the orchestrator system prompt every step (duplicate `system`
> turns), and (c) re-embedded each REPL output quadratically, producing consecutive
> same-role turns that the Gemma chat template rejects. `src/model_lab/rlm/convert_to_sft.py` now emits
> per-step triples instead. Do **not** reintroduce stitching.

## Step 1 - generate the SFT data

    python -m model_lab.rlm.convert_to_sft            # defaults results to trajectories/results/run_results.json

- Filters to verified-correct trajectories only (via `run_results.json`, `correct == True`).
- Writes `trajectories/sft/training_data.json` (messages format, with `source`/`step` keys)
  and `trajectories/sft/training_data_sharegpt.json` (ShareGPT, pure `conversations` - this
  is the file `train_sft.py` loads).
- Current output (blended KB+synthetic): **1003 per-step examples**. Token distribution
  (measured 2026-06-02): min 734, p50 1253, p95 2159, p99 3735, **max 6318**.
- `trajectories/` is gitignored; the data is a regenerable artifact, not committed.

### Verify before loading

    python - <<'PY'
    import json
    d = json.load(open("trajectories/sft/training_data_sharegpt.json"))
    shapes = {tuple(t["from"] for t in e["conversations"]) for e in d}
    print("rows:", len(d), "| shapes:", shapes)   # expect a single {('system','human','gpt')}
    PY

All rows must be exactly `system / human / gpt` with no consecutive same-role turns,
or the Gemma template will error / silently drop turns.

## Step 2 - run SFT with `train_sft.py` (TRL/PEFT QLoRA, WSL2)

> **Superseded path (do not use):** earlier versions of this runbook said "run SFT in
> Unsloth Studio on the GGUF." Unsloth **cannot** load the custom fused-MoE
> (`MoeFusedLinear`) 4-bit format the project pivoted to on 2026-05-30 - the same reason DPO
> left Unsloth. The real SFT runs in WSL2 over the fused HF base. Proof: the `-sft` model
> card is tagged `trl/lora/sft/peft` with `base_model: .models/gemma-4-19B-REAP-fused`.
> See `docs/blog/moe-4bit-port.md` for the why.

SFT runs over the **fused HF base**, not the GGUF, with TRL `SFTTrainer` + PEFT QLoRA.

> Before any GPU job in this
> repo (training, benchmark, generate, prolonged serving) you start `scripts/ops/gpu_telemetry.sh` AND
> rely on the in-process `vram_watchdog` callback. The probe below is one-shot pre-flight; the
> sampler is the during-run trace.

**Pre-flight VRAM probe (run BEFORE any non-smoke run):** peak per-step VRAM is set by the
**single longest** example (batch=1), so a short N-step smoke that samples the short head of the
length distribution measures the floor, not the peak, and returns a false "plenty of headroom".
Gate the run with `src/model_lab/ops/vram_probe.py`, which feeds the longest example through one real step
(identical model/loss/optimizer setup) and reads the allocator high-water mark
(`max_memory_reserved`, which includes the WSL2 sysmem spill that nvidia-smi cannot see):

    # needs a FREE GPU; --dry-run does CPU-only length analysis and is safe anytime
    LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 .venv/bin/python -m model_lab.ops.vram_probe \
        --data trajectories/sft/training_data_sharegpt.json --max-length 7168

A **FAIL/spill verdict** (reserved > device total) means this `--max-length` does not fit in
dedicated VRAM: either lower the cap (drops the longest examples) or accept that long-sequence
steps will crawl as the allocator spills to shared memory (~6x slower; e.g. the 2026-06-02
`max-length 7168` KB run held all 1003 examples but ran at ~25-42s/it instead of ~7s/it). Decide
this **before** launch, not partway in. See memory `feedback_smoke-worst-case`.

    LD_LIBRARY_PATH=/usr/local/cuda-13/lib64 .venv/bin/python -m model_lab.gemma4_moe_fused.train_sft \
        --model      .models/gemma-4-19B-REAP-fused \
        --data       trajectories/sft/training_data_sharegpt.json \
        --output     .models/gemma-4-19B-REAP-sft-kb \
        --max-length 7168                                   # 3 epochs default

- **Base model:** `.models/gemma-4-19B-REAP-fused` (the plain pre-SFT fused 4-bit base).
- **Dataset:** `trajectories/sft/training_data_sharegpt.json` (ShareGPT).
- **`--max-length`: 7168.** Keeps all 1003 examples (max token len 6318). The old 3072/4096
  caps existed only to dodge a logit-memory OOM; the `loss_type="chunked_nll"` loss (trl 1.5.1)
  removes that reason - it never materialises the full logits. Do not go below ~3600 (prompt floor).
- **Hard rules (baked into `train_sft.py`):** grad-checkpointing
  ON (`use_reentrant=False`); **NEVER** set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments`
  (crashes `device not ready`); `TORCHDYNAMO_DISABLE=1` + `torch_compile=False`;
  `batch_size=1` + DROP (do not truncate) over-long examples.
- Output is a **LoRA adapter** under `-sft-kb`, not a full model.

## Step 3 - merge, then hand off to DPO

Merge the SFT LoRA into the fused base (state-dict merge + unfuse; PEFT `merge_and_unload`
is `NotImplementedError` on `LoraMoeFusedLinear`), then continue with `dpo-runbook.md`. The
DPO base is the **merged SFT model**, not the raw base:

    .venv/bin/python -m model_lab.gemma4_moe_fused.merge \
        --base   .models/gemma-4-19B-REAP-fused \
        --adapter .models/gemma-4-19B-REAP-sft-kb \
        --output .models/gemma-4-19B-REAP-sft-kb-fused --keep-fused

Full chain:

    fused base --SFT (train_sft.py, WSL2)--> -sft-kb adapter --merge--> -sft-kb-fused
      --DPO (train_dpo.py, 90 pairs)--> -dpo-kb --merge+quantize--> GGUF Q6_K
