# DPO on the 19B fused-MoE: what broke and how it got fixed

Written 2026-05-30 while getting QLoRA **DPO** to run on the pruned gemma-4 19B (fused 4-bit MoE)
on a single 32GB RTX 5090 under WSL2. SFT already worked (`docs/moe-4bit-*`); DPO is harder because
it scores **two** sequences per step (chosen + rejected) plus a reference, against gemma's
**262,144-token vocab**. Trainer: `src/model_lab/gemma4_moe_fused/train_dpo.py`.

## The core problem

DPO needs ~2x SFT's memory and SFT already spilled ~19GB at seq 3072. Two things compounded it:

1. **Sequence length.** The handoff assumed `max_length 2048`. In reality every DPO prompt is
   ~3200 tokens (the RLM system prompt + task-context metadata), so 2048 would truncate 100% of
   prompts. We had to keep `max_length 4096` and drop the 22/173 pairs that exceed it -> 151 pairs.

2. **The 262k-vocab logits.** A normal DPO loss materialises `[seq x 262144]` logits for chosen +
   rejected (+ reference). That alone is ~20-40GB, which overflowed the 32GB card and **spilled into
   Windows "shared GPU memory" (host RAM over PCIe)** - not an OOM, a *crawl*: 99% GPU but
   PCIe-thrashing, and it pegged the C: pagefile and froze the desktop.

## The dead ends (and what each taught us)

- **trl `DPOTrainer` wouldn't even import.** TRL 0.24's `_is_package_available` returns
  `(bool, version)` tuples, and `is_<pkg>_available()` returns the tuple verbatim; downstream
  `if is_mergekit_available():` sees a truthy tuple and eagerly imports optional deps (mergekit,
  llm_blender, weave) that aren't installed. Fix: coerce every tuple availability flag to its real
  bool before importing the trainer. Also shimmed `model.warnings_issued` (gone in transformers 5.x).

- **`use_liger_loss=True` (the right idea, wrong harness).** Liger's fused-linear loss computes
  logps in chunks straight from hidden states + the lm_head, so the `[seq x 262144]` logits never
  materialise. But TRL's liger path runs the model **twice per step** - policy, then an
  **adapter-disabled reference on the same model** (`null_ref_context`). That double forward
  destabilises the fused-MoE gradient-checkpointing recompute: the router re-runs, **bf16 near-tie
  flips reroute tokens**, and the grouped-GEMM `m_offsets` / saved-tensor layout differs between the
  forward and the backward recompute -> `CheckpointError` (determinism check on), or a non-int
  `m_offsets` assertion deep in the grouped-GEMM backward (`determinism_check="none"`). SFT never hit
  this because SFT is a **single** forward.

- **Explicit 2nd reference model.** Avoided the adapter toggle but cost ~11GB more (two 4-bit models
  = ~22GB) and peaked ~31.5GB - too tight, and didn't address the root instability cleanly.

## The fix: a manual, single-forward DPO

Keep the *stable SFT shape* (one forward, adapter never toggled mid-step) and do the rest by hand:

1. **Precompute the reference logps once.** `model.disable_adapter()` IS the frozen SFT base (the
   DPO base is the SFT-merged checkpoint), so under `no_grad` + a single forward we get the reference
   chosen/rejected logps with no second model and no mid-backward adapter toggle.

2. **Memory-efficient logp via Liger FLCE.** `LigerFusedLinearCrossEntropyLoss(reduction="sum",
   softcap=30.0)` computes `-logp(completion)` from hidden states + the tied lm_head **without
   materialising logits**. Its `softcap` reproduces gemma's `final_logit_softcapping=30`, which TRL's
   own liger path silently omits. A startup self-check confirms FLCE logp == explicit softcapped-logits
   logp exactly.

3. **Train one forward per side.** For each pair: forward chosen -> policy logp, forward rejected ->
   policy logp (each a single batch-1 forward, the SFT shape -> stable MoE checkpointing), then the
   sigmoid DPO loss against the stored reference logps, backward. No double forward -> no
   CheckpointError.

4. **Hard VRAM cap.** `torch.cuda.set_per_process_memory_fraction(0.90)` makes torch raise a clean
   OOM at ~29GB instead of spilling to shared memory - so a too-big pair fails fast instead of
   thrashing the host. (The crawl, not OOM, was what damaged the system.)

## Result

Smoke (2 pairs, 1 step): self-check exact, reference precompute spill-free, a training step runs,
**peak 26.6GB - no spill**, adapter saved. `margin 0.000 / loss 0.6931` at step 1 is correct: the
LoRA initialises to identity, so policy == reference == log(2) before any learning.

Full run (151 pairs, 3 epochs, 54 steps): exit 0, **peak 31.2GB - all long pairs fit, no spill**.
Textbook DPO trajectory - margin 0.000 -> ~9, loss 0.693 -> ~0.0001, `chosen>rejected` flips to 1 by
step 4 and holds. Adapter saved to `.models/gemma-4-19B-REAP-dpo`. The very low end-loss / large
margins (8-9) hint at slight over-separation on only 151 pairs - if eval regresses, cut epochs or
`beta`. (Cosmetic: the step counter runs 2 past `total_steps` from leftover grad-accum groups across
epoch boundaries; those ran at lr=0, so no weight change.)

## Settings that matter (defaults in train_dpo.py)

- `max_length 4096`, drop pairs over it (prompt is ~3200 and must never be truncated).
- LoRA `rank 16` / expert `8`, `beta 0.1`, `lr 5e-6`, grad-accum 8, bf16, **non-paged** AdamW8bit.
- The four SFT hard rules still apply (grad checkpointing `use_reentrant=False`, no
  `expandable_segments`, `TORCHDYNAMO_DISABLE`, batch 1).
- New dep: `liger-kernel` (installed `--no-deps` to protect the pinned torch/triton).

## Watch-outs for next time

- The full-dataset run uses more than the short-pair smoke (the 4096-token pairs); if it OOMs at the
  cap, lower `max_length` or drop more long pairs - it will fail cleanly, not crawl.
- Liger FLCE omits nothing here (softcap handled), but it does NOT apply gemma's attention-softcap -
  irrelevant for the LM-head logp, just don't reuse this loss for other heads blindly.
