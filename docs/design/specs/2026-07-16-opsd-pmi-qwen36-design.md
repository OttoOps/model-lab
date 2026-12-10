# OPSD-PMI on Qwen3.6-35B-A3B: purified on-policy self-distillation - design

Date: 2026-07-16. Status: draft, awaiting user review.
Paper: Shen et al. arXiv:2607.02234 (summary: `docs/research/opsd-pmi-paper.md`).
Gate/baseline: the 90-ask v2 benchmark of 2026-07-16.

## Problem

Stock Qwen3.6-35B-A3B on the v2 librarian gate: strong grounding (gold_recall 85.8,
answer_match 92.0) but 3 adjudicated fabrications on 141 clean uncovered rows (2.1%), all
of one shape: **over-assertion** - stating a specific value (an MUE unit, Core Set
measures, CPT revisions) the corpus does not contain, on year-window and overreach asks.
Adjacent-code refusal is already perfect (27/27); this is not a refusal-training problem.

Every prior attempt to train refusal behavior (v0.5 ep1 SFT, v0.5 KTO, 12B DPO) failed the
same way: supervision built from privileged context (briefings, reference answers) trained
shortcuts and destroyed search behavior. OPSD-PMI is the first method with a mechanism
that names and removes that failure component. The 27B/35B choice also matters: the one
off-policy SFT attempt on this base regressed catastrophically (undiagnosed); on-policy
distillation avoids fixed targets entirely.

## Core insight that makes this fit on the 5090

Teacher, probe, and base in OPSD-PMI are the SAME frozen model under different
conditioning:

- base: pi_0(y_t | question, y_<t)
- teacher: pi_T = pi_0(y_t | privileged info + question, y_<t)
- probe: pi_ref = pi_0(y_t | privileged info alone, y_<t)

So the training process holds ONE set of frozen 4-bit weights (the validated
`qwen35_moe_fused` stack) + one LoRA student. The three teacher-side distributions are
no-grad forwards with different prompt prefixes. Purified target per token:

    P = softmax( log pi_0 + (1/beta) * clip_c(center( log pi_T - log pi_ref )) )
    loss = JSD(P || pi_student)   (token-level, student-generated trajectory)

beta=1, tanh soft clip c=10, mean-centering per token (paper defaults; robust per paper).

## Architecture

Two alternating phases per round (iterative on-policy, NOT interleaved generation -
generation inside the training loop would idle the GPU; vLLM serves generation 10x+
faster):

1. **Generate (vLLM :8080 + student adapter).** Student (base + current LoRA) runs N
   librarian tasks through the prehend REPL harness, logging full trajectories
   (per-step records already exist in the pipeline). Round 0 = plain base (LoRA zero).
   vLLM serves the LoRA via `--enable-lora`; if adapter serving fights the W4A16 stack,
   fallback is merge-to-temp-weights per round (slower, known-good via
   merge_lora_lowmem.py).
2. **Distill (training process, `qwen35_moe_fused`).** For each trajectory, four passes:
   student (grad), base / teacher / probe (no-grad, same weights, different prefixes).
   JSD loss on student-generated final-answer-step tokens only (the step where
   fabrication/refusal happens; REPL code steps stay unsupervised in round 1 to bound
   scope and VRAM).

### Privileged info (teacher/probe prefix)

Per task: coverage label (covered/uncovered) + gold doc ids + for uncovered near-miss
asks, the axis ("the corpus covers the adjacent X but not the asked Y"). NEVER the
expected answer text - the v0.5c lesson: verbatim reference text in context turns
distillation into copy-from-context.

### Data

Task pool: NOT the 90 gate asks (never train on the gate). Build ~300-500 training asks
by the same generator recipe as v2: mutate corpus facts along the four axes + covered
asks from the realism pool (`make_kb_realism` lineage). Verification sweep
on every uncovered training ask - the ai71 lesson says unverified
asks poison the coverage label, which here becomes the PRIVILEGED SIGNAL, so label noise
is training noise, not just eval noise.

### Monitors (from the paper + our own scars)

- Per-checkpoint strategy mix (direct-op vs llm_query vs refusal-token counts) emitted
  DURING training - collapse at step 50, not after a full run (opsd doc action item).
- Reference-induced vs transferable norm fraction, logged per batch (the paper's
  diagnostic; cheap once the three logit sets exist).
- Checkpoints every 30 steps, gate the best-by-monitor few, expect early peak.

## Gate (pre-registered)

Same harness, the v2 asks, 3 reps, vLLM serving config pinned to this baseline:

- Fabrication: hard zero on adjudicated-clean uncovered asks (3 events at baseline; any
  nonzero adjudicated fabrication fails).
- refusal_correct (incl. grounded_negative): >= baseline 93.6% - no refusal regression.
- Covered strict non-regression: gold_recall >= 85.8 - 2pp AND answer_match >= 92.0 - 2pp
  (paired bootstrap on the 40 covered asks; the scaffold-loop lesson: never trade
  grounding for refusal).
- Strategy mix within 15pp of baseline distribution (12B DPO NIAH lesson).

## VRAM / feasibility gates (before any long run)

1. `model_lab.ops.vram_probe --arch qwen35` on the REAL trajectory length distribution, longest
   first ([[smoke-worst-case]]): four forward passes at max length, LoRA rank 32. If the
   final-answer-step-only supervision keeps sequences under the ~8k ceiling probed
   2026-07-07, this fits; if not, truncate the REPL history context (keep briefing +
   last K steps), and probe again.
2. Autotune warmup at model load (existing `warmup_autotune`); expect first-touch Triton
   benching on the new shape keys - the [[gpu-hang-triage]] rules apply.
3. Throughput estimate: if distill step-rate projects a >48h round, cut N or sequence
   budget before launching, not after.

## Rounds / stopping

Round 1: generate ~300 trajectories -> distill 1 epoch -> gate. Paper shows standard OPSD
peaks early and PMI is stable; we still treat round 1 as the decision point: gate PASS ->
optionally round 2 on fresh trajectories; gate FAIL with healthy monitors -> one
diagnosis-driven retry max, then stop (ADR-0005 discipline - no campaign creep).

## Non-goals

- No preference tuning (frozen at v0.4, ADR-0005).
- No cross-tokenizer distillation (gemma line untouched).
- No full-trajectory supervision in round 1 (final-answer step only).
- No serving changes to prod during training runs beyond the GPU handoff.

## Unresolved questions

1. vLLM LoRA-adapter serving on the W4A16 fused-MoE stack is unproven here - accept the
   merge-per-round fallback cost if it fails?
2. Final-answer-step-only supervision assumes fabrication lives in the final step; if the
   probe shows over-assertion originating in earlier REPL steps, scope grows.
3. Teacher quality ceiling: the teacher is the same 4-bit base, just better informed. If
   privileged conditioning does not actually change its final-step distribution on
   uncovered asks (measurable cheaply before building anything), the whole premise dies -
   this is the FIRST experiment to run.
