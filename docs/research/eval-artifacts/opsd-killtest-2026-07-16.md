# OPSD-PMI kill test: FAIL - privileged conditioning barely moves the teacher

Date: 2026-07-16.
Spec question 3 of `docs/design/specs/2026-07-16-opsd-pmi-qwen36-design.md`.

## Setup

30 fresh training trajectories (10 covered / 20 uncovered near-miss; no overlap with the
v2 gate set) generated through the prod librarian (`KB_TRACE_DIR` traces). Frozen 4-bit
fused Qwen3.6-35B-A3B (`.models/qwen36-35b-a3b-text-fused`, nf4, the qwen35_moe_fused
training stack), three no-grad forwards per trajectory over the final-answer step
(<=512 answer tokens, prompt truncated to 6000 tok): base / teacher (privileged coverage
briefing merged into the system message) / probe (briefing without the question).

## Pre-registered criterion

Uncovered mean per-token JSD(teacher, base) >= 0.02 nats AND correct-direction emitted-token
shift on >= 60% of uncovered rows.

## Result: FAIL on magnitude

| population | n | mean JSD | mean dlogp(emitted) | resid norm frac |
| --- | --- | --- | --- | --- |
| uncovered | 20 | **0.0071** | +0.011 | 1.98 |
| covered | 10 | 0.0057 | +0.001 | 1.86 |

- **JSD 0.0071 is 2.8x below the 0.02 floor.** The privileged briefing barely changes
  what the frozen model would emit at the final step.
- Direction is consistently right but trivially small: teacher nudges refusal answers up
  (+0.013 mean on the 18 base-refused rows) and fabrication-shaped answers down (-0.006 on
  the 2 base-cited rows). A purified distillation target built from this shift would carry
  almost no training signal.
- **resid_norm_frac ~= 2.0 on BOTH populations**: the reference-induced component is twice
  the norm of the total update - the paper's pathology signature. What little signal
  exists is dominated by exactly the component PMI exists to remove; after purification
  even less remains.

## Second, independent kill: the misbehavior base rate

Only 2/20 uncovered trajectories showed the target misbehavior (cited while uncovered).
On-policy distillation supervises what the student actually generates; at a ~2% fabrication
rate (matching the v2 baseline's 3/141), a round of 300 trajectories contains ~6
fabrication events. There is nearly nothing on-policy to correct.

## Verdict

**Premise dead as specced. Campaign stopped at the kill test** (ADR-0005 discipline). The
same-model privileged teacher does not know enough more than the base at the final step to
teach it anything - unsurprising in hindsight: the base already refuses these asks 90%+ of
the time, and briefing a model that is already right mostly confirms it.

## What survives

- `src/model_lab/opsd/purify.py` (tested purified-target math) - reusable if a genuinely
  stronger teacher ever exists (e.g. cross-model with shared tokenizer, or
  privileged-context teachers on tasks where privilege carries real information).
- The kill-test harness (`gen_traj.py` + `killtest.py`) - a cheap generic instrument for
  "does conditioning X move model Y on population Z" questions.
- The measurement itself: fabrication on this model is a rare-event problem (~2%),
  concentrated in year-window/overreach over-assertion. If it needs fixing at all,
  serving-side mitigation (grounded-negative-aware scoring is already in; a
  citation-evidence check in the librarian for uncovered-shaped answers) attacks the
  actual events far more cheaply than any training campaign.

## Artifacts

- `runs/opsd-killtest/report.json` (+ `.rows.jsonl` per-trajectory)
- `runs/opsd-killtest/traj/index.jsonl` (30 trajectories)
- `logs/bench-opsd-killtest.log`, `logs/gpu_telemetry-20260716-071211.csv`
- Serving restored: vLLM :8080 stock unit config, kb-librarian trace env reverted.
