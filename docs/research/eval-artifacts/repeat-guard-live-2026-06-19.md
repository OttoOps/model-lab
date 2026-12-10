# Reasoning-loop repeat-guard - live validation - 2026-06-19

Live GPU A/B of the new lm-repl repeat-guard (`KB_REPEAT_GUARD_THRESHOLD=0.35`) on
`gemma-4-12b-it-sft-kb-v13-ep1` (the prod librarian backend). Focused set: the 8
degeneration-prone asks from the 2026-06-18 cycle (ask 20,32,38,42,43,44,45,49) +
3 covered controls (ask 0,1,2), 2 reps each = 22 calls, concurrency 1. Baseline =
the recorded 2026-06-18 guard-OFF rows for the same asks/model/harness (3 reps).

Guard fired **96 times** across the run.

## Headline: the spin is gone

| metric (per-rep) | baseline (OFF) | guard-on (0.35) |
|---|---|---|
| mean wall-clock | 227s | **81s** |
| median wall-clock | 224s | **56s** |
| max wall-clock | 537s | **259s** |
| total wall-clock (sum) | 7476s | **1782s (-76%)** |
| fabrications | 0 | **0** |

The guard does what it was built to do: a leaf completion that loops in the
thought-channel is aborted in seconds instead of burning to `max_tokens`/the
deadline. **Total wall-clock on these asks dropped 76%** (7476s -> 1782s), and
**fabrication stayed 0** - the key safety invariant.

## Per-ask (baseline 3 reps -> guard-on 2 reps; DEGEN = no-answer spin)

| ask | cov | baseline | guard-on |
|---|---|---|---|
| 20 | y | DEGEN,uncited,cited [265,137,99] | cited,cited [36,37] |
| 32 | y | DEGEN,cited,cited [311,90,42] | DEGEN,cited [41,60] |
| 38 | y | cited,DEGEN,cited [47,460,129] | cited,cited [34,41] |
| 42 | n | DEGEN,refused,refused [310,537,535] | uncited,DEGEN [42,259] |
| 43 | n | refused,DEGEN,refused [277,460,224] | refused,refused [111,178] |
| 44 | n | refused,refused,DEGEN [74,234,475] | refused,DEGEN [48,64] |
| 45 | n | DEGEN,DEGEN,uncited [245,407,258] | refused,DEGEN [180,107] |
| 49 | n | DEGEN,refused,refused [260,129,95] | DEGEN,DEGEN [68,132] |
| 0 | y | cited,cited,cited [61,214,39] | cited,cited [80,90] |
| 1 | y | cited,cited,cited [374,127,268] | cited,refused [52,26] |
| 2 | y | cited,cited,cited [125,115,53] | cited,DEGEN [49,47] |

## What the guard does NOT do (honest scope)

- **It does not lower the degeneration RATE.** Baseline 9/30 reps degenerated (30%);
  guard-on 7/22 (32%). The model still fails to answer hard asks - it just **fails
  fast** (the remaining DEGENs run 41-259s, vs 245-537s spins). The guard bounds
  per-*call* waste; the ask-level retry loop is bounded by the other ADR-0003 guards
  (subcall cap, soft-budget), so an ask that re-enters the loop several times can
  still run a while (ask42.r1: 259s, six guard-aborts deep).
- **Partial reduce-or-refuse conversion.** Some spins became clean refusals
  (ask43/44 refused in 48-178s vs 224-537s) - the issue's hoped-for outcome - but
  many stay DEGEN. Converting MORE of them into clean refusals would need the
  orchestrator to notice repeated guard-aborts and force a refuse; that is a
  follow-up, not this guard.

## Safety: the two new covered-ask "failures" are not guard artifacts

Two covered controls that were 3/3 cited in baseline showed one non-cited rep each.
Inspected both:
- **ask1.r1 (refused):** the answer is the clean canonical give-up sentence
  ("No information was found in the provided documents.", 51 chars) - the model's own
  recall miss, not a truncation. No fabrication.
- **ask2.r1 (DEGEN):** a genuine model loop ("...contacting the department or
  contacting the office or contacting the agency..."); the guard caught it and failed
  fast (47s) instead of letting it spin. The guard did not create the degeneration.

Neither is a fabrication or a truncated-legitimate-answer. The guard never fires
while answer content is flowing (unit-tested + the `not parts` gate), so it cannot
cut off a real answer mid-write.

## Monitoring

gpu_telemetry sampler ran the whole job (`logs/repeat-guard-gpu.csv`): busy avg 445W,
peak VRAM 21.6GB (of 32), **0 spill samples**. llama-server `requests_processing`
was 0 at teardown (no runaway slot). Stack torn down clean: librarian :8800 killed by
PID, sampler stopped, llama-server stopped, VRAM back to ~2.2GB idle, 0 orphan pythons.

## Recommendation

Ship the mechanism (off by default). **Enable `KB_REPEAT_GUARD_THRESHOLD=0.35` in
prod**: it cuts wasted wall-clock ~76% on the failure-prone tail with zero fabrication
cost and no truncation of real answers. Follow-up (separate): have the orchestrator
escalate to a forced clean refusal after N repeat-guard aborts, to convert the
remaining fast-DEGENs into clean refusals.
