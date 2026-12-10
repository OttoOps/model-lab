# Experience-memory benchmark: off vs cold vs warm (2026-06-21)

> **⚠️ CORRECTED / SUPERSEDED (2026-06-21).** This run executed on the WRONG model
> (`google/gemma-4-12b-it-qat`, the driver default) at a server-pinned `ctx-size
> = 16384`, not the spec'd `gemma-4-12b-it-sft-kb-v13-sft` (ctx 98304). The ~22K
> token tasks overflowed the 16K window, and the "memory is net-harmful (ctx
> confound)" headline below is an **artifact of that wrong config**, not a real
> property of the memory layer. Re-running the identical 35-task subset on v13 at
> full context gives off 97.1% -> warm **97.1%** (a wash, not a -22.9pp collapse);
> memory eliminates the genuine reasoning miss (1 -> 0) and fails only on one
> tunable latency timeout. **Read [`memory-cold-warm-2026-06-21-v13-corrected.md`
> ](memory-cold-warm-2026-06-21-v13-corrected.md) for the valid result.** The
> sections below are retained only for the methodology and the k_max-lever
> observation; do not cite their accuracy numbers.

First end-to-end exercise of the prehend experience-memory layer (ADR-0005) on
the RLM benchmark. The memory layer was previously built and unit-tested but
never run through a solve/eval path; this is the integration's first live data.

## Setup

- **Model under test + reflect:** `google/gemma-4-12b-it-qat` (Q4_0, ctx 16384,
  parallel 1) served by the llama-server router on `localhost:8080`.
- **Embedding model:** `bge-m3` (1024-dim) served separately on `localhost:8081`.
- **Tasks:** `tasks/subset`, kb filter = 35 tasks (5 each of aggregation,
  contradiction, multihop, niah, policy, realism, sentiment).
- **Model:** `SRLM` wrapped by `MemoryHarness` via `src/model_lab/rlm/benchmark.py --memory-bank`
  (the wiring added in this work). Timeout 300s, concurrency 1, max_iter 10,
  max_depth 2.
- **Driver:** `src/model_lab/eval/memory_cold_warm.py {off,cold,warm,compare}`.

Three conditions over the SAME 35 tasks:
- **off**  - memory disabled entirely (true control).
- **cold** - bank starts empty and GROWS during the run (each solve distills an
  experience), so later tasks already see memory.
- **warm** - bank pre-populated by cold's 23-24 experiences, retrieved+injected
  from the first task.

## Headline result: memory NET HURTS here, monotonically

| Condition | Accuracy | Wrong | Infra-fail | Avg s/task | Total s |
|-----------|----------|-------|------------|-----------|---------|
| off       | **94.3%** (33/35) | 1 | 1 | 28.2 | 987 |
| cold      | 80.0% (28/35) | 4 | 3 | 68.5 | 2396 |
| warm      | 71.4% (25/35) | 5 | 5 | 96.9 | 3393 |

More memory = lower accuracy AND higher latency, monotonically: off > cold >
warm on accuracy (94.3 -> 80.0 -> 71.4) and off < cold < warm on time (memory
makes the run ~3.4x slower wall-clock).

### Per task-type accuracy

| type | off | cold | warm |
|------|-----|------|------|
| aggregation | 5/5 | 5/5 | 5/5 |
| contradiction | 5/5 | 5/5 | 4/5 |
| multihop | 4/5 | 2/5 | 2/5 |
| niah | 5/5 | 3/5 | 2/5 |
| policy | 4/5 | 4/5 | 3/5 |
| realism | 5/5 | 5/5 | 5/5 |
| sentiment | 5/5 | 4/5 | 4/5 |

Damage concentrates on multihop, niah, policy, contradiction, sentiment.
aggregation and realism are unaffected.

### warm vs cold per-task flips

- wrong->correct (4): multihop_kb_028, niah_kb_021, policy_kb_024, sentiment_kb_005
- correct->wrong (7): contradict_kb_029, multihop_kb_053, niah_kb_010,
  niah_kb_017, policy_kb_013, policy_kb_021, sentiment_kb_007

So memory does help some tasks (e.g. `niah_kb_021`: cold TIMEOUT 302s -> warm
CORRECT 17s; `contradict_kb_011`: off 7s, cold 220s, warm 32s shows memory both
ways), but the losses outnumber the wins.

## Root cause

The dominant failure mode is **strategy perturbation into context overflow**.
The injected `<Memory_Block>` (up to k_max=3 experiences at min_cosine>=0.65)
nudges the orchestrator toward heavier, more "programmatic / targeted
extraction" approaches that load large chunks into a single sub-call. On the
16384-token qat model this overflows:

> `niah_kb_010` warm: `request (22153 tokens) exceeds the available context
> size (16384 tokens)` - a 400 `exceed_context_size_error`. The same task is
> CORRECT in 31s with memory off.

Infra-fails rise 1 -> 3 -> 5 across off/cold/warm, and several correct->wrong
flips are timeouts/overflows rather than genuine reasoning errors. The model's
intrinsic strategy (memory off) is already fast and correct on these tasks;
generic distilled "lessons" mostly add noise and tokens.

Contributing factors:
1. **ctx confound** - 16384 is small; memory tokens + heavier strategy tip
   borderline calls over. A larger-ctx model would remove much of this.
2. **retrieval breadth** - k_max=3 injects loosely-related experiences (cosine
   as low as 0.65), diluting relevance.
3. **distillation generality** - experiences read as generic advice ("use a
   programmatic approach", "search for keywords") that the capable base model
   does not need and is mildly misled by.

## Iteration: tighter retrieval (k_max=1, min_cosine=0.75)

Hypothesis: most harm is over-injection; injecting only the single closest
experience should recover much of the loss. Re-ran warm on the same bank with
`--memory-k-max 1 --memory-min-cosine 0.75`.

Result: **85.7% (30/35), 0 infra-fails, 39.8s avg** - a large recovery.

| Condition | Accuracy | Wrong | Infra | Avg s | Total s |
|-----------|----------|-------|-------|-------|---------|
| off | **94.3%** | 1 | 1 | 28.2 | 987 |
| warm k_max=3 (default) | 71.4% | 5 | **5** | 96.9 | 3393 |
| warm k_max=1, cos>=0.75 | 85.7% | 5 | **0** | 39.8 | 1394 |

Tightening to a single, high-similarity experience:
- recovered +14.3 accuracy points (71.4 -> 85.7),
- eliminated ALL 5 ctx-overflow/timeout infra-fails (5 -> 0), confirming
  over-injection was the dominant harm, and
- cut the latency penalty from 3.4x to 1.4x over off.

Per-type tight: agg 5/5, contradiction 4/5, multihop 4/5 (recovered from 2/5),
niah 3/5, policy 5/5 (recovered), realism 5/5, sentiment 4/5.

But tight STILL trails the memory-off baseline (85.7% < 94.3%). With overflow
gone, the residual gap is genuine misguidance: vs off, tight flips 2 tasks
wrong->correct (multihop_kb_035, policy_kb_024) but 5 correct->wrong
(contradict_kb_003, multihop_kb_028, niah_kb_027, niah_kb_017, sentiment_kb_007).
A capable base model is mildly misled even by one closely-matched generic lesson.

## Takeaways

1. The integration works end-to-end (retrieve@8081 + inject + solve@8080 +
   distill@8080 + bank growth) - this is plumbing-correct.
2. On a capable base model with small ctx, naive memory injection (k_max=3) is
   net harmful: -23 accuracy points and 3.4x latency, dominated by strategy
   perturbation into ctx overflow. The "each solve makes the next better" claim
   does NOT hold out of the box on this setup.
3. **Retrieval breadth is the biggest lever found.** k_max=1 + min_cosine>=0.75
   recovers +14.3 points and removes all overflow (71.4% -> 85.7%, infra 5->0).
   Strongly consider lowering prehend's default k_max (currently 3) or making
   injection breadth scale with how capable / how ctx-constrained the inference client is.
4. Even tightened, memory still trails memory-off (85.7% < 94.3%). The residual
   loss is genuine misguidance from generic distilled lessons. To beat the
   baseline, distillation must produce task-SPECIFIC, higher-signal experiences
   (and likely gate on "was this solve both correct AND non-trivial?").

## Recommended next experiments

- Re-run off/cold/warm on a larger-ctx model (e.g.
  `gemma-4-12b-it-sft-kb-v13-sft`, ctx 98304) to confirm the overflow component
  disappears and isolate memory's pure reasoning effect.
- Sweep k_max in {1,2} x min_cosine in {0.7,0.8} to find the breadth/precision
  knee.
- Quality-gate distillation: only store experiences from non-trivial correct
  solves; measure whether a higher-signal bank finally beats memory-off.
- Try a harder task set where the base model is NOT already ~94% (these kb
  subset tasks have little headroom for memory to help, which structurally
  favors the no-memory baseline).

## Artifacts

- Results JSON: `/tmp/prehend-mem-20260621/{off,cold,warm}/google_gemma-4-12b-it-qat.json`
- Per-task compare: `/tmp/prehend-mem-20260621/compare.json`
- GPU telemetry: `logs/mem-{cold,warm,off}-gpu.csv`
- Driver: `src/model_lab/eval/memory_cold_warm.py`
