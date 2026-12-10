# Experience-memory benchmark, CORRECTED: off vs cold vs warm on v13 (2026-06-21)

This supersedes the headline conclusion of
[`memory-cold-warm-2026-06-21.md`](memory-cold-warm-2026-06-21.md). That first
run executed on the wrong model at a small context window and its "memory is
net-harmful (ctx confound)" finding is an artifact, not a real result.

## Why the first run was invalid

- **Wrong model.** The spec called for `gemma-4-12b-it-sft-kb-v13-sft`. The first
  run used the driver's default, `google/gemma-4-12b-it-qat`.
- **Small served context.** That qat preset is pinned to `ctx-size = 16384` in
  `rlm-models.ini` (a server-config window, NOT a model limit - the qat model
  itself supports far more). Several tasks are ~22K tokens, so they overflowed
  16384 and produced `exceed_context_size_error` infra-fails. The first writeup
  correctly observed the overflow but mis-attributed it: it was the 16K window,
  not the memory layer.

## Corrected setup

- **Model under test + reflect:** `gemma-4-12b-it-sft-kb-v13-sft` (ctx 98304),
  llama-server router on `localhost:8080`. This is a reasoning model (emits
  `reasoning_content` + `content`); prehend reads `content` correctly (verified).
- **Embedding model:** `bge-m3` on `localhost:8081`.
- **Tasks:** identical to the first run - `tasks/subset`, kb filter = 35 tasks
  (5 each of aggregation, contradiction, multihop, niah, policy, realism,
  sentiment).
- **Memory settings:** default (k_max=3, min_cosine=0.65). Timeout 300s,
  concurrency 1, max_iter 10, max_depth 2.
- **Driver:** `src/model_lab/eval/memory_cold_warm.py {off,cold,warm,compare}`.

## Headline result: memory is a WASH on accuracy (not net-harmful)

| Condition | Accuracy | Genuine wrong | Infra-fail | Avg s/task | Total s |
|-----------|----------|---------------|------------|-----------|---------|
| off       | **97.1%** (34/35) | **1** (`multihop_kb_028`) | 0 | 18.3 | 642 |
| cold      | 94.3% (33/35) | 0 | 2 (`niah_kb_010`, `niah_kb_017` timeouts) | 80.7 | 2825 |
| warm      | **97.1%** (34/35) | **0** | 1 (`policy_kb_013` timeout) | 41.7 | 1461 |

Compare to the invalid first run (qat@16K): off 94.3 -> warm **71.4** (-22.9pp).
At full context the collapse is **gone**: off 97.1 -> warm 97.1.

## The composition flip is what matters

Accuracy is identical off vs warm, but the *single miss in each* is a different
kind of failure:

- **off's miss is a genuine reasoning error** - `multihop_kb_028`, a wrong answer.
- **warm's miss is a latency timeout** - `policy_kb_013` ran 304s over the 300s
  soft limit (after 5 iterations, still making progress), and warm **fixed** the
  reasoning error: genuine-wrong went **1 -> 0**.

So at proper context the memory layer **eliminates the genuine reasoning failure
and replaces it with one tunable latency timeout** (raising the 300s cap or the
iteration limit would likely recover it). That is the opposite sign from the
first run's conclusion.

## The cold-phase niah "harm" was a sparse-bank artifact, not a real failure mode

In the cold phase, `niah_kb_010` and `niah_kb_017` hard-timed-out (360s). An
earlier read called this family-specific harm ("memory breaks lookups"). The warm
phase refutes that: **both recovered** (`niah_kb_010`: cold TIMEOUT -> warm
CORRECT 20s; `niah_kb_017`: cold TIMEOUT -> warm CORRECT 24s), and warm niah is
5/5. The cold failures happened because cold's bank GROWS during the run, so those
early niah tasks were injected with a tiny, mismatched set of experiences (from
other families). With a full, well-matched bank (warm), retrieval finds relevant
niah experience and the tasks solve fast. **Cold's growing bank is itself a
confound for its early tasks; warm (full bank) is the fairer test of the layer.**

### cold vs warm flips (from compare.json)

- wrong/timeout -> correct (2): `niah_kb_010`, `niah_kb_017`
- correct -> timeout (1): `policy_kb_013`
- accuracy delta: +2.8pp (warm > cold); avg time delta: -39.0s (warm ~2x FASTER
  than cold - a dense, well-matched bank both scores higher and runs faster than
  a half-built one).

### Per task-type accuracy

| type | off | cold | warm |
|------|-----|------|------|
| aggregation | 5/5 | 5/5 | 5/5 |
| contradiction | 5/5 | 5/5 | 5/5 |
| multihop | 4/5 | 5/5 | 5/5 |
| niah | 5/5 | 3/5 | 5/5 |
| policy | 5/5 | 5/5 | 4/5 |
| realism | 5/5 | 5/5 | 5/5 |
| sentiment | 5/5 | 5/5 | 5/5 |

## Honest caveats

1. **This subset is saturated** (97.1% off). With only one reasoning error
   available to fix, accuracy cannot show much upside - this run *overturns the
   false negative* but does not by itself prove memory is net-positive. A harder
   task set with headroom (kb_multihop etc.) is the test for that.
2. **Memory costs latency.** warm averaged 41.7s vs off's 18.3s (~2.3x). The
   slowest memory-driven solves are what tip over the time limit (the one warm
   infra-fail). Cost, not accuracy, is the live concern at proper context.
3. n=35, single model, single seed; the flips are small-n. Directionally clear,
   not statistically strong.

## Takeaways

1. The first run's "naive memory injection is net-harmful, dominated by ctx
   overflow" is **an artifact of qat@16384 + wrong model**, not a property of the
   memory layer. Retract it.
2. At full context (v13@98304), memory is **accuracy-neutral on this saturated
   subset, eliminates the genuine reasoning miss (1 -> 0), and fails only on one
   tunable latency timeout.**
3. The remaining real cost is **latency** (~2.3x), and the remaining open question
   is whether memory is net-**positive** where the base model has headroom.

## Artifacts

- Result JSON: `memory-cold-warm-2026-06-21-v13-corrected-data/{off,cold,warm}.json`
- Compare: `memory-cold-warm-2026-06-21-v13-corrected-data/compare.json`
- Live run logs were `/tmp/mem-v13-subset-corrected/` and `/tmp/mem-v13-corrected.log`.
- Driver: `src/model_lab/eval/memory_cold_warm.py` (now exposes `--max-tasks`).
