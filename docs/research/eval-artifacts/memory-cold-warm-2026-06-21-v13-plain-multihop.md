# Experience-memory on plain multihop (headroom set): off vs cold vs warm, v13 (2026-06-21)

Follow-on to [`memory-cold-warm-2026-06-21-v13-corrected.md`](memory-cold-warm-2026-06-21-v13-corrected.md),
which found memory was an accuracy WASH on the *saturated* kb subset. That run
had zero headroom (v13 is `sft-kb`, so kb_* tasks are in-distribution and v13
solves them ~all). This run answers the open question: **does memory help where
the base model has headroom?** Task set = plain (non-kb) `multihop`, on which v13
is far from saturated (off accuracy ~30-40%).

Short answer: with the give-up bug fixed, memory is **accuracy-neutral but a ~2x
latency win**. It makes the model *conclude faster*, not *solve better*.

## Setup

- **Model under test + reflect:** `gemma-4-12b-it-sft-kb-v13-sft` (ctx 98304),
  llama-server router on `localhost:8080`. Reasoning model; prehend reads `content`.
- **Embedding:** `bge-m3` on `localhost:8081`.
- **Tasks:** the plain `multihop` tasks, isolated to `/tmp/tasks-plain/` so the
  `--tasks multihop` filter does NOT also match the KB multihop tasks. 15 tasks
  (`multihop_000`..`014`), ~80K tokens each.
- **Knobs:** `--timeout 600 --max-iterations 12` (raised from the default 300/10;
  at 300s a third of these tasks hard-timed-out, censoring the accuracy signal as
  latency. See "Timeout cap" below). concurrency 1, max_depth 2.
- **Driver:** `src/model_lab/eval/memory_cold_warm.py {off,cold,warm,compare}`, which now
  builds the inference client via `prehend.Harness` (ADR-0008).
- **off** was stopped at 13/15 (enough signal); **cold/warm** ran the full 15.
  `compare.json` is cold-vs-warm; off is a manual memory-free control.

## Three bugs found and fixed mid-run (the real story)

The first cold/warm attempts were invalid until these were fixed. All three are
prehend memory-layer bugs, committed to `potto007/prehend`:

1. **Distill reflect ran with thinking-on + unbounded** (`d3e0ca0`).
   `build_memory_harness_from_config` wired `OpenAIReflectFn` for the reasoning
   `reflect_model` with no `extra_body`/`max_tokens`, so every post-solve
   distillation emitted a multi-thousand-token CoT trace before its JSON. That
   was the dominant per-task memory overhead AND saturated the single GPU
   (latency probe 0.15s healthy -> 77s during distill; sub-RLM calls hit a 300s
   client request-timeout). Fix: default `enable_thinking=False` + `max_tokens=512`,
   exposed on `MemoryConfig`. Verified live: 53 vs 510 completion tokens.

2. **`is_anti_give_up` coverage gap** (`9385017`). The write-time guard only
   matched `data ... missing/unavailable/cannot determine`, so capitulation
   insights phrased about *information* (vs *data*) or declaring the context
   *garbled/ciphertext/nonsensical/unintelligible* sailed through. With the
   thinking-off distiller (bug 1's fix) producing shallower lessons, this opened
   a **self-reinforcing poisoning cascade**: an early hard task gave up calling
   the context garbled -> distilled into a "state that the information is missing"
   experience -> injected into later tasks -> they gave up *faster* (16-24s
   fast-wrongs) -> each adding another give-up lesson, until all 4 bank entries
   were capitulation. Fix: patterns for the "information missing" family and the
   "garbled/ciphertext/gibberish/nonsensical/unintelligible/no-human-readable"
   context-give-up framing; `PROTECTIVE_PATTERNS` (re-read/retry/verify) still
   overrides so genuine guard rules survive. Regression-tested against the 4 real
   poisoned insights.

3. **Distilling from FAILED tasks (NOT yet fixed)** — the residual limiting
   factor; see "What the bank learns" below.

After fixes 1+2 the clean run held a bank of **5 constructive entries, zero
capitulation**, and the 16-24s give-up cascade was gone.

## Headline result: accuracy wash, latency halved

`compare.json` (cold vs warm, same 15 tasks, both fixes live):

| Condition | Correct | Wrong | Infra-fail | Accuracy | Avg s/task | Total s |
|-----------|---------|-------|-----------|----------|-----------|---------|
| cold      | 4/15    | 9     | 2         | **26.7%** | 240.9 | 3613 (60 min) |
| warm      | 4/15    | 11    | **0**     | **26.7%** | **124.2** | **1863 (31 min)** |

- **accuracy_delta_pct: 0.0** — a clean wash.
- **avg_seconds_delta: -116.7s** — warm is ~2x faster and eliminates every timeout.
- **flipped_wrong_to_correct:** `multihop_001`, `multihop_002` (cold-timeout -> warm-correct)
- **flipped_correct_to_wrong:** `multihop_003`, `multihop_004` (cold-correct -> warm-wrong)

**off control (memory-free, 13/15 tasks):** 5/13 = 38.5%. Not apples-to-apples
(fewer tasks, stopped early), but a useful reference: warm does not beat the
memory-free baseline on accuracy.

## What the bank does: concludes faster, not better

The flip structure is symmetric and diagnostic. Warm:
- **rescues grinders** cold timed out on (`001`, `002` -> correct), but
- **trips solvable tasks** into premature-wrong (`003`, `004`), because the same
  experience that helps a stuck task short-circuits one the model could have
  solved directly.

Net: latency halves, accuracy flat. The bank changes *when the model stops*, not
*whether it is right*.

## What the bank learns (the residual bug)

Final bank (5 entries, retrieval `use_count` in brackets) was dominated by
"search-then-conclude" strategies with very high reuse:

- [13] "When a specific entity is mentioned but no direct information is found,
  perform an exhaustive search using synonyms..."
- [10] "When a query requires connecting disparate pieces of information, identify
  shared attributes..." (the one genuinely useful multihop strategy)
- [9]  "When searching for specific entities or attributes, perform an exhaustive
  scan using a broad set of synonyms..."

These are positively framed (so `is_anti_give_up` correctly keeps them) but were
distilled mostly from this run's *failed* early tasks (the first six were 4
timeouts + 2 wrongs). A wrong/timeout solve has no good lesson to extract, so the
distiller produces "I searched and found nothing" rationalizations dressed as
search strategy. Injected widely (use 9-13), they teach the model to do a shallow
search and conclude absence fast - which is exactly the latency-down / accuracy-flat
behavior observed.

**The lever is the input to distillation, not the filter or the distill knobs:**
distill experiences only from *correct* solves (or down-weight failure-derived
lessons). That is the most promising path to an accuracy upside and is the open
follow-up.

## Open follow-up: a different distill model?

Worth testing (raised 2026-06-21): the distiller currently uses the *same* model
as the Gnosis model (`reflect_model = args.model = v13`). Distillation is mechanical
JSON extraction, so it does not need the big fine-tuned reasoning model, and using
v13 risks parroting its own task-overfit framing.

- A **neutral base** (`google/gemma-4-12b-it-qat`) might extract more transferable,
  less self-justifying lessons.
- A **small model** (e.g. Gemma 4 e4b) would be cheaper/faster for a once-per-task
  call and is plausibly sufficient for JSON extraction.

Caveat: the single-model router must not swap, so a different distill model needs
its **own endpoint** (like bge-m3 on 8081) - this needs a `reflect_base_url` added
to `build_memory_harness_from_config`/`MemoryConfig` (today reflect shares the
inference server `base_url`). Expected to help *quality/cost*, but unlikely to fix the
accuracy wash on its own: the dominant issue is distilling from failures
(garbage-in), which is model-independent. Best combined with "distill only from
correct solves."

## Timeout cap note

At the default 300s soft cap, ~40% of plain-multihop tasks hard-timed-out (the
off phase: timeout/wrong/timeout on its first three), censoring accuracy as
latency. Raising to 600s/12-iter let borderline tasks finish on reasoning (e.g.
`multihop_002` converted from a 360s hard-timeout to a genuine 591s wrong). The
~30-40% timeout rate is an inherent property of plain multihop on v13 by-reference
map-reduce, not a memory effect - it persists across off/cold/warm.

## Data

`memory-cold-warm-2026-06-21-v13-plain-multihop-data/`: `compare.json`, `off.json`,
`cold.json`, `warm.json`, `bank-final.json`.
