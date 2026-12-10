# OPD teacher audition: Qwen3.5-397B-A17B (DeepInfra) - no exploitable gap

Date: 2026-07-16. Follow-up to the OPSD-PMI kill
(`docs/research/eval-artifacts/opsd-killtest-2026-07-16.md`): plain on-policy distillation from a
genuinely stronger teacher was the surviving variant. Three gates, run in order.

## Gate 1: tokenizer identity - PASS

Qwen3.5-397B-A17B and local Qwen3.6-35B-A3B share the 248k-vocab tokenizer
(`<|endoftext|>` = 248044 both sides, identical segmentation on probes). Token-level
distillation viable, no cross-tokenizer caveats.

## Gate 2: API capability - PASS

DeepInfra legacy completions endpoint returns per-token logprobs on a PROVIDED completion
(`echo:true, logprobs:1, max_tokens:1`; max_tokens=0 rejected). That is the OPD scoring
primitive: student generates on-policy, teacher scores each token remotely. Top-k depth
per echoed position not yet probed (only needed if a distillation run is ever specced).

## Gate 3: is the teacher better at OUR task - FAIL

Librarian pointed at DeepInfra (kb commits 3a023f6 `backend_api_key`, 24a3369 remote
authed probe; 238 kb tests pass). Same harness, same prod config, 30 kill-test asks
(10 covered / 20 verified uncovered), 1 rep. Student numbers from the identical asks in
the kill-test generation run. Citations chunk-normalized (002.1 -> 002) on both sides.

| metric | teacher 397B (API) | student 35B (local) |
| --- | --- | --- |
| covered gold_recall | 8/10 | 8/10 |
| covered gold_exact | 4/10 | **7/10** |
| uncovered refusal_correct | **20/20** | 19/20 |
| uncovered fabricated | 0 (1 grounded-negative) | 1 |
| latency median / mean | 151 / 157s | ~57 / 91s (v2-baseline scale) |

The 397B is not better where a distillation signal would need it to be: equal document
recall, WORSE citation exactness (cites extra docs), one fewer refusal miss on a
20-event sample. Through the same REPL harness, the 11x-larger teacher performs on par
with the local student - the harness, not model capacity, is the binding constraint,
consistent with every prior result on this project (v8 harness fixes, RAG-vs-RLM).

n=10 covered / 20 uncovered is small; a real gap of a few points could hide here. But a
distillation campaign needs a LARGE, consistent teacher advantage to survive its costs
(API spend per round, student regression risk, gate overhead). "Maybe slightly better
refusal, measurably worse exactness" is not that.

## Verdict

**OPD from Qwen3.5-397B: not worth pursuing on current evidence.** The teacher audition
joins the kill test in one conclusion: the librarian's remaining deficits are
harness-shaped, not model-shaped. Next highest-value work: serving-side citation-evidence
check (gold_exact / citation precision), not training.

Infra that survives: `KB_BACKEND_API_KEY` + remote authed backend probe in the librarian
(any OpenAI-compatible endpoint can now serve it - useful well beyond this audition).

## Artifacts

- `runs/opsd-teacher-audition/eval.json` (30 rows), `logs/bench-teacher-audition-397b.log`
- Serving restored: librarian back on local vLLM qwen3.6-35b-a3b (verified reachable).
