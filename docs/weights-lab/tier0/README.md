# Tier-0 screen: stock baseline

The tier-0 screen compares a candidate GGUF with stock Q4_K_S-hcq8. Here hcq8 is both student and teacher. `src/model_lab/weights_lab/README.md` explains how to run it. This directory holds three reports:

| directory | what it is |
|---|---|
| `stock/` | the stock baseline: hot-spot margins, drift-slice stock numbers, and the BF16 check |
| `sanity/` | stock screened against itself |
| `perturbed/` | a `gguf_io` working copy with noise in one tensor, screened to show the screen detects the change |

## Self-contrast items

The items are the 11 mixed PASS/FAIL hcq8 items from `lcb-hard-traces`: 3765, arc196_a, arc195_e, arc196_b, arc196_c, abc399_f, arc195_b, arc195_d, 3717, 3777 and abc400_e. The list sits in `src/model_lab/weights_lab/tier0/tier0.yaml`, and `--items` overrides it. A later change freezes it.

Each trace is rendered with the Qwen4 chat template at reasoning effort xhigh. Its reasoning is teacher-forced in a 2048-token window:

- **Hot-spot window.** Used when an item has a rushing FAIL, meaning a FAIL whose reasoning is at most half the median PASS reasoning length. The window ends at that FAIL's `</think>`. Each PASS trace scores one window per rushing-FAIL depth, so every stop is compared with PASS tokens at its own depth. An item with rushing FAILs leaves its other FAILs out of the contrast and the reward margin, because they are scored in head windows at a different depth.
- **Head window.** Used for the other items: the first 2048 reasoning tokens.

| metric | definition (`src/model_lab/weights_lab/tier0/metrics.py`) |
|---|---|
| stop logp | log p(`</think>`) at the rushing FAIL's stop position |
| stop margin | stop logp minus the best other token's log-prob. Positive means stock picks `</think>` there. |
| log-survival | Σ log(1 - p(`</think>`)) over a PASS window: the log-probability of not stopping across it |
| contrast logp | in a hot-spot item, the mean over rushing FAILs of (PASS mean logp at that FAIL's depth minus the FAIL's mean logp); in a head item, PASS mean minus FAIL mean |
| decision tokens | positions where stock's margin for the trace's own token is below 1 nat |

On a candidate, the screen reports the change in each metric. It also reports the reward margin, the same contrast taken over Δlogp, per item and pooled. Positive means the edit moved toward the PASS traces.

The rushing FAILs are 3765 s1, s3 and s4, arc196_a s3, arc195_e s2, arc196_b s3, abc399_f s1 and arc195_b s4. Stock's stop margin is negative only at 3765 s1 (-0.91). Everywhere else stock already ranks `</think>` first at the stop: by 0.49 at arc195_b s4 and by 1.0 to 4.9 at the others. These are the stops that a "think longer" edit has to move.

## Drift slices

Every source is pinned in `src/model_lab/weights_lab/manifest.yaml` under `datasets`.

| slice | source | sequences | scored per sequence | greedy prompts |
|---|---|---|---|---|
| wikitext | wikitext-2-raw test, c=512, the first 100 chunks: the KLD baseline's chunks | 100 | last 255 positions, as llama-perplexity scores them | 25 |
| code | 6 source files of the serving fork at `8e0ada4d`, read from git and checked by blob id | 25 chunks of 1024, round robin across files | last 512 | 25 |
| traces | hcq8 PASS traces, prompt plus reasoning | 25 sequences of 2048 | last 512 | 25 |
| agent | 25 RLM orchestrator transcripts (REPL tool use) from the 2026-07 trajectory archive, at an even stride | 25 sequences, the last 4096 tokens of each | every assistant reply in the window, capped at 512 | 25 |
| longdoc | 4 long regulatory documents from the kb-librarian originals | 4 sequences of 16384 | last 1024 | 4 |

The drift measures are:

- KL(stock‖candidate), using llama-perplexity's convention of dropping log-probs below -16.
- KL(candidate‖stock), with the tokens below that floor grouped into one tail bucket. Grouping can only lower a KL, so this direction is a lower bound: it misses mass the candidate moves among tokens that stock puts below e^-16 (about 1e-7) each, when the candidate's total on those tokens stays the same. Exact values there would need a reference at higher precision than llama-perplexity's uint16 format, which stores 30.7 GB already.
- Same-top-1 rate and ΔNLL (candidate NLL minus stock NLL). Both use stock's exact float records, not the uint16 reference, whose rounding alone put ΔNLL at +0.001 in a stock-vs-stock run.
- Greedy agreement: from each greedy prompt, both models decode 32 tokens. The screen reports the mean length of the shared prefix, as a fraction of 32, and the exact-match rate.

Standard errors are CR1 cluster-robust with one cluster per sequence, because positions within a sequence are correlated.

The agent slice scores only the assistant replies. After a reply's `<|im_end|>`, hcq8 puts nearly all its mass on `<|endoftext|>` at every position in the following user and REPL turns, so the slice reads PPL 216 when those positions count. That number measures the template, not the model, so the slice leaves them out. It scores 6617 positions, and stock PPL there is 1.68.

No slice was dropped: each listed slice has a pinned local source.

## Stock baseline numbers

| slice | stock PPL |
|---|---|
| wikitext | 7.6134 |
| code | 2.0284 |
| traces | 1.6618 |
| agent | 1.6755 |
| longdoc | 3.0041 |

The tap scores all the slices in one run at the spec's longest context, and that run's numerics differ slightly from a run at c=512. The wikitext slice reads PPL 7.6134 there, while llama-perplexity, or the BF16 run at c=512, gives 7.6073. Stock and candidate always run the same spec at the same context, so the screen compares like with like.

The optional BF16 check (`--bf16`) reproduces the existing hcq8 KLD baseline: KL(BF16‖hcq8) 0.0970 ± 0.0025 against 0.0978, same top token 87.34% against 87.4%, and PPL ratio 1.0108 against 1.0112.

## Determinism and the change threshold

The engine is deterministic at a fixed spec and context. Two stock runs give bit-identical log-probs and greedy tokens, and the batch size does not change them. The only KL left between the two runs is the uint16 encoding of the stored reference, about 1e-7. `sanity/` confirms this end to end.

`changed` in a screen report is true when any token log-prob on the traces moves, when the pooled KL in either direction is above 1e-5, or when any greedy continuation differs. With a deterministic engine, stock-vs-stock is the noise floor, and the encoding floor sets the KL threshold.

The uint16 format rounds each kept log-prob by up to about 1.2e-4 nats. Across a peaked distribution, those errors can shift the kept probabilities' sum by more than the whole tail, so 1 minus that sum is no estimate of stock's tail mass. `baseline` therefore stores each position's exact tail mass next to the reference (`ref-tail.bin`, 8 bytes a position), and the tap rescales the kept probabilities against it before taking KL(candidate‖stock). Before that fix, a stock-vs-stock run read 1e-6 to 9e-6 in that direction, and a fixture with one promoted tail token read 22% low. The fixture now runs as `llama-tap selftest` on every build. The BF16 file has no stored tail, so on the BF16 check KL(BF16‖model) is the figure to read.

## Sanity and perturbed runs

**Sanity** (`sanity/`, 169 s; 147 s on a quiet machine, 228 s with the load average at 40 from other jobs): stock screened against itself reports `changed: no`.
- Every trace log-prob, every top-1 and every greedy continuation matches, and ΔNLL is exactly 0.
- KL(stock‖candidate) pools to -4e-8 ± 5e-8: the encoding floor, two orders of magnitude below the 1e-5 threshold.
- KL(candidate‖stock) pools to 5e-12 ± 1e-10.

**Perturbed** (`perturbed/`, 183 s of screen time; the working copy and its cleanup come on top): `tier0.perturb` copied stock shard 1 with `gguf_io`, added Gaussian noise of 0.25 × the tensor's RMS to `blk.20.ffn_down_shexp.weight` (Q4_K, the layer-20 shared-expert down projection), and re-encoded it with the K-quant codec. That changed 57% of the tensor's 4-bit codes, in one tensor out of the whole model. The screen reports `changed: yes` on every measure:

| slice | KL(stock‖cand) | same top-1 | greedy exact |
|---|---|---|---|
| wikitext | 0.0092 ± 0.0003 | 96.4% | 40% |
| code | 0.0068 ± 0.0010 | 98.3% | 80% |
| traces | 0.0026 ± 0.0005 | 98.5% | 60% |
| agent | 0.0025 ± 0.0003 | 99.0% | 72% |
| longdoc | 0.0028 ± 0.0003 | 98.2% | 50% |
| all | 0.0062 ± 0.0004 | 97.6% | 62.5% |

- Pooled KL is about 600 times the threshold in each direction (0.0062 and 0.0061).
- ΔNLL is within noise on every slice (0.0005 ± 0.0006 pooled). At this size, the noise moves the distribution without measurably raising NLL, which is why the screen leads with KL and greedy agreement and not with PPL.
- The self-contrast deltas stay near zero: reward margin -0.0014 ± 0.0008, Δ stop logp +0.003. An untargeted edit does not move the PASS and FAIL traces apart, which is what a self-contrast edit has to do.

Both reports came from the same command the keep/revert rule runs, `python -m model_lab.weights_lab.tier0 screen <candidate>`. The perturbed screen has run four times across the harness fixes, and every run reproduced the same KL(stock‖candidate), top-1 and greedy figures. `tier0.perturb` deleted the working copy, and `~/.cache/weights-lab/tier0/work` is empty.
