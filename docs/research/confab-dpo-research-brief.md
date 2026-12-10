# Span-level confab DPO research brief (feeds the v0.4 objective)

Status: research notes, not a decision. Gathered 2026-06-30 via firecrawl.
Motivation: gnosis-0.3 shipped a TASK-LEVEL on-policy DPO (chosen = whole grounded-correct
trajectory, rejected = whole confabulated trajectory) + SLERP and netted only +7.3pp. The dominant
failure is CONFABULATION: the model asserts doc-ids / find() values NOT present in the preceding
REPL/tool output (hallucinated id -> KeyError; asserting a find() result it never read). A
teacher-forcing probe (auto-memory `output-conditioning-probe-refutes-rc1`) showed the model
conditions STRONGLY on tool output when it reads it (29x NLL collapse on copied tokens), so the
failure is BEHAVIORAL (asserting from parametric prior instead of reading the available output),
not representational. v0.4 ("B2: mine confab negatives") pursues a FINER-GRAINED objective:
penalize specifically the confabulated-id span, not the whole trajectory.

The central question for this brief: does span/token-level preference optimization beat
trajectory-level for a localized error like a hallucinated id, and if so, exactly how should we
build the pairs and the loss without triggering the known DPO failure modes?

## The one tension that decides the design

Two literatures pull in opposite directions and the v0.4 recipe lives at their intersection:

1. **Localize the loss to the error span** (Step-DPO, SePO, Mask-DPO, HALVA): trajectory-level DPO
   dilutes the gradient across mostly-correct tokens and "struggles to identify detailed errors"
   (Step-DPO). Concentrating supervision on the wrong span is more sample-efficient and more
   accurate for localized errors. This is the case FOR a span objective.
2. **Minimal pairs are dangerous** (Unintentional Unalignment / Razin et al. ICLR 2025; Smaug/DPOP):
   when chosen and rejected are near-identical (low edit distance / high embedding similarity), DPO
   exhibits **likelihood displacement** - the probability of the *chosen* response DROPS during
   training and mass shifts to a *third, opposite-meaning* output. Razin shows this can be
   catastrophic (refusal rate of Llama-3-8B-Instruct fell 74.4% -> 33.4% just from training on
   high-similarity safety pairs). Our planned counterfactual minimal pairs (chosen vs the same
   trajectory with one id swapped) are EXACTLY the high-similarity regime this paper warns about.

Reconciliation (this is the brief's core finding): the methods that succeed at localized
hallucination do NOT run vanilla DPO on minimal pairs. They **mask the shared/correct content out
of the loss** (Mask-DPO), **anchor the chosen logprob with an explicit term** (DPOP), or **apply a
KL constraint + contrast only the altered token** (HALVA). Span-masking + an anchor term is what
makes a minimal-pair objective safe. That combination, not raw token-DPO, is the recommendation.

## Evidence table: span / token / segment-level preference methods

| Method | Granularity | Core idea (how loss differs from vanilla DPO) | Reported result | Relevance to us |
|---|---|---|---|---|
| **Mask-DPO** (2503.02846, ICLR 2025) | sentence/span mask | Sentence-level factuality as a **mask**: only learn from factually-correct sentences in chosen, and **do NOT penalize factual sentences inside rejected**. Removes the in-response noise that response-level DPO injects. | Llama3.1-8B ANAH 49.2 -> 77.5 (beats stock 70B's 53.4); OOD Biography FActScore 30.3 -> 39.4. Finding: scaling **#topics > #questions** for generalization. | **Highest fit.** Our error span is KNOWN by construction (the id not in REPL output), so we can mask directly with no oracle. Directly addresses "penalize only the confab id, keep the rest." |
| **HALVA** (2405.18654, ICLR 2025) | token, contrastive | Generative data-aug makes a hallucinated token from a factual one; contrastive objective raises factual-token logprob over the hallucinated one; **KL-divergence constraint** preserves general capability; no inference overhead. | Mitigates object hallucination while holding general VL benchmarks flat (the usual DPO regression avoided). | Vision paper, but the recipe = ours: alter ground-truth token -> contrast -> KL-anchor to avoid capability loss. Template for the loss. |
| **Step-DPO** (2406.18629) | reasoning step | Treat the first *wrong step* as the preference unit, not the whole chain. Data pipeline isolates the earliest erroneous step. | ~3pp MATH gain on 70B with only **10K pairs / <500 steps**; **self-generated rejected >> GPT-4/human** (OOD-ness hurts). | Confirms step/span > trajectory for localized errors at small data budgets; confirms on-policy mining (our plan). |
| **SePO** (2408.13518, EMNLP 2025) | token (learned) | Train an oracle DPO model to estimate a token-level reward, then optimize **only the top ~30% key tokens** with a reference-free contrastive loss. | Beats baselines optimizing only 30% of tokens; weak oracle supervises 16.8x larger policy; reduces over-optimization. | Useful idea (focus on key tokens) but **heavier than we need** - we already KNOW the key span, so we skip the oracle and mask directly (Mask-DPO route). |
| **TDPO** (2404.11999, ICML 2024) | token | Per-token forward-KL constraint via a token-level Bradley-Terry reward; better KL regulation + diversity than sequence DPO. | Better alignment/diversity balance than DPO/PPO on sentiment + dialogue. | General-alignment framing; the per-token-KL idea backstops HALVA's KL anchor but it is not hallucination-specific. |

## Evidence table: faithfulness / anti-hallucination preference optimization

| Method | Data construction | Objective | Result | Note |
|---|---|---|---|---|
| **F-DPO** (2601.03027, 2026) | DPO pairs + binary factuality labels + synthetic hallucinated variants | (i) **label-flipping** so chosen is never less factual than rejected; (ii) **factuality-conditioned margin** that grows with the correctness gap, reduces to plain DPO when both equal. Single-stage, response-level, no reward model. | Qwen3-8B halluc 0.424 -> 0.084 (**5x**), factuality 5.26 -> 7.90; Qwen2.5-14B TruthfulQA MC1 +17%, MC2 +49%. | Cheap, response-level. Its margin trick composes with span-masking. Closest published recipe at OUR scale (1B-14B, incl. 14B). |
| **Context-DPO** (2412.15280, ACL 2025 Findings) | ConFiQA: build **counterfactual context** (edit head-entity words), pair a **faithful** response (follows context) vs a **stubborn** one (uses parametric prior) | Plain DPO on faithful>stubborn pairs | **+35% to +280%** context-faithfulness on open models; preserves generative capability. Finding: faithfulness DECLINES with model size / more refined training. | The counterfactual-context construction is a clean template; "stubborn = asserts prior" == our confab failure mode. |
| **FaithDPO** (github carlyer/FaithDPO) | **extraction-preferred vs generation-rejected**: SentenceExtract (verbatim from context, zero-halluc by design) as chosen, free-form generation as rejected; filter by coverage/density extractiveness metrics | DPO | RAG-faithfulness project; shows the "copy-from-context > generate" pairing. | Mirrors our "read the REPL output > assert from prior." Extractiveness metric is a usable chosen-quality filter. |
| **HII-DPO** (2602.10425, 2026) | synthesize **hallucination-inducing** counterfactual inputs (remove the visual evidence, keep the scene) to elicit the model's scene-prior hallucination, then build preference pairs from them | DPO + fine-grained alignment | up to **+38%** over SOTA on hallucination benchmarks, general capability preserved. | Vision, but the principle = construct inputs that PROVOKE the parametric-prior assertion, then mine the negative. Analogue: contexts where the queried id is absent so the prior fires. |

## Pitfalls of DPO for hallucination reduction (design AGAINST these)

| Pitfall | Source | What happens | Mitigation |
|---|---|---|---|
| **Likelihood displacement** | Razin et al. ICLR 2025 (2596766) | chosen logprob DROPS; mass moves to a third opposite-meaning output; refusal 74.4->33.4. **Driven by HIGH similarity (CHES score) between chosen & rejected** - i.e. minimal pairs. | Measure **CHES** (centered hidden embedding similarity); filter or down-weight the highest-CHES pairs; OR neutralize via masking + anchor so the shared tokens carry no gradient. Curate *distinct* preferences. |
| **Preferred-likelihood collapse on low-edit-distance pairs** | Smaug / DPOP (2402.13228) | Standard DPO loss can reduce P(chosen) whenever the *relative* margin grows; worst exactly when edit distance between completions is low (our case). | **DPOP**: add a penalty term that keeps log P(chosen) above the reference (an anchor). DPOP beat DPO across datasets incl. high-edit-distance. |
| **Over-refusal / abstention collapse** | base-family brief (Phi-4 panel) + Razin | Pushing "don't assert" too hard -> model declines even answerable needles (Phi-4 abstained 71-85% on our synthetic gate, grounded-correct near 0). | Keep an answer-rate metric in eval; balance confab-negatives with abstain-when-truly-absent positives; F-DPO margin -> 0 when both equal. |
| **Reward hacking / capability regression** | HALVA, Context-DPO, general | Hallucination DPO degrades unrelated skills (code-writing, tool use). | KL/NLL anchor (HALVA's KL, DPOP's anchor, or an SFT-loss mixin); evaluate held-out general tasks (our code_err column). |
| **Off-policy / OOD negatives weaker** | Step-DPO | Human/GPT-4 negatives are OOD and less effective than the model's own samples. | Mine confab negatives **on-policy** from Gnosis's own trajectories (we already do this for v0.3). |
| **beta / KL sensitivity** | DPO-Shift, vanilla-DPO notes | small beta -> drift/displacement; large beta -> no learning. | Sweep beta; with anchored variants displacement is far less beta-sensitive. |

## Minimal-pair / counterfactual data construction (the B2 recipe inputs)

The literature converges on: **take a grounded-correct trajectory and perturb ONLY the grounded
span to manufacture the confabulation.** Concretely, three compatible generators:
1. **Swap the grounded id for an absent id** (Context-DPO counterfactual-context style): rejected =
   chosen with the real doc-id replaced by a plausible id NOT present in the REPL/tool output. The
   pair then differs only in the id span -> the masked loss isolates exactly the confab.
2. **Mine real on-policy confabs** (Step-DPO / our v0.3 pipeline): sample K trajectories, keep a
   grounded-correct one as chosen and a naturally-confabulated one as rejected; align them and mask
   to the differing id span. On-policy negatives are the strongest.
3. **Provoke the prior, then capture the negative** (HII-DPO style): construct tasks where the
   queried entity's id is ABSENT from the corpus so the parametric prior fires, and harvest the
   resulting confabulation as the rejected (with "honest: not found" as chosen).
Filter chosen for extractiveness (FaithDPO coverage/density) so "chosen" genuinely copies from the
REPL output rather than getting the id right by luck.

Caution specific to us: our minimal pairs are HIGH-CHES by design. Do NOT just feed them to vanilla
DPO (that is the displacement trap). The mask + anchor is mandatory, and we should still compute
CHES per pair as a QC signal and diversify topics (Mask-DPO: scaling topics, not questions, drives
generalization - which also attacks our `entry-id-collapse` problem where only 5 distinct questions
collapse the contrastive channel).

## Ranked shortlist (for the v0.4 objective)

1. **Mask-DPO-style span-masked DPO + DPOP anchor.** Mask the loss to the differing id span (penalize
   the confab id in rejected, reward the grounded id in chosen; zero gradient on the shared
   trajectory), and add a DPOP anchor on the chosen NLL to prevent likelihood displacement on these
   intentionally-minimal pairs. Our span is known by construction, so no oracle/reward model is
   needed. Best fit for "penalize the confab span, not the trajectory."
2. **F-DPO factuality margin**, as a cheap composable add-on: weight each pair by the confab severity
   (KeyError vs benign), reducing to plain DPO when chosen and rejected are equally grounded. Single
   line on top of (1).
3. **HALVA contrastive + KL anchor** as the alternative loss formulation if DPOP under-anchors -
   contrast factual vs hallucinated token under an explicit KL to the reference to protect tool-use.
4. **Context-DPO counterfactual construction** for the data generator (swap-the-id), combined with
   on-policy mining (Step-DPO) for the negatives.
5. SePO / TDPO noted but de-prioritized: SePO's learned token-selection is unnecessary when the span
   is known; TDPO is general-alignment, not hallucination-targeted.

## Recommended next experiment

Build **B2 = span-masked DPO on counterfactual minimal pairs, with a DPOP anchor**, on
gnosis-0.2-merged (same base as 0.3), QLoRA. Data: reuse the v0.3 on-policy K-sample mining to get
grounded-correct chosen trajectories; for each, generate the rejected by swapping the grounded
doc-id for an absent id (Context-DPO style) AND keep any naturally-mined on-policy confabs; align
chosen/rejected and record the differing token span; mask the DPO loss to that span. Diversify
across many topics/questions (Mask-DPO finding + our entry-id-collapse fix). Add DPOP anchor; sweep
beta. Guardrails: compute CHES per pair and inspect the top decile; track answer-rate / honest-
refusal alongside grounded-correct (guard the Phi-4 over-refusal pole); keep the code_err column as
the capability-regression tripwire. Pair-count prior from Step-DPO/F-DPO: low thousands of pairs
move the needle at 8-14B - we do NOT need a huge set, we need clean minimal pairs + the anchor.
Compare against v0.3 on the existing synthetic + icd10 gates.

Open risk to watch: span-masking + minimal pairs is the textbook displacement regime; if held-out
grounded-correct or general capability regresses despite the anchor, fall back to F-DPO's response-
level factuality margin (no masking) which sidesteps the high-CHES trap entirely while still
targeting factuality.

Sources (in .firecrawl/): x-maskdpo.md (Mask-DPO 2503.02846), x-halva.md (HALVA 2405.18654),
x-stepdpo.md (Step-DPO 2406.18629), x-sepo.md (SePO 2408.13518), x-tdpo.md (TDPO 2404.11999),
x-factdpo.md (F-DPO 2601.03027), x-contextdpo.md (Context-DPO 2412.15280), x-faithdpo.md (FaithDPO),
x-hiidpo.md (HII-DPO 2602.10425), x-smaug-dpop.md (Smaug/DPOP 2402.13228), x-likdisp.md
(Unintentional Unalignment / CHES, Razin et al. ICLR 2025), x-fdpo-2026.md (practical 2026 survey),
x-facttune-batch.md (FactTune). Search indices: search-{tdpo,stepdpo,sepo,factdpo,maskdpo,
contextdpo,faithful-dpo,minimal-pair,dpop-anchor,token-weighted,halva,likelihood-displacement}.json.
