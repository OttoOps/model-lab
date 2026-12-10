# Purified OPSD (OPSD-PMI): summary and relevance to this project

Paper: "Purified OPSD: On-Policy Self-Distillation Without Losing How to Think"
(Shen et al., Zhejiang University + Tongyi Lab, arXiv:2607.02234v1, 2026-07-02).
Local scrape: `.firecrawl/arxiv-2607.02234.md`. Assessed 2026-07-06, immediately
after the v0.5 ep1 refusal-curriculum gate FAIL, which is context for why we
read it: three separate training efforts here have destroyed search behavior
while chasing outcome supervision, and this paper names a mechanism.

## What the paper shows

Setting: on-policy self-distillation (OPSD) for long chain-of-thought reasoning
models. The student generates trajectories on-policy; a privileged teacher (the
SAME frozen base model, but shown the reference solution) supervises each token
via JSD to the teacher distribution. Standard OPSD reliably fails on long-CoT
models (Qwen3-8B/4B, R1-Distill-7B, OLMo-7B-Thinking): at best marginal
short-lived gains, usually degradation, corroborated by two concurrent papers.

Mechanism (their novel decomposition). Build a second probe teacher: the same
model conditioned on the reference WITHOUT the question. This splits the
teacher's per-token update into:

- reference-induced component (log pi_ref - log pi_theta): supervision that
  exists even with no question, i.e. information the student can never have at
  inference; and
- inference-transferable component (log pi_T - log pi_ref): the
  question-conditioned correction that remains useful at inference.

Measured across checkpoints, the reference-induced component dominates the
total update in BOTH direction (cosine stays high) and magnitude (its norm
fraction exceeds 1.0; the transferable part partially cancels it). The student
rote-memorizes reference shortcuts. Observable symptom: epistemic markers
("Wait", "Maybe", "Let me think") either collapse uniformly (Qwen3-8B, 73K to
40K) or explode degenerately onto a single token (R1-Distill "Wait" 34K to
83K). Accuracy declines while this happens; early damage persists even after
the memorization saturates.

Fix (OPSD-PMI). Distill from a purified target instead of the raw teacher:

    P_target = softmax( log pi_0(question only) + (1/beta) * clip(center(
                 log pi_T - log pi_ref )) )

i.e. take the clean base distribution (question, no reference), add the
PMI-style residual that isolates the question-conditioned correction, with
mean-centering and tanh soft clipping (c=10) for stability. This is provably
the optimal target of a KL-regularized objective with the residual as reward.
Cost: two extra no-grad forward passes of the frozen base per step (<10%
wall-clock, LoRA rank 64 students).

Results: OPSD-PMI beats base AND standard OPSD on every model x dataset pair
(e.g. Qwen3-8B avg 61.8 base / 60.9 OPSD / 66.0 PMI on DASD-10K), training is
stable across checkpoints (no early-stopping cliff), and epistemic marker
counts and distributions stay at baseline. Robust to c and beta.

## Why this rhymes with our failures

The abstract pattern: outcome-anchored supervision built from privileged
information trains surface shortcuts and destroys the exploratory behavior the
model needs at inference. We have hit this three times:

1. **12B DPO NIAH regression** ([[12b-dpo-niah-regression]]): DPO collapsed the
   REPL strategy from direct string ops to llm_query-only, NIAH 89% to 39%.
   Same shape as their R1-Distill "Wait" explosion: the behavior distribution
   degenerates onto one mode. Our strategy-mix gate metric is a crude
   epistemic-marker tracker.
2. **v0.5 KTO / ADR-0005**: preference pairs built from reference answers
   (swap-id pairs, 133/156 sharing fake id '100.1') trained id-commitment, not
   refusal judgment; wrongs became blanket refusals and needle retrieval
   degraded. ADR-0005's "refusal boundary migration" is a reference-induced
   shortcut dominating the transferable signal, in their vocabulary.
3. **v0.5 ep1 SFT gate FAIL (2026-07-06)**: teacher refusal trajectories were
   generated under a privileged briefing (teacher TOLD the ask was uncovered
   and search bounded); the student cloned refusal-shaped finals and paid with
   covered-ask citations (-3/20). The trade the strict-superset gate caught is
   consistent with cloning behavior whose trigger condition (the briefing) the
   student cannot observe at inference.

Caution on the analogy: the paper is token-level ON-policy distillation for
long-CoT math. Our failures are off-policy SFT cloning and preference tuning
(DPO/KTO). The mechanism rhymes; it is not proven to be the same cause. What
the paper adds is (a) a named, measurable decomposition and (b) evidence that
purifying the privileged component rescues the method, which upgrades our
recurring anecdote into a testable hypothesis.

## Actionable for us

- **Data-building rule (immediate, free).** When constructing SFT/DPO targets
  from privileged-context trajectories, ask per record: could the student
  reproduce this behavior from what IT sees at inference? Anything keyed to
  teacher-only context (briefings, expected_answer, coverage class) trains a
  shortcut. Concretely: our refusal finals encode "refuse" without the
  student-observable evidence of exhausted search; a better target would key
  the refusal on the observable search trace (empty results across N queries),
  which the per-step records DO contain but the final-answer step does not
  make explicit.
- **Same-model privileged-teacher OPSD-PMI (medium effort, feasible).** For the
  librarian line, teacher and student share a tokenizer (both gemma-4 12B), so
  the method applies directly: student generates on-policy REPL trajectories,
  frozen v13-sft conditioned on privileged info (coverage label / gold doc ids)
  is the teacher, purified by the reference-only probe. Three frozen 12B
  forward passes + LoRA student is plausible on the 5090 (paper: <10% overhead
  at 8B). This is a new training paradigm for us, not a tweak; would need its
  own spec/plan and a serious VRAM probe.
- **Strategy-mix as a during-training monitor (cheap).** The paper tracks
  epistemic markers across checkpoints and treats violent shifts as the failure
  signal. We only compute strategy mix post-hoc at the gate. Emitting
  direct-op vs llm_query vs refusal-token counts per checkpoint during any
  preference/distillation run would catch collapse at step 50 instead of after
  a full run + gate eval.
- **Checkpoint-instability expectation (free).** Standard OPSD peaks early then
  decays; best checkpoint is early. Matches our v13 ep1-vs-ep2 overfit lesson
  and argues for keeping per-checkpoint gates (we already save every 30 steps)
  on any future preference-adjacent run.

## Not actionable for us (and why)

- **PMI purification on the Ornith path.** OPSD-PMI needs token-level logit
  arithmetic across teacher/probe/base/student, so all four must share a
  tokenizer. Ornith-1.0-35B is Qwen-family; gemma-4 is not. Cross-tokenizer
  distillation stays sequence-level cloning; no purified target exists there.
- **Retrofitting the fix onto DPO/KTO.** The purified target replaces the
  distillation distribution; DPO/KTO have no per-token teacher distribution to
  purify. The paper's insight applies to preference tuning only as a data
  diagnostic (audit pairs for reference-induced content), which ADR-0005
  already effectively did by hand for v0.4/v0.5-KTO. The preference line is
  frozen (ADR-0005) regardless.
- **Their exact epistemic markers.** "Wait"/"Maybe" markers are long-CoT
  thinking-token phenomena. Gemma-4 in prehend REPL dialect does not
  externalize uncertainty that way; our analogue is the strategy mix and
  refusal-token counts, not their marker list.
- **The reference-only-teacher decomposition as a v05b diagnostic.** Tempting
  (measure whether our refusal SFT signal is briefing-dominated), but our SFT
  is off-policy cross-entropy to fixed targets, not divergence to a teacher
  distribution; the decomposition has no direct analogue without first moving
  to an on-policy distillation setup. It becomes available only if we build
  the same-model OPSD variant above.
- **Their benchmarks/scale as evidence for our domain.** Competition math with
  verifiable answers, 1024-token completions, 20K-sample sets. Our corpus
  grounding task has no verifiable reward and 10-20x longer trajectories;
  transfer of the exact numbers should not be assumed.
