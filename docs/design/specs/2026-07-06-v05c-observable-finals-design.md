# v0.5c: observable-evidence refusal finals (design)

Amends the v0.5 SFT refusal-curriculum spec after the PMI probe
result and the v0.5b stop
memo (`runs/v05b-gate/verdict.md`). Fork decision 2026-07-06: one bounded,
probe-gated attempt (option B) before honoring the stop memo.

## Problem

The probe showed the 81 final-refusal completions are briefing-keyed
(ref-induced +1.16 nats at trained tokens, transferable -0.03): the canonical
refusal was cloned bare, with no student-observable trigger. The 252 search
steps are clean. So the existing trajectories are salvageable; only the
finals need new targets.

## Change

Rewrite ONLY the 81 final completions in `v05_refusal_steps.jsonl`, emitting
`v05c_refusal_steps.jsonl`:

- Evidence summary FIRST, derived from the record's own prompt (the REPL
  history the student sees at inference): number of model REPL steps and the
  distinct search terms actually tried, parsed from model-turn repl blocks
  (system-prompt example code excluded). No fabricated counts or terms.
- Canonical refusal sentence LAST, so its tokens are conditioned on the
  in-completion evidence text (this ordering is what buys transferable
  support at the probe gate).
- Shape preserved exactly: repl answer-set records keep the
  `answer["content"] = ...` / `answer["ready"] = True` block; anti-echo
  records stay plain text; both keep the `<turn|>\n` suffix.
- Search-step records pass through byte-identical.

## Gate (before ANY training)

Re-run the PMI probe on `trajectories/sft/v05c_refusal_steps.jsonl`
on the rewritten finals. Accept iff, at the rewritten final tokens,
transferable-at-token > 0 and ref-induced-at-token no longer dominates
(expect smaller absolute numbers than the v05 finals: part of the +1.16 was
the briefing literally dictating the canonical sentence). Reject -> STOP the
v0.5 line per the stop memo, with finality.

If the probe passes: retrain ep1 on the v0.5b anchor-all blend with finals
swapped (single-variable change vs v05b), then the strict-superset librarian
gate. GPU steps blocked on user release (GPU hold 2026-07-06).
