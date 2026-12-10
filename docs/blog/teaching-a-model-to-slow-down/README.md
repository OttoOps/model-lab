# Teaching a Model to Slow Down

A six-part engineering series on cloning a founder's voice for compliance
training, discovering the clone would not pace itself, and the five days of
instrumentation, forensics, and one successful retrain that followed, plus a
sixth part auditing the reference clip that survived all of it. Audience:
engineers, applied-ML practitioners, and technical operators. Final copy is in
`final-<slug>.md`; `draft-*` and `rev-*` are the working history.

## Parts

| # | Slug | Title | One line |
|---|------|-------|----------|
| 1 | `voice-that-would-not-slow-down` | The Voice That Would Not Slow Down | A voice clone that was recognizably the narrator and 23 percent too fast, a time-stretch shortcut that turned the pacing gate green without fixing anything, and the frozen, un-gameable gate we rebuilt first. |
| 2 | `paper-tube-and-the-confounded-flag` | The Paper Tube and the Confounded Flag | Forensics on the quiet defect: length did not predict drift, content did more than position, and a single CLI flag was moving two variables at once. Ends with two independently counted defects. |
| 3 | `three-runs-with-a-frozen-lever` | Training Around a Frozen Lever | The systemic failure: the stop head, the only parameter group that can move pace, never trained in any completed LoRA run, on a corpus mislabeled against the wrong clock, in a prompt format production never sends. |
| 4 | `the-run-that-worked` | The Run That Worked | Retrain2: declicked corpus with preserved timestamps, tercile-matched prefixes, and a stop head trained for the first time, with the pre-rent gates and on-pod preflight that made it verifiable. |
| 5 | `what-five-days-of-being-wrong-taught-us` | What Five Days of Being Wrong Taught Us | The transferable rules, each paid for by a named failure, plus the open ledger of what is still broken. |
| 6 | `the-reference-nobody-audited` | The Reference Nobody Audited | The pace reference conditioning every production render was a synthetic clip nobody had listened to. Four arms, 216 renders: it moves cadence, not rate, the rate instruments returned a true null, and the ear caught what they could not. |

Note on Part 3: the slug (`three-runs-with-a-frozen-lever`) is retained for
cross-links and file naming, but the display title is "Training Around a Frozen
Lever." The sources support "every completed LoRA run" rather than a specific
count of three, so the title was corrected and the slug left stable.

## Publication order and cadence

Publish strictly in order 1 through 6; each part opens by naming what the prior
one established, and Parts 3 through 6 depend on the two-clock distinction
(overall wpm vs `wpm_phonation`) introduced in Part 3.

Suggested cadence: one part per week, Tuesday. Six weeks total.

- Parts 1 and 2 are the hook and the forensics; a week between them lets the
  "two defects, not one" payoff land.
- Parts 2 and 3 are the largest tonal step (external symptom to internal
  process failure). Keep the full week.
- Parts 4 and 5 can run closer together if the schedule compresses; publishing
  them in the same week is acceptable, Part 4 Tuesday and Part 5 Thursday.
- Do not lead the series with Part 3 or Part 5 as a standalone, even though both
  read as self-contained essays. Both spend numbers Part 1 establishes.
- Part 6 is an epilogue and must follow Part 5 by at least a week. It corrects a
  number Part 5 published and closes one of Part 5's ledger items, so the ledger
  needs time to read as closed before it is reopened.

Cross-links: every part links back to the parts before it by slug; Part 5 links
to all four before it and Part 6 to all five. If slugs change at publication
time, update the header lines of Parts 5 and 6 and the closing tease of Parts 1
through 4.
