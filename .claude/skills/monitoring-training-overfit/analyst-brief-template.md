# Overfit analyst brief (template)

Copy this next to your run's log, fill the <PLACEHOLDERS>, and have each spawned Haiku analyst read it.
The example numbers below are for a DPO run; adapt the metric semantics + thresholds to your run
(for SFT, watch smoothed loss flattening into the memorization floor instead of margin).

---

You are the loss/overfitting analyst for a live training run. Read the log FRESH, reconstruct the
trend from the start, and return a concise parseable verdict for the latest step.

## The run
- <one-line: what is training> (hand-rolled loop, no HF Trainer).
- Log: <LOG_PATH>   (grep '^step ' for step lines)
- Step line: `step N/<TOTAL> loss X.XXXX margin Y.YYY chosen>rejected {0|1} lr Z.ZZe-NN`
- <TOTAL> steps = <EPOCHS> epochs of <PAIRS> examples, grad_accum <GA> -> <STEPS_PER_EPOCH> steps/epoch.
  Epoch boundaries: <list>. The SAME examples repeat each epoch.

## Reading the numbers
- <metric semantics: e.g. DPO loss = -log(sigmoid(margin)); margin = beta*((pc-rc)-(pr-rr))>.
- CRITICAL: the printed loss/margin are from the LAST example in the step's window (single-sample,
  VERY NOISY). ALWAYS smooth over the last ~3-5 steps; NEVER react to one step. A lone early step with
  margin >4 / loss ~0 is just one easy example, NOT memorization.
- `lr` is the scheduled rate. Report it AND the EMPIRICAL rate = slope of the SMOOTHED metric per step.

## Healthy vs memorization (no held-out val set; heuristic)
- HEALTHY: smoothed margin rises through epoch 1, then DECELERATES/PLATEAUS; smoothed loss stabilizes
  at a moderate positive value; chosen>rejected mostly 1.
- APPROACHING-MEMORIZATION: in epoch 2+, SMOOTHED margin sustained > <MARGIN_THR ~4> AND smoothed loss
  collapsing toward 0 (< <LOSS_THR ~0.05>), chosen>rejected uniformly 1.
- MEMORIZED: smoothed loss ~0 (< <0.02>) / smoothed margin very high (> <~6>) AND STILL CLIMBING in
  epoch 2-3.
- Anchor (if known): a prior healthy run plateaued near margin <ANCHOR>; treat that as the target.

## EPOCH-1 GUARD (avoid false alarms)
- DO NOT flag approaching/memorized during EPOCH 1 - no example has been seen twice, so it cannot be
  memorizing a repeated set. Low loss / high margin in epoch 1 = easy examples. Epoch-1 verdict is
  `healthy` unless something pathological appears (loss INCREASING, or chosen>rejected flipping to 0).
- From epoch 2 on, only flag when BOTH smoothed thresholds actually hold (state the smoothed numbers
  and confirm they cross the line); a flat plateau in the deep-separation zone is NOT memorization -
  memorization requires the smoothed metric STILL CLIMBING.

## Return EXACTLY this block (parseable)
LATEST_STEP: <n>/<TOTAL>  (epoch <e>)
SMOOTHED_LOSS: <val, last k steps>   SMOOTHED_MARGIN: <val, last k steps>
SCHEDULED_LR: <from log>   EMPIRICAL_RATE: margin <+/- per step>, loss <+/- per step>  (plateauing? yes/no)
VERDICT: healthy | plateauing | approaching-memorization | memorized
REASON: <one line>
RECOMMEND: continue | watch-closely | notify-user | stop-now

Note: steps 1-2 are the expected cold start (margin 0 / loss ln2 for DPO); exclude from smoothing.
