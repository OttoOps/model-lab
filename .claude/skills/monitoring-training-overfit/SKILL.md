---
name: monitoring-training-overfit
description: Use when a long training run (DPO/SFT, often a hand-rolled loop with no HF Trainer) writes per-step metrics to a log and rotating checkpoints, has no held-out validation set, and you want to catch overfitting/memorization and notify or auto-stop before it over-trains - without babysitting it.
---

# Monitoring a training run for overfitting

## Overview
Long runs (2-3 hr DPO/SFT) over a small, repeated dataset memorize late. With no validation set you must judge overfitting from noisy training logs. **Core principle: a self-paced watcher wakes per checkpoint and delegates the judgment to a fresh CHEAP-model (Haiku) analyst agent that SMOOTHS the noisy per-step metric and is epoch-aware.** Brittle fixed-threshold scripts false-alarm constantly here; a smoothing analyst does not. The watcher then notifies / auto-stops per policy and preserves the best pre-overfit checkpoint before it is pruned.

## When to use
- Hand-rolled training loop (no HF Trainer callbacks), per-step log line + `checkpoint-<step>/` dirs with `--keep-last` rotation.
- Small dataset trained multiple epochs (memorization shows up on the 2nd+ pass).
- No held-out val set, so overfitting must be inferred from training loss/margin.
- You want unattended early-stop with a human-in-the-loop or auto-stop.

## The loop (self-paced watcher + per-checkpoint analyst)
1. **Watcher = you, self-paced via `ScheduleWakeup`** (~270s, under the 5-min cache window, matched to the per-step rate). Do NOT use a background shell `while` loop or cron - checkpoint writes fire no harness notification, and a timed self-check is cleaner and rule-respecting.
2. Each tick: read the log, find the latest checkpoint step `L`. If `L > last_analyzed`, **spawn a FRESH Haiku analyst** (`Agent` with `model: 'haiku'`) pointed at the brief + log; it returns a verdict.
3. Apply the policy (notify / auto-stop / status), set `last_analyzed = L`, reschedule. End when the process exits or you auto-stop.

The analyst brief lives in `analyst-brief-template.md` (adapt the metric semantics + thresholds to your run). Put a filled copy next to the run's log and have each spawned analyst read it.

## Watcher prompt template (pass to ScheduleWakeup each tick)
```
[overfit-watcher tick - LAST_ANALYZED=<n>]
Spawn a FRESH Haiku analyst each tick (NEVER SendMessage/resume an old one - resume reverts the
model override back to the session model, silently dropping Haiku). Steps:
1. L = latest checkpoint step from the log; check the training process ALIVE; check for the
   done-marker (e.g. 'Saved adapter').
2. If FINISHED/GONE: one final analyst read, report best checkpoint to user, DO NOT reschedule.
3. If user already answered a pending stop question: follow it, don't re-ask.
4. Else if L > LAST_ANALYZED: spawn Agent{subagent_type:'general-purpose', model:'haiku',
   prompt:"Read <brief path>, read <log path>, return the verdict block for step L"}. VERIFY its
   flag against the smoothed numbers + epoch yourself, then:
     - confirmed memorized (epoch>=2, smoothed loss<thr AND margin>thr AND STILL CLIMBING): AUTO-STOP
       (kill the training PYTHON by explicit PID - not the shell wrapper - stop telemetry, confirm GPU
       idle + no orphans), NOTIFY user + recommend the preserved best checkpoint. DO NOT reschedule.
     - approaching (thresholds crossing but flat/uncertain): NOTIFY user; keep running; reschedule.
     - healthy/plateauing/epoch-1: brief status; reschedule.
   Set LAST_ANALYZED=L.
5. Reschedule: ScheduleWakeup delaySeconds 270, same prompt, updated LAST_ANALYZED.
```

## Non-obvious rules (this is where naive monitors fail)
- **Smooth, never react to one step.** A per-step printed metric is often a SINGLE sample (e.g. the last pair of the accumulation window) and is very noisy - a lone spike is not a trend. Judge on a 3-5 step smoothed value.
- **Be epoch-aware.** Low loss / high margin in EPOCH 1 is NOT memorization - the model has not seen any example twice yet (easy examples just separate well). Only flag from epoch 2+ (pairs repeated), and only when smoothed thresholds genuinely hold.
- **Spawn fresh; never resume.** Resuming an agent (SendMessage) reverts to the session model - the Haiku override only applies at spawn. Each tick = a new `Agent` call with `model:'haiku'`. The analyst rebuilds the trend by re-reading the whole log, so no continuity is lost.
- **Preserve the best checkpoint BEFORE it is pruned.** With `--keep-last K`, the healthy pre-overfit checkpoint gets auto-deleted within K steps. The moment overfitting onset is suspected, `cp -r` the last-healthy checkpoint to a name OUTSIDE the `checkpoint-*` rotation glob (e.g. `<run>-plateau<step>`).
- **Use a CHEAP model for the analyst.** It does ~5 numbers of arithmetic + a threshold call per checkpoint, dozens of times - Haiku is plenty and keeps the monitoring cost negligible. Do not run it on the orchestrator's model.
- **Kill the right PID.** `pgrep -f` matches the shell wrapper too; kill the actual `.venv/bin/python ... train_*` PID, then confirm GPU idle + no `venv/bin/python` orphans.

## Common mistakes
| Mistake | Fix |
|---|---|
| Fixed threshold on raw per-step loss/margin | Smooth over 3-5 steps; thresholds on the smoothed value |
| Flagging memorization in epoch 1 | Epoch-1 guard: no overfit flags until pairs repeat (epoch 2+) |
| Background `while`/cron poller | Self-paced `ScheduleWakeup` (~270s) |
| Resuming the analyst to "keep context" | Fresh spawn each tick; it re-reads the log (resume drops the model override) |
| Trusting `--keep-last` to retain the good checkpoint | Copy the last-healthy checkpoint out of the rotation glob at onset |
| Deterministic script "is enough" | Noisy, no-val-set, epoch-structured signal needs judgment, not brittle thresholds |

## Real-world impact
Caught DPO memorization onset at epoch 2 (margins jumped from a healthy ~4.6 plateau to ~10-11 with loss pinned at 0 on the repeated pairs), stopped at the plateau checkpoint, and avoided ~1.5 hr of over-training - while correctly ignoring multiple single-pair spikes in epoch 1 that a threshold script would have false-stopped on.
