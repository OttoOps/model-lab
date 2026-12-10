# Series plan: "Teaching a Model to Slow Down"

Six parts. Audience: engineers, applied-ML practitioners, tech-curious operators.
Arc: mystery -> forensics -> systemic failure -> the run that worked -> lessons
-> the epilogue that reopens the ledger.

House rules for the whole series:
- No em dashes in authored copy.
- Every number in a draft must trace to a cited artifact under
  `docs/findings/tts-pacing/` or `scratchpad/`. If a draft wants a number that is
  not in the research pack, cut the sentence rather than estimate it.
- Two clocks exist in this story and they must never be conflated in prose:
  overall wpm (pauses included, anchor 141.81) and wpm_phonation (pauses
  excluded, corpus median 164.5). Part 3 is where the distinction is introduced
  deliberately; before that, use "pace" and give units on every figure.
- The narrator is a named principal, not an anonymous voice donor. Treat the voice as a
  person's professional asset throughout.
- Unsolved things stay unsolved on the page. Spectral drift is bypassed, not
  fixed. Say so every time it comes up.

---

## Part 1

- **slug**: `voice-that-would-not-slow-down`
- **working title**: The Voice That Would Not Slow Down
- **target length**: 1300-1500 words
- **beats drawn on**: `origin-and-cloning` (primary), `degradation-mystery` (setup only)

**Premise.** A two-person healthcare revenue-integrity shop needed its
credentialing course narrated in the voice of the person who actually knows the
material. They recorded 631.7 seconds of the narrator, cut 56 clips, trained a rank-32
LoRA on VoxCPM2, and shipped it. The clone was recognizably her and it was
wrong: the module rendered at 174.6 wpm against a 141.81 wpm anchor, with 24 of
24 cues and 60 of 61 rolling 45-second windows above the target band. The first
instinct was the obvious one, and it is the part of the story worth dwelling on:
a previous session had already "fixed" the pace with ffmpeg atempo factors
between 0.7920 and 0.9243. The gate went green. Per-cue variance collapsed from
The narrator's natural 15.6 percent CV to 1.2 percent, which is the sound of a metric
being satisfied instead of a problem being solved. This part sets the scene, the
stakes, and the moment the team froze honest gate constants (band 127.6-156.0
wpm, plus a CV floor of 0.025 specifically to make the time-stretch trick
unpassable) and started over.

**Beats to hit, in order.**
1. Who the narrator is and why a synthetic stranger would not do for compliance training.
2. The ship: 52/4 split, lora-r32-dn at step_0000400, merged as voxcpm2-narrator.
3. The measurement that ended the celebration: +23.1 percent, essentially everywhere.
4. The time-stretch dead end, and why an arithmetically passing gate was worse
   than a failing one.
5. Freezing the gate: 141.81 anchor, 10 percent tolerance, and the CV floor as an
   anti-cheat clause aimed at the team's own past self.
6. Tease: the pace overshoot was the loud defect. There was a quiet one too, and
   it sounded like a paper tube.

**Takeaway.** A metric you can satisfy by post-processing is not a
specification, it is a target. Write the anti-cheat clause into the gate before
you need it.

---

## Part 2

- **slug**: `paper-tube-and-the-confounded-flag`
- **working title**: The Paper Tube and the Confounded Flag
- **target length**: 1500-1700 words
- **beats drawn on**: `degradation-mystery` (primary), `click-forensics` (detector design)

**Premise.** Long renders degraded. Listeners described it as talking through a
paper tube: the voice's resonance character drifting as a scene ran on. The
natural hypothesis was length, because production was asking the model to do
something absurd. The longest training clip was 18.18 seconds, roughly 114
autoregressive steps; scene-03 is 143.84 seconds, roughly 899 steps. Nearly
eight-fold extrapolation. But the data refused to cooperate: Spearman rho
between scene duration and overshoot was 0.257 across six scenes, with scene-06
at 2.4x the training max producing the worst overshoot (+31.2 percent) and
scene-03 at 7.91x producing less (+26.2 percent). This part is the forensics
episode: the lenmatrix experiment that separated content from position (a
40-plus wpm gap between compliance prose and neutral library prose at identical
length, with no monotone rate rise across four nested lengths within any topic),
the reference-quality A/Bs that killed "the reference clip is noisy" (0.7
percent duration difference; within-reference draw variance exceeding
between-reference variance), and the code read that found the real confound: the
`--pace-ref` flag in `voxcpm-batch.py:74-80` changed two variables at once,
adding reference audio and dropping cfg from 2.0 to 1.5 in one `gen.update()`.
The comment above it claimed the reference clip's pace transfers directly. The
source said otherwise.

**Beats to hit, in order.**
1. The percept, named plainly, before any theory.
2. The out-of-distribution length argument, stated at its strongest.
3. The correlation that should have been there and was not.
4. lenmatrix: nested prefixes, four topics, four lengths. Content beats position.
5. c4 segmentation: the counter-evidence. Same text, shorter units, monotone
   slowdown 180.3 -> 168.7 -> 161.3 -> 158.6 -> 157.5 wpm. So position is real
   after all, just not the whole story.
6. The asymptote at ~157.5 wpm, which is the checkpoint's own short-form rate and
   still above the 156.0 ceiling. You cannot segment past the model's prior.
7. The confounded flag, and the CFG mechanism in `unified_cfm.py:128` that
   predicts the entire Phase 1 symptom fingerprint from one parameter.
8. DiT self-conditioning as the architectural floor: `prefix_feat_cond` is
   overwritten with the model's own patch every step, so the prompt's acoustic
   influence is displaced after 160 ms. Upstream issue #302 and the VoxCPM docs
   naming "gradual speed-up" as known and unfixed.
9. The base-vs-finetune drift comparison: base drifts as steeply as ft, so
   retraining cannot fix drift. Two defects, cleanly separated, only one of them
   fixable by data.

**Takeaway.** Before you can fix a system you have to know how many problems it
has. Most of this phase was spent buying the right to say "these are two
independent defects" out loud.

---

## Part 3

- **slug**: `three-runs-with-a-frozen-lever`
- **working title**: Three Runs With a Frozen Lever
- **target length**: 1600-1800 words
- **beats drawn on**: `frozen-stop-head` (primary), `lessons` (measurement-honesty notes)

**Premise.** This is the systemic-failure episode, and its subject is negative
knowledge: not what the training runs did, but what they silently did not do.
VoxCPM2 has no duration predictor. Utterance length is decided by the LM plus a
binary stop head, greedy argmax at `voxcpm2.py:1090`. The diffusion loss is
teacher-forced at a fixed frame count and therefore cannot move wpm at all. So
the stop head is the pace lever, and in every completed LoRA run - the shipped
lora-r32-dn, c8 Run A, the c9b probe - it was frozen. The train log prints
`requires_grad=False` for `stop_proj.weight`, `stop_proj.bias`, and
`stop_head.weight`. The shipped adapter contains 384 tensors and zero `stop_*`
keys, while the config specified `loss/stop` lambda 1.0. A non-zero loss weight
on a frozen module is an expensive no-op that leaves no trace in the loss curve.
Layered on top: the corpus was anchored to 142 wpm overall, which is the narrator's
pause-inclusive rate, roughly 30 wpm below her actual articulation rate, so
every bucket label was wrong at the goal level. And the corpus build spec
contradicted itself, labelling buckets from articulation rate in section 1 while
deriving tempo factors from 142 in section 6. Then the train/eval/production
mismatch: c8 trained 58.9 percent of rows with parenthesized pace descriptors,
then evaluated and served bare text. The adherence probe that would have caught
it was designed and never run, because round 1 failed first.

**Beats to hit, in order.**
1. Where pace actually lives in this architecture, and what is decorative.
2. The freeze prints. Three runs, one dead gradient path, no error message.
3. Why nobody noticed: healthy loss curves, and a checkpoint namespace nobody
   diffed against the config.
4. The wrong anchor: overall wpm vs wpm_phonation, and the internally
   inconsistent build spec that encoded both.
5. The rate-advice audit: four papers cited to justify manufacturing slow
   training audio by time-stretching, none of which say that. Provenance
   laundering as a research failure mode.
6. The train/eval/production mismatch and the probe that was never run.
7. Two failed escape hatches, both instructive:
   - Decode-time stop bias. WP1's per-step logit capture across 651 AR steps
     found stop margins from +0.46 to +11.78, a 25x range. No constant slows
     every cue comparably, and delaying the stop appends silence (invisible to
     the articulation metric) or hallucination.
   - Stronger prompting. `(speaking very slowly and deliberately, with long
     pauses)` made scene-02 hallucinate: STT returned "When the trolley is
     breathtaking..." Push a lever the adapter has learned to ignore and you get
     nonsense, not slowness.
8. The capacity result that closed the argument: the full fine-tune trained every
   non-VAE parameter, destroyed roughly 86 percent of base's pace-steering range
   (76.6 wpm down to 10.5 wpm), and moved the withheld-8 median the wrong way.
   More capacity, worse generalization, therefore the bottleneck is data.
9. Style prefix and continuation mode are mutually exclusive upstream. The two
   most promising inference-time levers cancel each other.

**Takeaway.** Assert what trained. A frozen parameter, a mislabeled target, and a
prompt format that only exists at training time all produce clean loss curves and
confident wrong conclusions. The cheapest instrument in this whole campaign was a
print statement listing trainable tensors.

---

## Part 4

- **slug**: `the-run-that-worked`
- **working title**: The Run That Worked
- **target length**: 1500-1700 words
- **beats drawn on**: `the-winning-run` (primary), `click-forensics` (declick pipeline)

**Premise.** Retrain2 fixed three things at once, because every prior run carried
all three defects and fixing one at a time would have proven nothing. First, the
corpus: the clone had learned the narrator's mouth clicks, emitting 42-55 detector
clicks per 64 seconds against base VoxCPM2's 10-15. The owner declicked the
source recording in Adobe Audition in place, preserving the sample count so
existing word-boundary timestamps transferred without rerunning forced
alignment, and each clip was re-cut by FFT cross-correlation against the
declicked master (median normalized peak 0.9922, 55 of 56 above 0.98, worst
0.6626, all above the 0.6 gate, offsets monotonically increasing). Second, the
prefix: 59 percent of training rows carried the production descriptor verbatim,
tercile-matched. Third, the stop head, trained for the first time in project
history. That third one nearly failed silently again: setting `enable_proj:
true` alone does not add the stop pathway, because the default
`target_proj_modules` list covers four cross-stage plumbing projections and the
stop Linears are wrapped in a separate loop. It needed an explicit
`target_proj_modules: ["stop_proj", "stop_head"]`. That was caught during local
staging, before a single GPU-minute was rented. The pod itself was an A100 80GB
spot instance whose public SSH flaked, worked around by hopping through a cheap
CPU relay pod in the same datacenter. An HF token leaked into a pod log and was
scrubbed and flagged for rotation in the verdict, which is the correct way to
handle it and worth showing.

**Beats to hit, in order.**
1. The three-point fix, and why it had to be simultaneous.
2. Declicking: in-place repair as a timestamp-preserving decision, and
   cross-correlation recut as the verification instrument.
3. Two detectors at two scales: pause-region clicks per short clip (>2 triggers
   owner review) for data quality, 64-second renders against base for output
   quality. Relative gate, same instrument on both sides, no absolute-threshold
   argument.
4. Pre-rent gates: the 48/48 stop-label audit (labels.sum()==1, labels[-2]==1,
   audio_mask[-2]==1, text_token[-1]==102), added because an identical
   misplaced-label bug had silently killed the Qwen lane.
5. On-pod preflight: 604 trainable tensors, stop pathway present, abort if not.
6. 30 epochs, duration sanity clean on all of them. The feared runaway stop head
   did not materialize.
7. Results, in order of what they prove:
   - clicks 15-20 per 64s, inside base's range, not identical to it. Report the gap.
   - adherence probe, run for the first time ever: 7.7s bare, 8.2s slow, 8.8s
     very slow. Strictly monotone. STT prefix-leak check clean 3/3.
   - withheld-8: median -23.1 wpm, 3 of 8 in band, against 0 of 8 in every prior
     run. The generalization gate finally moved.
8. The insight that changed production architecture: adherence is monotone at 8
   seconds and null at 90. Prompt influence decays with autoregressive distance.
   Scene-native renders of the winner sat at 190.9-192.9 wpm_phonation, above
   the ceiling; per-cue delivery lands 85-105 percent of authored duration. Hence
   "never evaluate a checkpoint scene-native and conclude."
9. The honest wrinkles: ep15 was the owner's ear preference, ep20 won on gates,
   and ep15 is kept as a named fallback. Punchy short-sentence cues meter hot at
   205-220 wpm_phonation while matching authored duration exactly, so
   duration-vs-authored is the primary signal for those and wpm_phonation is
   secondary. Spectral drift is bypassed by per-cue delivery, not solved.

**Takeaway.** The win was not a clever loss function. It was a preflight that
asserted the right tensors were trainable, an evaluation run at the length
production actually uses, and a generalization set the team could not talk its
way past.

---

## Part 5

- **slug**: `what-five-days-of-being-wrong-taught-us`
- **working title**: What Five Days of Being Wrong Taught Us
- **target length**: 1300-1500 words
- **beats drawn on**: `lessons` (primary), callbacks to all four prior parts

**Premise.** The campaign ran roughly five days from measuring the overshoot to
writing the verdict, which is only possible because the boring infrastructure
already existed: forced alignment on GPU (4.4x over CPU), per-candidate scoring,
a frozen honest gate. This closing part is not a victory lap. It is the set of
transferable rules, each one paid for by a specific failure earlier in the
series, plus an honest ledger of what is still broken. The through-line is that
almost every rule here is a form of the same discipline: make the system tell
you what it actually did, rather than inferring it from an artifact that looks
healthy.

**Beats to hit, in order.**
1. Assert what trained, every run. Print the trainable-tensor list, diff the
   checkpoint namespace against the config, and treat a loss term on a frozen
   module as a build error.
2. Name your metric's denominator. Overall wpm and wpm_phonation differ by ~30
   wpm on the same recording, and one wrong choice mislabeled an entire corpus.
   Forced alignment inflates by 10-15 percent by clipping word ends, so gate
   constants live on a specific scale and must be frozen with it.
3. Evaluate at the length you serve at. Scene-native said 191 wpm and failure;
   per-cue said in band. Both were true measurements of different things.
4. Keep a generalization set you cannot argue with. The withheld-8 are the
   fastest clips in the corpus, never trained on. 0 of 8 for three runs was the
   only honest signal in the campaign.
5. Make gates un-gameable before you need to. The CV floor exists because a prior
   session passed by time-stretching.
6. Cite honestly. The time-stretch corpus advice was attributed to four papers
   that do not contain it.
7. Ear is the last gate, always. The c4 candidate passed the frozen wpm gate at
   142.8 and was rejected for flat delivery, seam breath defects, and a segment
   containing hallucinated laughing that 303-of-303 forced-alignment coverage did
   not catch. Automated coverage is not comprehension.
8. Ops rules that earned their place: tailnet at bootstrap, tmux with terminal
   sentinels, the CPU relay pod for flaky spot-instance SSH, and rotate the token
   the moment it touches a log.
9. The open ledger. Spectral drift is architectural, bypassed by per-cue
   delivery, and the voice-anchor lane stays shelved. Clicks are at 15-20 versus
   base's 10-15, better but not equal. 3 of 8 withheld cues in band is a
   breakthrough and also five cues short. Production integration (declicked
   VOICE_REF, dropping the reference double-highpass at `generate-tts.mts:933`,
   per-cue prefix injection) was still pending at verdict time, and serving bare
   text to the new adapter would resurrect the exact mismatch the retrain fixed.

**Takeaway.** Most of this campaign was not fixing a model. It was building the
instruments that could tell the team it was wrong, then believing them.

---

## Part 6

- **slug**: `the-reference-nobody-audited`
- **working title**: The Reference Nobody Audited
- **target length**: 1800-2000 words
- **beats drawn on**: `pace-ref-abc-s2` renders (primary), model-lab ADR-0008,
  the course-site fix, callbacks to Parts 1, 2, 3 and 5
- **publication order**: sixth and last. Publish at least a week after Part 5.
- **dependencies**: Part 5 (its open ledger is this part's premise, and Part 5's
  10-to-15-percent claim is corrected here), Part 2 (the `--pace-ref` two-knob
  flag is the same flag, and A1 vs A2 is Part 2's pre-registered CFG isolation
  run finally executed), Part 3 (the two clocks), Part 1 (the 141.81 anchor and
  the frozen 127.6-156.0 band).

**Premise.** After retrain2 shipped, nobody had checked what the pace reference
wav was doing. Two different CLI arguments are both called "the ref":
`prompt_wav_path` carries voice identity, `reference_wav_path` (our `--pace-ref`)
is the pacing anchor, and production at `generate-tts.mts:963` passes only the
second. The clip it passed, `narrator-pace-ref.wav`, was TTS-generated, not the narrator.
A four-arm run (216 renders, 9 cues, 6 draws, paired by cue) split the flag's
hidden cfg 2.0 -> 1.5 override from the reference content and found the headline
null: no reference at matched guidance moves `wpm_phonation` by +0.00 +/-3.82.
The ear then picked the real-voice arm immediately, and re-metering on pause
structure explained why. The reference sets cadence, not rate.

**Beats to hit, in order.**
1. Open by naming the wrong file, not by teasing the result. Human stakes early:
   the course had been shipping a synthetic clip's pauses in the narrator's voice.
2. Two code paths both called "ref"; production takes only one of them.
3. The same confounded `--pace-ref` flag from Part 2, still shipping.
4. Four arms, paired by cue, with the caveats stated: length pinned at 9.870s,
   sample rate NOT pinned (B is 16 kHz, C is 48 kHz); 216 renders everywhere
   except the meter-ratio result, which drops one cold-start render and uses 215.
5. The three tiers of paired differences, each figure on a named clock.
6. The ear test, disclosed as what it was: one render per arm, one listener,
   blind to arm, unrecorded.
7. Pause structure re-metered. C has more pauses and less pause time; B is the
   only arm below the narrator's 0.835-0.881 phonation-ratio range.
8. the course-site fix and the near miss: two of three checks matched on genuinely
   different audio. Own the wrong source path, state the blast radius, credit the
   deploying engineer for holding the third check. ADR-0008's PCM-hash rule.
9. Its own section for the correction: the `artic-standard.json` header claim is
   falsified (ratio 1.187, not 10-15 percent lower), and Part 5's separate
   aligner word-end-clipping claim is left unsupported, not disproven.
10. Draw position has no effect; the burn-in was unnecessary.
11. The ledger again. Closed: prefix injection, model wiring, the reference clip.
    Open and named: the double highpass filter, course-100's stale audio, the
    unrotated HF token, the unscreened replacement clip, spectral
    drift, and the generated-audio-only conversion factor.

**Takeaway.** A null result retires the variable you measured, on the axis you
measured it, and says nothing about the axes you never thought to meter. Both
instruments were right and the first conclusion was still wrong.
