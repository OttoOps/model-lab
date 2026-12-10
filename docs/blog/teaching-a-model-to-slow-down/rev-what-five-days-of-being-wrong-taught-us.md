# What Five Days of Being Wrong Taught Us

*Part 5 of "Teaching a Model to Slow Down." [Part 1](./voice-that-would-not-slow-down) measured the overshoot and froze the gate. [Part 2](./paper-tube-and-the-confounded-flag) separated two defects. [Part 3](./three-runs-with-a-frozen-lever) found the lever that never trained. [Part 4](./the-run-that-worked) trained it.*

The whole campaign - from measuring a +23.1 percent pace overshoot to writing the retrain2 verdict - ran about five days. I want to be careful about what that number means, because it is the kind of number that gets misread as velocity. The five days were possible because we stopped and built the instruments before chasing a fix: the overshoot was measured on the afternoon of day one, the gate script was written that same window and its constants frozen by that evening, and forced alignment was running on GPU at 4.4x the CPU speed by that night. Every one of the failures in this series was found by an instrument, not by an insight. The insights came after, when we had to explain what the instrument was showing us.

That is why this closing part is a list of rules rather than a victory lap. Each rule below was paid for by a specific failure you have already read about. Nearly all of them are the same discipline wearing different clothes: make the system tell you what it actually did, instead of inferring it from an artifact that merely looks healthy.

## Assert what trained, every run

Every completed LoRA run carried the stop head - the only thing in this architecture that decides when an utterance ends - with `requires_grad=False`. The c8 train log said so plainly, at lines 738-751 and again at 963-971, and nobody read those lines because nothing else looked wrong: the loss came back healthy and the checkpoint namespace was the expected 384 tensors. Those 384 tensors included zero `stop_*` keys while the config specified a stop-loss lambda of 1.0, which means we were paying for a loss term on a module that could not learn, an expensive no-op that leaves no trace anywhere a person normally looks.

The fix costs almost nothing. Print the trainable-tensor list at run start and read it. Diff the checkpoint namespace against the config before you evaluate anything. Treat a non-zero loss weight on a frozen module as a build error that aborts the run, not a warning. For retrain2 this happened in two places: a staging source read caught that `enable_proj: true` alone does not touch the stop pathway - the default at `voxcpm2.py:147` never reaches the stop Linears at :234 and :236 - and the on-pod preflight then asserted 604 trainable tensors with the stop pathway present before the long run started. Without those two checks we would have burned a rented A100 producing another frozen run. The cheapest instrument in this whole campaign was a print statement.

## Name your metric's denominator

The narrator's overall words-per-minute, pauses included, is 141.81. Her articulation rate, pauses excluded, is roughly 30 wpm higher. Both are true measurements of the same recording, and the corpus build anchored to the wrong one, which mislabeled every pace bucket at the goal level - the spec even contradicted itself, deriving labels from one scale in section 1 and tempo factors from the other in section 6. On top of that, forced alignment inflates rate by 10 to 15 percent by clipping word ends, so a wpm number is only meaningful alongside the exact pipeline that produced it.

The rule: gate constants live on a specific measurement scale and get frozen together with it, as one artifact. A number without its denominator and its instrument is not a specification.

## Evaluate at the length you serve at

Scene-native renders of the winning checkpoint metered at 190.9 to 192.9 wpm_phonation, above the ceiling. Per-cue renders of the same checkpoint landed 85 to 105 percent of authored duration. Both measurements were correct, because prompt influence decays with autoregressive distance - the adherence probe was cleanly monotone at 8 seconds and null at 90. If we had evaluated retrain2 the way we evaluated everything before it, we would have written another failing verdict about a checkpoint that actually worked, and the production architecture would never have moved to per-cue delivery. Benchmark at production shape or accept that you are benchmarking something else.

## Keep a generalization set you cannot argue with

The withheld-8 are the fastest clips in the corpus and were never trained on. Every prior run that was measured against them - two - scored 0 of 8 in band, and that zero was the only signal in the campaign that no amount of motivated reading could soften. I will be honest about one thing here: before retrain2 we demoted the withheld-8 from kill gate to reported metric, on the argument that the run's goal was unfreezing the stop head, not clearing the hardest clips in the corpus. And then it moved anyway - 3 of 8 in band, median shift of -23.1 wpm - which is exactly why the result is credible. The set had no history of telling us what we wanted to hear, and this time it had no power to block the ship either, so it had no reason to be generous. Freeze the set before the first run, and if you change its role, change it before you see the results, in writing.

## Make gates un-gameable before you need to

Part 1's original sin was a gate that passed. A prior session time-stretched the renders with ffmpeg, the wpm arithmetic went green, and per-cue variance collapsed from the narrator's natural 15.6 percent CV to 1.2 percent - a metric being satisfied instead of a problem being solved. The frozen gate got a CV floor of 0.025 specifically to make that trick unpassable, and the clause was aimed at our own past selves, not an adversary. If a metric can be satisfied by post-processing, someone under deadline pressure will eventually satisfy it that way, in good faith, and believe they helped. Write the anti-cheat clause while you are calm.

## Cite honestly

The advice to manufacture slow training audio by time-stretching came into this project attributed to four papers. Three of the four never time-stretch at all. The fourth does, symmetrically, paired with an explicit duration token that hits the target at inference. None of them slows a corpus below the speed they want out of the model. Somewhere along the chain a plausible idea picked up citations the way a rolling snowball picks up gravel, and by the time it reached a build spec it read as settled literature. I have written and presented enough contract proposals to know provenance laundering is not an ML problem - it is cheap to commit and expensive to unwind, because everyone downstream reasonably assumes somebody upstream checked. Read the papers you cite, or cite fewer papers.

## Ear is the last gate, always

The c4 candidate passed the frozen gate at 142.8 wpm and I rejected it by ear, for flat delivery, breath defects at segment seams, and at least one segment of hallucinated laughing and mumbling - which 303-of-303 forced-alignment coverage did not flag, because coverage measures whether words aligned, not whether the audio should exist. Every automated gate in this pipeline answers a narrow question precisely. None of them answers "would you put this in front of a learner with the narrator's name on it." That question kept a human in the loop, and it stays there. It is also why ep15 survives as a named fallback even though ep20 won on gates: I liked the voice better, and the ear has outranked the metrics once already.

## The ops rules earned their place too

Tailnet at pod bootstrap, because public SSH on rented GPU boxes drops for ten to twenty minutes at a stretch and the CPU relay pod in the same datacenter was the difference between a workaround and a stranded run. Long jobs in tmux with terminal sentinels, so "still running" and "dead" are never the same silence. And when an HF token showed up in a pod log, it was scrubbed and flagged for rotation in the verdict itself - the token is compromised the moment it touches a log, whoever eventually reads that log.

## The open ledger

None of this is a claim that the system is done, so the ledger goes on the record. Spectral drift - the paper tube from Part 2 - is architectural, upstream, and bypassed by per-cue delivery rather than fixed; it will return the day anyone renders long-form again. Clicks sit at 15 to 20 per 64 seconds against base's 10 to 15: better than the 42 to 55 we started from, and still not equal to base. Three of eight withheld cues in band is the first nonzero result in project history, not a finished one. Production integration was still pending at verdict time: the declicked VOICE_REF, dropping the reference double-highpass at `generate-tts.mts:933`, and per-cue prefix injection - because serving bare text to an adapter trained 59 percent on descriptor-prefixed rows would quietly resurrect the exact train-versus-production mismatch the retrain existed to fix. Until that lands, the mismatch is still live.
