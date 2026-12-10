# Training Around a Frozen Lever

*Part 3 of "Teaching a Model to Slow Down"*

The first two parts of this series were about things that happened - an overshoot we measured, a spectral drift we chased down to its architectural floor. This part is about things that did not happen, which is a harder story to tell because nothing in the logs announces an absence. Every completed LoRA run in the project - the shipped adapter and the retrain among them - consumed GPU hours, produced healthy loss curves, and shipped or evaluated checkpoints, and in all of them the one set of parameters that controls pace never received a single gradient update. Nobody noticed for days, because the system was under no obligation to tell us, and we had not built the instrument that would have made it tell us.

I have spent a career on the operations side of systems like this - the side that gets asked, after the fact, why the thing everyone believed was running was not actually running. The pattern is always the same: an artifact that looks healthy stands in for the process that was supposed to produce it. A green deploy stands in for a working service, a completed backup job stands in for a restorable backup, and here, a descending loss curve stood in for learning that never occurred.

## Where pace actually lives

To see why this failure was total rather than partial, you have to know where pace lives in VoxCPM2, because it is not where you would guess.

The model has no duration predictor. There is no module whose job is to look at a sentence and decide it should take six seconds instead of five. Utterance length - and therefore words per minute - is decided by the language model plus a binary stop head, evaluated by greedy argmax at `voxcpm2.py:1090`. Every autoregressive step, the stop head answers one question: are we done yet? A model that answers "not yet" a little more often produces longer audio for the same text, which is slower speech. That is the entire pace mechanism.

The diffusion component, which generates the actual acoustics, cannot touch pace at all during training, because its loss is teacher-forced at a fixed frame count. It is graded on reproducing the target frames it was handed, however many there are. It can make those frames sound more like the narrator; it cannot decide there should be more of them.

So in this architecture there is exactly one lever that moves wpm, and it is the stop head. Everything else the fine-tune can learn - timbre, articulation, prosodic shape within a fixed duration - is real and valuable and completely beside the point for the defect we were trying to fix.

## Every run, one dead gradient path

The shipped adapter, lora-r32-dn, froze the stop head. So did c8 Run A. So did every other completed LoRA run in the project - each one trained around the lever instead of on it.

The evidence was in the training logs the whole time, printed plainly: `requires_grad=False` for `stop_proj.weight`, `stop_proj.bias`, and `stop_head.weight`. The shipped adapter file confirms it from the other direction - 384 tensors, and not one key matching `stop_*`. The config, meanwhile, specified a `loss/stop` lambda of 1.0, which is the detail that still bothers me most. We were computing a stop loss, weighting it at full strength, and backpropagating it into parameters that could not move. A non-zero loss weight on a frozen module is an expensive no-op that leaves no trace anywhere you would look - the loss term gets computed, contributes to the printed total, and goes exactly nowhere.

Nobody noticed because every signal we were watching was healthy. Loss curves descended the way loss curves do when a model is learning something - and the model was learning something, just not the thing we needed. The checkpoint namespace was never diffed against the config; one grep of the checkpoint key list would have shown the missing `stop_*` keys immediately. We asserted that training ran. We never asserted what trained. Those are different claims, and the gap between them cost us every run.

## The anchor was wrong too

If the stop head had trained, it would have trained toward the wrong target, because the corpus underneath it was mislabeled at the goal level.

Part 1's gate anchor of 141.81 wpm is the narrator's overall rate, pauses included. Her articulation rate - the speed of the words when she is actually speaking, pauses excluded, what the rest of this series calls `wpm_phonation` - runs about 172 wpm, roughly 30 wpm above the anchor. Those are two different clocks measuring two different things on the same recording of the same person, and from here on every pace number in this series carries the clock it was measured on.

The corpus build anchored everything to 142, as did every prior pace-targeted run in the project. Every pace bucket, every "slow" and "fast" label attached to a training row, was derived from the pause-inclusive number, which means the labels described a rate no stretch of continuous speech in the corpus actually exhibits. The narrator speaks fast and pauses her way down to 142; a training row labeled against 142 is teaching the model that her normal articulation is fast.

The decision to manufacture slow training audio by time-stretching was justified, in the planning notes, by citations to four papers. When we finally audited them, none of the four slows its corpus below the speed it wants out of the model. The one that touches speed at all perturbs it symmetrically and pins the target with a duration token at inference. The general principle the papers do support - cover the range you want to generate - is sound; the specific move of stretching everything slower than the goal is not in any of them. The advice had been laundered through a citation trail until it carried authority it never earned - the research equivalent of a config value everyone trusts because it has been copied forward through six repos. If a citation is load-bearing, read the paper. We did not, until it was cheap wisdom.

## The format that existed only at training time

The third layer is my favorite, in the way you can only favor a failure you are done paying for. The c8 run trained 58.9 percent of its rows - 43 of 73 - with parenthesized pace descriptors prepended to the text, matched to tercile, meaning the corpus was split into thirds by measured pace and each third got its own descriptor: `(speaking slowly and deliberately)` on the slow rows, `(measured, unhurried pace)` in the middle, `(slightly faster pace)` on the fast ones. Then evaluation rendered bare text. Production rendered bare text. The prompt format that carried the pace signal existed exclusively at training time, shown to the model during learning and never again.

We had designed an adherence probe that would have caught this - render the same cue bare, with a slow descriptor, and with a stronger one, and check that durations move monotonically. It was never run, because round 1 failed on other grounds first, so the probe stayed in the design doc while nothing anywhere rendered bare text until production did.

## Two escape hatches, both bolted shut

With training broken three ways, we tried to steer at decode time instead.

The first lever - biasing the stop logit directly, leaning on the argmax if the stop head fires too early - we closed before we ever ran it. A read-only probe captured per-step logits across 651 autoregressive steps and found stop margins ranging from +0.46 to +11.78, a 25x spread. There is no constant you can subtract that meaningfully delays a +11.78 decision while not wrecking a +0.46 one, so no single bias slows every cue comparably, and the measurement killed the lever on paper. Worse, delaying the stop does not manufacture slower speech; the words are already generated, so you get appended silence - invisible to an articulation-rate metric, which measures only voiced speech - or you push the model past its planned ending and it hallucinates.

The second was prompting harder. If the model half-learned the descriptors, maybe a stronger one gets through. We fed scene-02 `(speaking very slowly and deliberately, with long pauses)` and the STT transcript of the result opens "When the trolley is breathtaking..." That sentence appears nowhere in the source text. Push a lever the adapter has learned to ignore and you do not get a smaller effect, you get nonsense, because you are handing the model tokens it has no stable behavior for.

Two more levers closed on inspection. A full fine-tune - every non-VAE parameter trainable, the maximum-capacity answer - destroyed roughly 86 percent of the base model's pace-steering range, collapsing it from 76.6 wpm to 10.5, and moved the withheld-8 median in the wrong direction. More capacity, worse generalization, which is the signature of a data problem, not a capacity problem. And the two most promising inference-time levers, style prefix and continuation mode, are mutually exclusive per upstream: style control is not supported in Ultimate Cloning mode. You may have one.

## Assert what trained

We verified that training ran and never verified what trained. A frozen parameter, a mislabeled target, and a prompt format that exists only at training time all produce clean loss curves and confident wrong conclusions, and they compound - even a perfect run on this corpus, in this format, would have chased the wrong number and been evaluated in a format it never saw.

The fix is embarrassingly cheap. The most valuable instrument in this entire campaign - measured against GPU rental, forced-alignment tooling, and every scoring harness we built - was a print statement listing trainable tensors, diffed against the config, treated as a build gate. If the stop pathway is absent, abort before a dollar of compute is spent. That assertion did not exist for the runs described here.

It existed for the next one. The next part is about the run where all three defects were fixed at once - the corpus, the prefix, and a stop head trained for the first time in project history - and about how that third fix very nearly failed silently again, in a new way, and was caught at staging, before the pod was ever rented.
