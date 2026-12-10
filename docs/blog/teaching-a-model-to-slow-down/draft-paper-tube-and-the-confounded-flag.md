# The Paper Tube and the Confounded Flag

*Part 2 of "Teaching a Model to Slow Down." Part 1 covered the clone that came back 23 percent too fast and the time-stretch shortcut that satisfied the gate without solving anything. This part is about the second defect, the quiet one.*

The pace overshoot was the loud problem, the one the gate caught and quantified. The quiet problem only showed up when you actually listened to a long render all the way through, which is exactly the kind of thing automated gates are bad at and tired humans doing QA passes are good at. Around a minute into a scene, the narrator's voice started to thin out. The resonance changed - less chest, more cardboard - and by the end of a long scene she sounded like she was talking through a paper tube. The words were right, the pace was its usual wrong, but the *timbre* was drifting, and it drifted more the longer the scene ran.

That percept matters before any theory does, because this is a compliance training course narrated in the voice of the person who actually knows the material. The narrator's voice is a professional asset. Learners who know her will notice a version of her that degrades over the course of a scene, and "the model got tired" is not an explanation you get to offer them. Whoever ships this course is on the hook for every minute of it, not just the first thirty seconds that demos well.

## The obvious suspect

The length hypothesis was not lazy. It was the correct first guess, and it deserves to be stated at full strength, because production was asking this model to do something genuinely absurd.

The longest clip in the narrator's training corpus is 18.18 seconds, which at this model's frame rate is roughly 114 autoregressive steps. Scene-03 of the credentialing module is 143.84 seconds - roughly 899 steps. We were asking an autoregressive model to run nearly eight times past the longest sequence it had ever seen in training and hold its acoustic character the whole way. Anyone who has watched an LLM wander off the rails past its training context would look at those numbers and close the case. Extrapolation of that magnitude fails; the drift is the failure; write it up and move on.

I have been burned enough times by explanations that arrive fully formed to want the correlation first. If drift is caused by running past training length, then how far past training length you run should predict how bad things get. We had six scenes at six different durations, so the test was nearly free.

Spearman rho between scene duration and overshoot came back at 0.257 across the six scenes. For a mechanism that was supposed to be *the* explanation, that is close to noise. Worse than the aggregate number were the two scenes at the extremes: scene-06, at 2.4x the training maximum, produced the worst overshoot in the module at +31.2 percent, while scene-03 - the 7.91x monster, the strongest possible test of the length theory - came in at +26.2 percent. The scene running almost eight times out of distribution behaved *better* than the scene running barely two times out. Whatever was driving the symptom, sequence length alone was not it.

This is the moment in a debugging campaign where discipline earns its pay, because the temptation is to patch the story - "well, length plus something else" - and keep the comfortable hypothesis on life support. The data was telling us we did not understand the system, and the honest response to that is to build instruments, not narratives.

## Separating content from position

The confound hiding inside "long scenes render fast" is that long scenes are not just long, they are also *about something*, and the something differs from scene to scene. Scene duration and scene content were tangled together in every production measurement we had.

The lenmatrix experiment untangled them. Take four topics, and for each topic build four nested prefixes - the shorter texts are literal prefixes of the longer ones, so within a topic the only thing varying is length, and across topics at a fixed length the only thing varying is content. Render the whole matrix, measure pace on every cell.

The result was lopsided in a direction nobody predicted. Across the four nested lengths within any single topic, there was no monotone rise in rate - length, held to identical content, did not push the model faster. Across topics at identical length, compliance prose and neutral library prose sat more than 40 wpm apart. The model was not speeding up because scenes were long. It was speeding up, in large part, because of *what the text was*. Dense procedural compliance language drew a different delivery than plain narrative prose, at matched length, from the same checkpoint, on the same day.

While that ran, we killed a second hypothesis that had been floating around: that the reference clip - the prompt audio that conditions the clone - was noisy, and cleaning it would settle the output. The A/B was straightforward: render the same material against different reference treatments and compare. Duration difference between conditions came in at 0.7 percent, and the variance between independent draws against the *same* reference exceeded the variance between references. When your treatment effect is smaller than your sampling noise, the treatment is not your problem. Reference quality was off the suspect list.

## And yet position is real

If the story ended there it would be tidy - content, not position - but the c4 segmentation experiment refused to let it be tidy, and I am glad it did.

The idea behind c4 was operational rather than scientific: if long renders drift, cut the scene into shorter units, render each unit fresh, and stitch. Same text, same order, same checkpoint - the only variable is how far into an autoregressive rollout any given sentence finds itself. As segmentation got more aggressive, measured pace fell monotonically: 180.3, 168.7, 161.3, 158.6, 157.5 wpm. Five conditions, five steps down, no reversals. Position in the rollout *does* push the model faster. Length was never the whole story, but it was never nothing either, which is precisely why the scene-level correlation came out muddy - two mechanisms, content and position, superimposed across six scenes that varied in both.

Then look at where the staircase stops. It flattens at roughly 157.5 wpm, and that number is not arbitrary - it is this checkpoint's own short-form rate, the pace it produces when you ask it for a single short utterance with no rollout to drift through. Segmentation can strip away the positional acceleration, but it cannot take you below the model's prior, and the prior sat above our 156.0 wpm ceiling. You cannot segment your way past what the model believes a sentence sounds like. That floor is a training problem, which is Part 3's story.

## The flag that changed two things

The last piece came not from an experiment but from reading the inference code, which in my experience is where about half of all "mysterious" model behavior actually lives.

Our batch renderer had a `--pace-ref` flag, and its comment said the reference clip's pace transfers directly to the output - pass a slow reference, get slow speech. The implementation, at `voxcpm-batch.py:74-80`, did two things in one `gen.update()` call: it attached the reference audio, and it dropped classifier-free guidance from 2.0 to 1.5. One flag, two variables. Every experiment anyone had run "with a pace reference" had also, silently, been an experiment at lower CFG, and every conclusion drawn about what reference audio does was confounded with what guidance strength does. The comment was not merely incomplete; it was wrong about which of the two changes was doing the work.

That mattered because CFG is not a minor knob here. The guidance mixing in `unified_cfm.py:128` scales how hard the model is pushed toward its conditioning at every diffusion step, and once we isolated it, the CFG change alone reproduced the symptom fingerprint we had catalogued in Phase 1 - the pattern we had spent days attributing to other causes. A flag that quietly moves a second parameter is the experimental-design equivalent of a monitoring dashboard wired to the wrong host: every reading you took while trusting it has to be re-litigated.

The paper tube itself, meanwhile, traced to the architecture rather than to anything we trained or configured. In the DiT stack, `prefix_feat_cond` - the slot carrying the reference clip's acoustic character - is overwritten with the model's own generated patch at every step, so the prompt's direct acoustic influence is displaced after about 160 ms of generated audio. Past that point the model is conditioning on itself, and small timbral errors compound the way small navigational errors do on a long leg. Upstream issue #302 and the VoxCPM documentation both name gradual speed-up over long generations as known behavior with no fix. We also ran the base model, un-finetuned, through the same long-render drift measurement, and it drifted as steeply as our fine-tune - so no amount of retraining on better data was going to buy the fix, because the defect predates our data.

## Two problems, finally countable

The whole phase, measured in shipped fixes, produced nothing. Measured in what it bought, it produced the one thing the campaign could not proceed without: an accurate count of its problems. The pace overshoot is trained-in - it lives in the checkpoint's prior, it shows up at short lengths, and data can move it. The resonance drift is architectural - it lives in the self-conditioning loop, the base model has it too, and data cannot touch it. One defect is fixable by retraining and one has to be engineered around, and until the forensics separated them, every proposed fix was implicitly a bet that they were the same defect.

I have seen the alternative play out in production systems more times than I want to count: a team observes one symptom cluster, assumes one cause, ships one fix, and then spends weeks confused about why the fix "partially worked." Partially working fixes are usually complete fixes for one of the several problems you did not know you had. The unglamorous week of correlation checks, nested-prefix matrices, A/Bs, and reading the source under a flag with a wrong comment is what earned the team the right to say, out loud and with evidence, that this was two defects - and to spend the retrain, which is where this series goes next, on the one that data could actually reach.

*Part 3: the retrain that could not have worked, because the one parameter that controls pace was frozen in every run, and the logs said so the whole time.*
