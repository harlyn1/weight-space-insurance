# What came out of it

The short version: a good context prompt beats any hand-edited weights, that
didn't change from the earlier advising work, and the way to actually win is to
bake the prompt's behaviour into the weights by self-distillation rather than by
editing them by hand.

## A prompt beats a hand edit

Four frontier editors got about 60 passes each at the 4B weights with no hints.
Only one edit moved held-out fabrication: it took accuracy from 38.3 to 52.6. It
still lost to the prompt (75.5), and it would not stack with the prompt either.
Editing the weights to fix a behaviour the prompt already fixes writes something
the prompt is already doing, so the two collide instead of adding.

## Self-distillation is the lever that worked

Run the model with the prompt, keep the answers that pass, retrain on them with
the prompt stripped off, and do it densely per token while keeping the teacher's
failures. At 4B that reaches 71.1 weight-only and 76.3 with the prompt back on,
which beats the prompt alone on both accuracy and severe errors. At 9B the
weight-only distillation hits 75.9, above the 9B prompt's 71.6. That is the
headline: the distilled weights beat the prompt with no prompt at inference at
all.

The plain rejection-SFT LoRA is the cautionary case. It closes most of the
accuracy gap (64.6 at 4B) but its severe-error rate barely moves. It learns what
the prompt knows and not what the prompt refuses to do. Dense distillation is
what carries the restraint across.

## Where it stops

Two arms that didn't work are as informative as the ones that did. Up-weighting
the teacher's failures (fail_weight=4) did not lower severe errors; it slightly
hurt accuracy. And composing the surgical edit with SDPO landed on top of
SDPO-alone rather than above it. Both point at the same thing: the weight levers
have converged, and the severe errors that remain are mostly numeric arithmetic,
which is a capability wall, not an obstacle (see `docs/obstacles.md`). The fix
for that is a calculator tool, not a bigger model.

## Serving cost

Weight edits add nothing at inference, so a weight-only config serves at the base
model's latency. The prompt costs about 1,800 tokens of prefill on every query.
Measured on one A100, the 4B base answered in 1.73s and 1.57s at 9B weight-only;
adding the prompt pushed those to 1.89s and 1.97s, and on metered serving the
1,800 input tokens are a bill the weight levers don't carry. Pay once at edit
time, not forever at inference.
