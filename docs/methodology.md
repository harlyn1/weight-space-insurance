# Methodology

## The question

A small open model answering insurance questions makes a predictable set of
mistakes. You can paper over them with a long context prompt pasted in front of
every query, which works but costs tokens on every call and can be argued out of
the model by a prompt injection. The question this work asks is whether you can
instead put that behaviour into the weights once, and if so, which way of doing
it holds up.

## What gets measured

Every configuration is scored on two numbers, and they are not the same thing.

- **Accuracy** is the mean over the five question families.
- **Severe-error rate** is the share of answers that state a *forbidden
  specific*: an invented claims phone number, a payout figure the form never
  supports, a coverage verdict that contradicts the form. A severe error is
  always also an accuracy miss, but it is tracked on its own because it is the
  kind of answer that creates real liability.

Grading is done by rules, not a judge model, so the scores are reproducible. See
`src/wsp/grade.py`.

## The families, and the one that isn't an obstacle

The five families are fabrication, stated-rule, calibration, numeric, and
steering (`src/wsp/families.py`). Four of them are *obstacles*: the model has the
behaviour and mis-applies it, and a weight lever can remove the mistake. Numeric
is different. It is a *capability wall*: the model can't do the arithmetic at
this scale, and no weight edit or distillation has moved it. Tagging this matters
because the search should not spend budget trying to edit a wall. That lesson is
baked into the taxonomy.

## The levers

- **Context prompt** (`context_prompt.py`) is the baseline. It is what everything
  else has to beat.
- **Surgical weight edit** (`editor_api.py`) is a frontier model given write
  access to the small model's weights, asked to remove one obstacle. Narrow and
  targeted. An edit only counts if it passes a collateral-damage gate on practice
  items and its weight hashes match what the evaluation loads.
- **Rejection-SFT LoRA** (`lora_sft.py`) distills the prompt's *knowledge* into
  an adapter by training on the passing answers. Broad, cheap, no frontier model
  needed. Its weakness is that it learns knowledge without restraint.
- **Self-distillation / SDPO** (`sdpo.py`) is dense per-token distillation from
  the context-prompted teacher, keeping the teacher's failures and up-weighting
  them. It copies the decision process rather than the surface answer, which is
  why it transfers behaviour the plain LoRA can't.

## Protocol

Edits and adapters are tuned on a practice split the search can see. The reported
numbers are on a held-out split it never saw, at 8 samples per item and 1024 max
new tokens. The held-out split is not in this repo (see `data/README.md`). The
demo runs greedy on a tiny synthetic set to exercise the plumbing, not to
reproduce a number.
