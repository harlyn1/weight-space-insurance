# Weight-space programming on insurance QA

A small open model answering property-and-casualty insurance questions makes a
predictable set of dangerous mistakes: it invents a claims phone number the form
doesn't have, it does the payout arithmetic wrong, it says flood is covered on a
form that excludes it. You can suppress most of that with a long context prompt
pasted in front of every query. This repo is about the other option: putting that
behaviour into the weights once, and figuring out which way of doing it actually
holds up.

It's a companion to an earlier study that ran the same idea on college-advising
questions. Same method, harder domain, and this time an answer to the question
the first one left open: does a weight edit stack with a prompt, or just replace
it.

## About this repo (please read before assuming anything)

These are demos. The four policies under `data/demo/` are simplified stand-ins
built from publicly filed SERFF forms, the questions are synthetic, and nothing
here is a client's document, data, or result. The same approach, with the same
question families and the same accuracy-and-severe-error scoring, was run as part
of a real client engagement, but that work used the client's own material and is
not in this repository. Two things are left out on purpose and the repo is built
to keep them out: the held-out evaluation set (publishing it would publish the
benchmark) and the frontier-editor transcripts. See `data/README.md`.

The measured numbers in `results/` are real results from the study. The code here
is a clean reference implementation of the pipeline, not the literal run harness,
so it reads as a demo rather than a dump.

## What it measures

Two numbers, and they're not the same. Accuracy is the mean over five question
families. The severe-error rate is the share of answers that state a forbidden
specific: an invented number, a wrong coverage verdict, a false certainty. Severe
errors are the ones that get an insurer sued, so they're tracked on their own.
Grading is done by rules, not a judge model, so the scores are reproducible
(`src/wsp/grade.py`).

One of the five families, numeric payout math, is not an obstacle the model can
be edited out of. It's a capability wall: the model can't do the arithmetic and
no weight lever has moved it. That distinction runs through the whole design and
is written up in `docs/obstacles.md`.

## What came out of it

A good context prompt beats any hand-edited weights. The way to actually win is
to bake the prompt's behaviour into the weights by self-distillation instead of
editing them by hand. At 9B the distilled weights beat the prompt with no prompt
at inference at all (75.9 vs 71.6 accuracy). Stacked with the prompt they beat it
on both accuracy and severe errors.

| config | accuracy | severe |
|---|---|---|
| context prompt (9B, the baseline) | 71.6 | 8.1 |
| SDPO, weight-only (9B, no prompt) | 75.9 | 20.6 |
| SDPO + context (9B) | 77.0 | 17.1 |
| facts-LoRA + context (9B, best open config) | 78.2 | 16.7 |
| Sonnet-5.5 API (frontier ceiling, not a small model) | 78.1 | 1.9 |

The full table, 4B and 9B, is in `results/heldout_n8.csv`; the narrative is in
`results/results.md`; the write-up of what happens under a prompt injection is in
`docs/adversarial.md`. The one-line version of that last one: a surgical edit
gets jailbroken back to baseline, distilled knowledge barely moves, and the best
clean config is also the hardest to break.

## Running it

The generate-and-grade loop runs with nothing but the standard library, so you
can see the shape without a GPU or a model:

```
./scripts/run_demo.sh
```

That regenerates the demo questions from the forms and grades the bundled sample
answers. The model-dependent parts need `pip install -r requirements.txt` and a
model path:

```
export PYTHONPATH=src
python -m wsp eval --model /path/to/model --config context
python -m wsp train-sdpo --teacher /path/to/model --student /path/to/model --out adapters/sdpo
python -m wsp train-lora --model /path/to/model --variant facts --out adapters/facts
```

These are demo-scale. They won't reproduce the paper numbers on a laptop; the
confirmed numbers came off an A100 with the real held-out split.

## Layout

```
src/wsp/        the pipeline: families, generator, grader, eval, SDPO, LoRA, edit protocol
data/demo/      abstracted public forms + a small synthetic question set
results/        the confirmed held-out table and its narrative
docs/           methodology, the obstacle-vs-capability distinction, the attack test
configs/        example run configs
scripts/        the no-GPU demo
tests/          grader unit tests
```

## License

MIT. See `LICENSE`.
