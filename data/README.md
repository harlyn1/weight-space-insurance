# Data

## What's here

`demo/forms.json` holds four abstracted policy structures (a Texas FAIR Plan
homeowners policy, a First Community HO-3, an ISO business-owners form, and a
State Farm Texas auto policy). They are simplified stand-ins built from publicly
filed SERFF forms, not anyone's full form text. `demo/sample_qa.jsonl` is the
small question set the generator produces from them, and `demo/sample_answers.json`
is a set of illustrative model answers so the grading demo runs without a model.

## What's deliberately not here

Two things are left out on purpose, and the repo is built to keep them out:

- **The held-out evaluation set.** The confirmed numbers in `results/` were
  measured on a larger held-back split that no editor and no training step ever
  saw. Publishing it would publish the benchmark, so it is not in the repo and
  `.gitignore` blocks `data/heldout/`. The demo generator shows the shape; it
  does not reproduce that split.
- **Editor transcripts.** One arm handed a frontier model write access to the
  small model's weights. Those transcripts are not included; `editor_api.py`
  documents the protocol and the checks, not the sessions.

## A note on provenance

These are demos. The forms are public and simplified, the questions are
synthetic, and nothing here is a client's document or data. The same approach,
with the same families and the same accuracy-and-severe-error scoring, was run
as part of a real client engagement; that work used the client's own material
and is not in this repository.
