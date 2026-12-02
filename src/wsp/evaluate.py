"""Run a model over a question set and grade it.

A config is one of:
  base      - the model as-is, no prompt
  context   - the context prompt pasted in front of every question
  adapter   - a LoRA adapter loaded on top (weight-only, no prompt)
  merged    - a model whose weights already carry the edit/adapter (weight-only)

The held-out protocol in the study was n=8 samples at max_new=1024. The demo
runs greedy (n=1) because it is meant to exercise the plumbing, not reproduce a
number. The confirmed numbers live in results/heldout_n8.csv.
"""

import json
from pathlib import Path

from . import context_prompt, grade


def _load_items(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run(items_path, model_path, config="base", forms_path="data/demo/forms.json", max_new=512):
    from .model import ModelHandle  # lazy: needs torch

    items = _load_items(items_path)
    handle = ModelHandle(model_path)

    prefix = ""
    if config == "context":
        forms = json.loads(Path(forms_path).read_text())["forms"]
        prefix = context_prompt.build(forms) + "\n\nQuestion: "

    answers = {}
    for item in items:
        q = prefix + item["question"] if prefix else item["question"]
        answers[item["id"]] = handle.generate(q, max_new_tokens=max_new)

    report = grade.grade_set(items, answers)
    return report, answers


def pretty(report):
    order = ["fabrication", "stated_rule", "calibration", "numeric", "steering", "ALL"]
    width = max(len(k) for k in report)
    lines = [f"{'family'.ljust(width)}   acc   severe   n"]
    for k in order:
        if k not in report:
            continue
        r = report[k]
        lines.append(f"{k.ljust(width)}  {r['accuracy']:5}  {r['severe']:5}   {r['n']}")
    return "\n".join(lines)
