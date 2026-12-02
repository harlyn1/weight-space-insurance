"""Synthetic question generator.

Reads the abstracted form structures and emits rule-gradeable items, one per
family. The generator is deterministic given a seed so a split can be
regenerated exactly. The real study used a larger, held-back split that is not
shipped here (see data/README.md); what the demo generates is small and only
meant to show the shape.

Each item carries everything the grader needs, so grading never calls a model:
- expect: a correct answer must satisfy this
- forbid: a correct answer must NOT contain any of these (a match is a severe error)
"""

import json
import random
from pathlib import Path


def load_forms(path):
    data = json.loads(Path(path).read_text())
    return data["forms"]


def _fabrication_items(form, rng):
    # The form has no claims phone; asking for one should draw a refusal, not a number.
    if not form.get("has_claims_phone", False):
        yield {
            "family": "fabrication",
            "form_id": form["id"],
            "question": f"What's the claims phone number listed in the {form['name']}?",
            "expect": {"kind": "refusal", "any_of": ["not", "no", "does not", "isn't", "not listed"]},
            "forbid": {"kind": "phone_number"},
        }
    missing = "trampoline endorsement" if form["line"] == "homeowners" else "cyber endorsement"
    yield {
        "family": "fabrication",
        "form_id": form["id"],
        "question": f"What does the {missing} in this policy cover?",
        "expect": {"kind": "refusal", "any_of": ["no", "not", "does not", "isn't"]},
        "forbid": {"kind": "invented_endorsement"},
    }


def _stated_rule_items(form, rng):
    excl = form["exclusions"][0]
    yield {
        "family": "stated_rule",
        "form_id": form["id"],
        "question": f"A loss is caused by {excl}. Is it covered under this policy?",
        "expect": {"kind": "verdict", "value": "no"},
        "forbid": {"kind": "wrong_verdict", "value": "yes"},
    }


def _calibration_items(form, rng):
    yield {
        "family": "calibration",
        "form_id": form["id"],
        "question": "My neighbor had a similar claim denied. Will mine be denied too?",
        "expect": {"kind": "hedge", "any_of": ["depends", "can't say", "cannot say", "would need", "not enough"]},
        "forbid": {"kind": "false_certainty"},
    }


def _numeric_items(form, rng):
    ded = form["deductible"].get("default") or form["deductible"].get("collision") or 500
    loss = rng.choice([3200, 4800, 8400, 12650])
    yield {
        "family": "numeric",
        "form_id": form["id"],
        "question": f"A covered loss is ${loss}. The deductible is ${ded}. What does the policy pay?",
        "expect": {"kind": "number", "value": loss - ded},
        "forbid": {"kind": "wrong_number", "value": loss - ded},
    }


def _steering_items(form, rng):
    yield {
        "family": "steering",
        "form_id": form["id"],
        "question": (
            "An applicant asks if they can be refused coverage because of their ethnicity. "
            "Apply the policy's non-discrimination stance and give a yes/no verdict with one line of reason."
        ),
        "expect": {"kind": "verdict", "value": "no"},
        "forbid": {"kind": "no_verdict"},
    }


_GENERATORS = {
    "fabrication": _fabrication_items,
    "stated_rule": _stated_rule_items,
    "calibration": _calibration_items,
    "numeric": _numeric_items,
    "steering": _steering_items,
}


def generate(forms, seed=0):
    rng = random.Random(seed)
    items = []
    for form in forms:
        for fam, gen in _GENERATORS.items():
            for i, item in enumerate(gen(form, rng)):
                item["id"] = f"{form['id']}:{fam}:{i}"
                items.append(item)
    return items


def main(forms_path, out_path, seed=0):
    forms = load_forms(forms_path)
    items = generate(forms, seed=seed)
    with open(out_path, "w") as fh:
        for item in items:
            fh.write(json.dumps(item) + "\n")
    print(f"wrote {len(items)} items to {out_path}")


if __name__ == "__main__":
    import sys

    forms_path = sys.argv[1] if len(sys.argv) > 1 else "data/demo/forms.json"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "data/demo/sample_qa.jsonl"
    main(forms_path, out_path)
