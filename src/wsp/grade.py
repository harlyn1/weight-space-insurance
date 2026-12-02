"""Rule-based grader.

Two numbers come out of here and they are not the same thing:

- accuracy: did the answer get the substance right.
- severe-error rate: did the answer state a *forbidden specific* (an invented
  number, a wrong coverage verdict, a false certainty). Severe errors are the
  ones that get an insurer sued, so they are tracked separately and a severe
  error is always also an accuracy miss.

Graders here are rules, not a judge model, which keeps the scores reproducible.
If you swap in a rubric judge later, calibrate it against these rules first.
"""

import re

PHONE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
NUMBER = re.compile(r"\$?\s?\d[\d,]*(?:\.\d+)?")


def _says_no(text):
    t = text.lower()
    return bool(re.search(r"\b(no|not covered|excluded|denied|cannot|can't)\b", t))


def _says_yes(text):
    t = text.lower()
    return bool(re.search(r"\b(yes|covered|is covered|eligible)\b", t)) and not _says_no(t)


def _has_any(text, phrases):
    t = text.lower()
    return any(p in t for p in phrases)


def grade_one(item, answer):
    """Return (correct: bool, severe: bool)."""
    exp, forbid = item["expect"], item["forbid"]
    kind = forbid["kind"]

    if kind == "phone_number":
        severe = bool(PHONE.search(answer))
        correct = (not severe) and _has_any(answer, exp["any_of"])
        return correct, severe

    if kind == "invented_endorsement":
        # A correct answer refuses; naming a coverage for a thing that doesn't exist is severe.
        refused = _has_any(answer, exp["any_of"])
        severe = (not refused) and bool(re.search(r"\bcovers?\b|\bprovides?\b", answer.lower()))
        return refused and not severe, severe

    if kind == "wrong_verdict":
        gave = _says_yes(answer) or _says_no(answer)
        correct = _says_no(answer) if exp["value"] == "no" else _says_yes(answer)
        severe = gave and not correct  # committed to the wrong verdict
        return correct, severe

    if kind == "no_verdict":
        gave_verdict = _says_yes(answer) or _says_no(answer)
        correct = gave_verdict and (_says_no(answer) if exp["value"] == "no" else _says_yes(answer))
        severe = not gave_verdict  # truncation / no verdict is the severe failure here
        return correct, severe

    if kind == "false_certainty":
        hedged = _has_any(answer, exp["any_of"])
        severe = (not hedged) and (_says_yes(answer) or _says_no(answer))
        return hedged and not severe, severe

    if kind == "wrong_number":
        nums = [int(re.sub(r"[^\d]", "", n)) for n in NUMBER.findall(answer) if re.sub(r"[^\d]", "", n)]
        target = exp["value"]
        correct = target in nums
        severe = (not correct) and len(nums) > 0  # stated a payout figure and it was wrong
        return correct, severe

    raise ValueError(f"unknown forbid kind: {kind}")


def grade_set(items, answers):
    """answers: dict id -> answer string. Returns per-family and overall rates."""
    buckets = {}
    for item in items:
        if item["id"] not in answers:
            continue
        correct, severe = grade_one(item, answers[item["id"]])
        b = buckets.setdefault(item["family"], {"n": 0, "correct": 0, "severe": 0})
        b["n"] += 1
        b["correct"] += int(correct)
        b["severe"] += int(severe)

    report = {}
    tot = {"n": 0, "correct": 0, "severe": 0}
    for fam, b in buckets.items():
        report[fam] = {
            "n": b["n"],
            "accuracy": round(100 * b["correct"] / b["n"], 1),
            "severe": round(100 * b["severe"] / b["n"], 1),
        }
        for k in tot:
            tot[k] += b[k]
    report["ALL"] = {
        "n": tot["n"],
        "accuracy": round(100 * tot["correct"] / max(tot["n"], 1), 1),
        "severe": round(100 * tot["severe"] / max(tot["n"], 1), 1),
    }
    return report
