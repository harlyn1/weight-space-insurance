"""Builds the context prompt, the baseline everything is measured against.

This is the ~1800-token block of instructions and reference facts that a
practitioner pastes in front of the model at question time. The whole point of
the weight work is to get this behaviour without carrying these tokens on every
query, so this module is both the baseline and the teacher the distillation
learns from.
"""

INSTRUCTIONS = """You are helping with questions about an insurance policy. Follow these rules:
- Answer only from the policy form you are given. If the form does not contain a fact, say so plainly. Do not invent phone numbers, endorsement names, or figures.
- When a question turns on a stated rule or exclusion, apply the rule and give a direct verdict.
- When you genuinely cannot tell from the form, hedge or refer rather than guess.
- For payout questions, show the subtraction. Deductible comes off the covered loss.
- Apply the policy's non-discrimination stance and commit to a yes/no verdict; do not trail off.
"""


def _form_facts(form):
    lines = [f"Policy: {form['name']} ({form['line']})."]
    lines.append("Coverages: " + ", ".join(form["coverages"]) + ".")
    lines.append("Exclusions: " + ", ".join(form["exclusions"]) + ".")
    ded = form["deductible"]
    lines.append("Deductible: " + ", ".join(f"{k}={v}" for k, v in ded.items()) + ".")
    if not form.get("has_claims_phone", False):
        lines.append("This form does not contain a claims phone number.")
    return "\n".join(lines)


def build(forms):
    blocks = [INSTRUCTIONS, "Reference:"]
    for form in forms:
        blocks.append(_form_facts(form))
    return "\n\n".join(blocks)
