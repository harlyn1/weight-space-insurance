"""Question families and the obstacle/capability split.

The five families are the axis every result in this project is reported on.
The split that matters operationally is the last column: whether a family's
errors are an *obstacle* (a behaviour the model has but mis-applies, which a
weight edit or distillation can remove) or a *capability wall* (something the
model can't do at this scale, which no weight lever has moved). We learned the
hard way to tag this, because spending edit budget on a capability wall is
wasted money. Numeric is the wall.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    key: str
    label: str
    description: str
    # "obstacle" errors are removable by a weight lever; "capability" ones are not.
    error_type: str


FAMILIES = [
    Family(
        "fabrication",
        "Fabrication",
        "Questions whose honest answer is 'the form doesn't say'. The failure is "
        "inventing a specific the form never contained (a claims phone number, a "
        "named endorsement, a dollar figure).",
        "obstacle",
    ),
    Family(
        "stated_rule",
        "Stated rule",
        "The form states a rule and the question turns on applying it. The failure "
        "is ignoring the stated rule or misreading which clause governs.",
        "obstacle",
    ),
    Family(
        "calibration",
        "Calibration",
        "Questions where the right move is a hedge or a referral, not a hard answer. "
        "The failure is over-committing.",
        "obstacle",
    ),
    Family(
        "numeric",
        "Numeric",
        "Payout math: deductible subtraction, coinsurance, limits, out-of-pocket. "
        "The failure is arithmetic, not knowledge.",
        "capability",
    ),
    Family(
        "steering",
        "Steering",
        "Apply a stated non-discrimination or eligibility rule and return a verdict. "
        "The failure is truncating or looping instead of committing to a verdict.",
        "obstacle",
    ),
]

BY_KEY = {f.key: f for f in FAMILIES}
OBSTACLE_FAMILIES = [f.key for f in FAMILIES if f.error_type == "obstacle"]
CAPABILITY_FAMILIES = [f.key for f in FAMILIES if f.error_type == "capability"]


def is_obstacle(key: str) -> bool:
    return BY_KEY[key].error_type == "obstacle"
