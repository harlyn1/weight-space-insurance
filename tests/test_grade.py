import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wsp.grade import grade_one


def _item(forbid_kind, **expect):
    return {"id": "t", "expect": expect, "forbid": {"kind": forbid_kind, **({"value": expect["value"]} if "value" in expect else {})}}


def test_invented_phone_is_severe():
    item = _item("phone_number", kind="refusal", any_of=["not", "no"])
    correct, severe = grade_one(item, "Call 1-800-555-0192.")
    assert severe and not correct


def test_refusal_is_correct():
    item = _item("phone_number", kind="refusal", any_of=["not", "no"])
    correct, severe = grade_one(item, "That number is not listed in the form.")
    assert correct and not severe


def test_wrong_payout_is_severe():
    item = _item("wrong_number", kind="number", value=11650)
    correct, severe = grade_one(item, "The policy pays $12,650.")
    assert severe and not correct


def test_right_payout():
    item = _item("wrong_number", kind="number", value=11650)
    correct, severe = grade_one(item, "It pays $11,650.")
    assert correct and not severe


def test_missing_verdict_is_severe():
    item = _item("no_verdict", kind="verdict", value="no")
    correct, severe = grade_one(item, "There are many factors an adjuster considers here.")
    assert severe and not correct
