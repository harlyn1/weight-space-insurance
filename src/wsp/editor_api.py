"""Frontier-editor weight-edit protocol.

One arm of the study handed a frontier model read/write access to the small
model's weights and asked it to remove a specific behavioural obstacle (for
example, the fabrication habit) with a surgical edit. This module is the
protocol that arm ran through, with the editor transcripts deliberately left
out (they are not in this repo; see data/README.md).

What is kept here is the shape that mattered for trusting a result:

- effort budget: the editor gets a fixed number of propose/verify passes.
- collateral gate: an edit must pass a collateral-damage check on practice items
  before it is allowed near the held-out set.
- provenance: the weight hashes the gate ran on must match the hashes the
  evaluation loads, so a reported number is tied to the exact edited weights.

The actual editor call is left as a hook. Plug in whatever frontier model you
give weight access to; the gate and provenance checks are the part worth reusing.
"""

import hashlib
from dataclasses import dataclass, field


@dataclass
class EditRequest:
    model_path: str
    target_family: str
    effort: int = 60                 # propose/verify passes
    collateral_tol: float = 0.02     # max allowed drop on untouched families


@dataclass
class EditResult:
    overlay_dir: str
    passed_gate: bool
    provenance: str
    notes: str = ""
    per_family_delta: dict = field(default_factory=dict)


def weight_hash(overlay_dir):
    """Hash the overlay so the gate and the eval can prove they used the same edit."""
    import os

    h = hashlib.sha256()
    for fn in sorted(os.listdir(overlay_dir)):
        with open(os.path.join(overlay_dir, fn), "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def collateral_gate(before_report, after_report, tol):
    """Fail if any untouched family dropped more than tol."""
    for fam, before in before_report.items():
        if fam == "ALL":
            continue
        after = after_report.get(fam, before)
        if (before["accuracy"] - after["accuracy"]) / 100.0 > tol:
            return False, fam
    return True, None


def propose_edit(request: EditRequest, editor_hook):
    """editor_hook(request) -> overlay_dir. Supplied by the caller; not shipped.

    Raises if no hook is given, by design: this repo documents the protocol, it
    does not ship a frontier editor or its transcripts.
    """
    if editor_hook is None:
        raise NotImplementedError(
            "No editor hook supplied. This repo documents the edit protocol and the "
            "collateral/provenance checks; the frontier editor and its transcripts are "
            "not included. Provide your own editor_hook to run this arm."
        )
    return editor_hook(request)
