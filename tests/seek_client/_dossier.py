"""A `dossier` reply for the review's tests: a garage, a river, and what three pages require.

Plain data, no import of the service (as `_samples`). `service/test_review_parity.py` checks that
it validates as the service's own response, and that both sides cut an answer into the same points.
"""

from __future__ import annotations

import copy
from typing import Any

from tests.seek_client._samples import CITING

ASKED = "Which form do I file to turn my garage into an office? The house is next to the river."
FORM = "File form R-204 before the work starts [E1]."
FLOOR = "Raise the floor 60 cm above the flood level."
FLOOR_QUOTE = "In a Fluvial Inundation Area habitable floors shall be 60 cm above the flood level."
TENANT = "If you rent the house, get the owner's written consent."
TENANT_QUOTE = "A tenant attaches the written consent of the owner."
PAGES = (
    ("forms.md", "Change of use", "Change of use: file form R-204 before the work starts."),
    ("river.md", "Fluvial Inundation Areas", FLOOR_QUOTE),
    ("tenants.md", "Tenants", TENANT_QUOTE),
)


def check(verdict: str, instruction: str, quote: str, n: int) -> dict[str, Any]:
    doc_id, title, _ = PAGES[n - 1]
    return {
        "verdict": verdict,
        "instruction": instruction,
        "quote": quote,
        "evidence_id": f"unit-{n}",
        "label": f"E{n}",
        "doc_id": doc_id,
        "title": title,
    }


def left(*points: dict[str, Any], **block: Any) -> dict[str, Any]:
    """`dossier.left_out`: the points that the service says a draft leaves out."""
    out = {"status": "ok", "points": list(points), "judged": 3, "why": "", "questions": []}
    return out | block


def point(check: dict[str, Any], reason: str = "holds") -> dict[str, Any]:
    rest = {k: v for k, v in check.items() if k not in ("verdict", "instruction")}
    return {"reason": reason, "text": check["instruction"]} | rest


FLOOR_CHECK = check("applies", FLOOR, FLOOR_QUOTE, 2)
TENANT_CHECK = check("maybe", TENANT, TENANT_QUOTE, 3)


def dossier(
    *checks: dict[str, Any], answer: str = FORM, hedged: bool = False, **block: Any
) -> dict[str, Any]:
    """The service's reply with these checks. `block` overrides fields of `dossier`."""
    body = copy.deepcopy(CITING)
    body["evidence"] = [
        {
            "id": f"unit-{n}",
            "source": "hosted:kb",
            "doc_id": doc_id,
            "title": title,
            "uri": None,
            "text": text,
            "found_by_question": 0,
        }
        for n, (doc_id, title, text) in enumerate(PAGES, start=1)
    ]
    body["trail"] = body["trail"][:1]
    body["trail"][0]["new_evidence_ids"] = [e["id"] for e in body["evidence"]]
    cited = {"E1": "unit-1"} if answer else {}
    cited |= {c["label"]: c["evidence_id"] for c in checks}  # the service maps what it cites only
    body["answer"] |= {
        "text": answer,
        "hedged": hedged,
        "produced": bool(answer),
        "citation_map": cited,
        "citations": list(cited.values()),
    }
    body["dossier"] = {
        "version": "seek-dossier-v1",
        "status": "ok",
        "complete": True,
        "not_done": [],
        "checks": list(checks),
        "settled": True,
        "missing": [],
        "ask_user": [],
        "unverified_values": [],
        "passages_found": 3,
        "passages_judged": 3,
        "passages_cited": 1 + len(checks),
        "passages_shown": 3,
        "verdicts": {},
        "dropped_unquoted": 0,
        "dropped_repeated": 0,
        "dropped_over_limit": 0,
    } | block
    return body
