"""The shape rule C28 holds an `also_needed` block of mode `on` to (acceptance.block_shape_problem).

A first live run of C28 failed its hard invariant "status is ok or empty" on one scenario whose
main run used 50.4 s of the 60 s deadline (a 29.9 s Questioner on a loaded gateway): the service
skipped the phase, said so in a warning ("9.6 s were left ... under anticipate_min_s"), and
answered on time. The service was right and the check's belief was wrong: a skip because the
deadline is near is a documented outcome, not a defect. What stays a defect is a skip that says
nothing, a skip that carries content, and every other status.
"""

from __future__ import annotations

from typing import Any

import pytest
from scripts.seek.acceptance import block_shape_problem

SKIP_WARNING = (
    "also_needed skipped: 9.6 s were left before the deadline, under anticipate_min_s (12 s)"
)


def block(status: str, **kw: Any) -> dict[str, Any]:
    return {"mode": "on", "status": status, "items": [], "evidence": [], "quotes_dropped": 0, **kw}


ITEM = {"question": "q", "why": "w", "status": "not_found", "findings": []}


@pytest.mark.parametrize(
    ("b", "warnings", "ok"),
    [
        (block("ok", items=[ITEM]), [], True),
        (block("empty"), [], True),
        (block("skipped_deadline"), [SKIP_WARNING], True),  # documented, and said so
        (block("skipped_deadline"), [], False),  # a silent skip
        (block("skipped_deadline"), ["a different warning"], False),
        (block("skipped_deadline", items=[ITEM]), [SKIP_WARNING], False),  # a skip with content
        (block("skipped_deadline", evidence=[{"id": "e1"}]), [SKIP_WARNING], False),
        (block("skipped_no_evidence"), [SKIP_WARNING], False),  # the scenarios have evidence
        (block("failed"), ["also_needed failed (KeyError)"], False),
        (block("ok", mode="control", items=[ITEM]), [], False),  # the wrong mode
        (block("ok", mode=None), [], False),
        (block("surprise"), [], False),
        (None, [], False),  # absent
        ("ok", [], False),  # not an object
    ],
)
def test_block_shape_rule(b: Any, warnings: list[str], ok: bool) -> None:
    problem = block_shape_problem(b, warnings)
    assert (problem is None) is ok, problem
    if not ok:
        assert isinstance(problem, str) and problem  # a reason a reader can act on


def test_warnings_that_are_not_a_list_of_strings_do_not_excuse_a_skip() -> None:
    assert block_shape_problem(block("skipped_deadline"), None) is not None  # type: ignore[arg-type]
    assert block_shape_problem(block("skipped_deadline"), [None, 3]) is not None
