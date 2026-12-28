"""Scripted models of the two dossier roles for any corpus: replies built from what the prompt
shows, so a test needs to know no passage in advance. No network."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pinq_service.settings import Settings

PASSAGE = re.compile(r"<<<E(\d+) n=([0-9a-f]+)\n([^\n]*)\n(.*?)\nE\1 n=\2>>>", re.S)


def shown(prompt: str) -> dict[int, tuple[str, str]]:
    """The passages a dossier prompt fences: label number -> (title, text)."""
    return {int(m.group(1)): (m.group(3), m.group(4)) for m in PASSAGE.finditer(prompt)}


def plan(*queries: str) -> str:
    return json.dumps({"searches": [{"kind": "reference", "query": q} for q in queries]})


def judge(prompt: str) -> str:
    """The first passage answers the need (and is cited), the second applies, the others do not.
    Each quote is the passage's own text, as the service requires."""
    entries: list[dict[str, Any]] = []
    for n in shown(prompt):
        text = shown(prompt)[n][1]
        verdict = {1: "answers", 2: "applies"}.get(n, "no")
        entry: dict[str, Any] = {"passage": f"E{n}", "verdict": verdict}
        if verdict != "no":
            entry |= {"do": "Do what this passage says.", "quote": text[:200]}
        entries.append(entry)
    return json.dumps(
        {"passages": entries, "answer": "The first passage says it [E1].", "missing": ["when"]}
    )


def settling(prompt: str) -> str:
    """`judge`, whose assessor finds that the passages settle the request: no question is asked."""
    return json.dumps({**json.loads(judge(prompt)), "settled": True})


def boom(prompt: str) -> str:
    raise RuntimeError("the scripted model failed")


def roles(**overrides: Any) -> Mapping[str, Any]:
    """The two roles' scripts, by the service's role names. Their backup models fail, so a test
    that fails a role sees what the format does without it; one that wants a backup scripts it."""
    scripts = {"planner": lambda p: plan("one more search"), "assessor": judge}
    return scripts | {"planner_backup": boom, "assessor_backup": boom} | overrides


def sorting(**kw: Any) -> Settings:
    """The settings of a service that sorts what it found before it judges at most 100."""
    return Settings(**({"dossier_screen_passages": 300, "dossier_max_passages": 100} | kw))
