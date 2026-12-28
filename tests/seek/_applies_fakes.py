"""A scripted model for the applicability index: no network, a price of one's choosing."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping
from typing import Any

from pinq.types import CallTelemetry, EvidenceUnit

PASSAGE = re.compile(r"<<<P(\d+) n=([0-9a-f]{16})\n(.*?)\nP\1 n=\2>>>", re.S)


def shown(prompt: str) -> dict[int, str]:
    """The passages a prompt fences, by number: title, then text."""
    return {int(m.group(1)): m.group(3) for m in PASSAGE.finditer(prompt)}


def entry(n: int, body: str) -> dict[str, Any]:
    """A plausible expansion of a passage: two phrases built from its title's first word."""
    word = re.findall(r"[a-z]+", body.lower())[0]
    return {
        "n": n,
        "organisation": "",
        "applies_when": [f"you deal with {word} matters"],
        "said_as": [f"I have a {word} question"],
    }


def reply(entries: list[dict[str, Any]]) -> str:
    return json.dumps({"passages": entries})


def tel(usd: float = 0.0, *, prompt: int = 100, completion: int = 50) -> CallTelemetry:
    return CallTelemetry(
        call_id="c", actor="applicability", model="m", provider="fake", request_sha="r",
        response_sha="s", tok_prompt=prompt, tok_completion=completion, usd=usd,
    )  # fmt: skip


class FakeModel:
    """Answers each prompt with `script(passages, i)` (i: the call's number), or with one
    `entry` per passage. Records every prompt, and the most calls it saw at once."""

    def __init__(
        self,
        script: Callable[[dict[int, str], int], Any] | None = None,
        *,
        usd: float = 0.0,
        on_call: Callable[[int], None] | None = None,
    ) -> None:
        self.script = script
        self.usd = usd
        self.on_call = on_call
        self.prompts: list[str] = []
        self.kw: list[dict[str, Any]] = []
        self.now = 0
        self.peak = 0
        self._lock = threading.Lock()

    @property
    def calls(self) -> int:
        return len(self.prompts)

    @property
    def bodies(self) -> list[str]:
        """Every passage shown, in order of the calls."""
        return [b for p in self.prompts for b in shown(p).values()]

    def complete(
        self, *, role: str, messages: list[Mapping[str, Any]], seed: int,
        max_tokens: int | None = None, **kw: Any,
    ) -> tuple[str, CallTelemetry]:  # fmt: skip
        (message,) = messages
        with self._lock:
            i = len(self.prompts)
            self.prompts.append(message["content"])
            self.kw.append({"role": role, "seed": seed, "max_tokens": max_tokens, **kw})
            self.now += 1
            self.peak = max(self.peak, self.now)
        try:
            if self.on_call is not None:
                self.on_call(i)
            passages = shown(message["content"])
            if self.script is None:
                out: Any = reply([entry(n, b) for n, b in passages.items()])
            else:
                out = self.script(passages, i)
            if isinstance(out, BaseException):
                raise out
            return out, tel(self.usd)
        finally:
            with self._lock:
                self.now -= 1


def units(*texts: str) -> list[EvidenceUnit]:
    return [
        EvidenceUnit.make(
            corpus_id="c", doc_id=f"d{i}", span=f"0:{len(t)}", title=t.split()[0], text=t
        )
        for i, t in enumerate(texts)
    ]
