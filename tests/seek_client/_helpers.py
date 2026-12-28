"""Shared by the client's unit tests: a recording MockTransport handler and canned replies.

The fake clock is `conftest.clock` (autouse): no test of this directory sleeps for real.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

import httpx
from tests.seek_client._samples import CITING

KEY = "sk-test-" + "z" * 40  # pragma: allowlist secret
BASE = "https://seek.example.test"
KEY_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    """A MockTransport handler that answers from a list (the last answer repeats) and keeps
    every request it saw."""

    def __init__(self, *answers: httpx.Response | Exception | Handler) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        answer = self.answers[min(len(self.requests), len(self.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        if callable(answer) and not isinstance(answer, httpx.Response):
            return answer(request)
        return answer

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def ok(body: dict[str, Any] = CITING) -> httpx.Response:
    return httpx.Response(200, json=body)


def err(
    status: int, code: str, headers: dict[str, str] | None = None, **extra: Any
) -> httpx.Response:
    return httpx.Response(
        status,
        json={"error": {"code": code, "message": f"{code} message", **extra}},
        headers=headers,
    )
