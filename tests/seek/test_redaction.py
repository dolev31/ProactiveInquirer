"""Redaction of what the service logs about upstream failures (no keys, no query strings)."""

from __future__ import annotations

import logging

import pytest

from pinq_service.deadline import RunHealth
from pinq_service.redaction import RedactingFormatter, redact

SECRET = "sk-live-0123456789"  # pragma: allowlist secret # gitleaks:allow


@pytest.mark.parametrize(
    ("raw", "kept", "gone"),
    [
        (
            f"GET https://user:{SECRET}@api.example.com/v1/x?key={SECRET}#frag failed",
            "https://api.example.com/v1/x",
            [SECRET, "user:", "#frag"],
        ),
        (f"Authorization: Bearer {SECRET}\nnext line", "next line", [SECRET]),
        (f"headers={{'x-api-key': '{SECRET}'}}", "x-api-key", [SECRET]),
        (f"token Bearer {SECRET} rejected", "rejected", [SECRET]),
        ("http://gateway.internal:4000/v1 refused", "http://gateway.internal:4000/v1", []),
    ],
)
def test_redact(raw: str, kept: str, gone: list[str]) -> None:
    out = redact(raw)
    assert kept in out
    for g in gone:
        assert g not in out


def test_redacting_formatter_covers_the_traceback() -> None:
    fmt = RedactingFormatter("%(message)s")
    try:
        raise ConnectionError(f"https://h.example/v1?api_key={SECRET}")
    except ConnectionError:
        import sys

        rec = logging.LogRecord("x", logging.ERROR, __file__, 1, "boom", None, sys.exc_info())
    out = fmt.format(rec)
    assert "ConnectionError" in out and SECRET not in out


def test_absorbed_failures_are_logged_redacted_at_debug(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="pinq_service")
    try:
        raise ConnectionError(f"https://u:{SECRET}@h.example/v1?k={SECRET} refused")
    except ConnectionError as e:
        RunHealth().fail("drafter", e)
    (rec,) = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert "drafter" in rec.getMessage() and "ConnectionError" in rec.getMessage()
    assert SECRET not in rec.getMessage() and rec.exc_info is None


@pytest.mark.parametrize(
    ("raw", "gone", "kept"),
    [
        ("https://user:pa/ss@gw.internal/v1?key=abc", ["pa/ss", "user", "abc"], "gw.internal/v1"),
        ("https://a@b:c@gw.internal/v1", ["a@b", ":c@"], "https://gw.internal/v1"),
        (
            "Incorrect API key provided: sk-proj-ABCDEF1234567890",  # pragma: allowlist secret # gitleaks:allow
            ["ABCDEF1234567890"],  # pragma: allowlist secret
            "sk-***",
        ),  # pragma: allowlist secret
        (
            "password=hunter2 secret: s3cr3t",
            ["hunter2", "s3cr3t"],
            "password=",
        ),  # pragma: allowlist secret
        ("client_secret=xyz&x=1", ["xyz"], "client_secret="),  # pragma: allowlist secret
        ('{"passwd": "pw123", "ok": 1}', ["pw123"], "passwd"),  # pragma: allowlist secret
    ],
)
def test_redact_more(raw: str, gone: list[str], kept: str) -> None:
    out = redact(raw)
    assert kept in out
    for g in gone:
        assert g not in out, (g, out)


def test_ordinary_text_is_left_alone() -> None:
    text = "the task-oriented skill set; 3 tokens were sent"
    assert redact(text) == text
