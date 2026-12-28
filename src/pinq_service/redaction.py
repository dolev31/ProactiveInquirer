"""Redaction for logs about upstream failures.

Upstream exception text can carry what must never be logged: a credential in a URL's
userinfo or query string, a header value, a bearer token. `redact` removes them from any
text: URLs keep scheme, host, port and path (userinfo, query and fragment are dropped, a
dropped query shows as `?…`; userinfo is everything up to the last "@" before the host),
credential-bearing headers and key=value pairs (authorization, api keys, tokens, cookies,
password, secret, client_secret) and `Bearer` tokens become `***`, and provider keys shaped
`sk-…` become `sk-***`. A value registered with `protect` (the gateway key at `serve`) is removed
wherever it stands, whatever its shape: a provider's own header name is not one `redact` knows.
`RedactingFormatter` applies it to a whole formatted record, traceback included; the service
itself logs tracebacks pre-redacted (`format_exception`), so a handler without this
formatter still never receives them raw.
"""

from __future__ import annotations

import logging
import re
import traceback
from collections.abc import Iterator
from contextlib import contextmanager

# Userinfo runs to the LAST "@" before the host (parsers disagree on "/" and "@" inside it,
# so over-reading is the safe direction).
_URL = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.-]*://)(?:[^\s'\"]*@)?(?P<host>[^\s/?#@'\"]+)"
    r"(?P<path>[^\s?#'\"]*)(?P<query>\?[^\s#'\"]*)?(?:#[^\s'\"]*)?"
)
_SECRET_NAMES = (
    r"authorization|proxy-authorization|x-api-key|api[-_]?key|cookie|set-cookie|token"
    r"|password|passwd|pwd|client[-_]?secret|api[-_]?secret|secret"
)
_PROVIDER_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")
_HEADER = re.compile(
    rf"(?i)(?P<name>['\"]?(?:{_SECRET_NAMES})['\"]?\s*[:=]\s*)(?P<value>[^\n,}}]+)"
)
_BEARER = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")


MIN_PROTECTED_CHARS = 8  # a shorter value would blank ordinary words out of every line
_protected: set[str] = set()


def protect(*values: str | None) -> None:
    """Remove these exact values from every text `redact` sees, from now on."""
    _protected.update(v for v in values if v and len(v) >= MIN_PROTECTED_CHARS)


@contextmanager
def protecting(*values: str | None) -> Iterator[None]:
    """`protect` for the length of a block (tests)."""
    before = set(_protected)
    protect(*values)
    try:
        yield
    finally:
        _protected.clear()
        _protected.update(before)


def _url(m: re.Match[str]) -> str:
    return (
        m.group("scheme") + m.group("host") + m.group("path") + ("?…" if m.group("query") else "")
    )


def redact(text: str) -> str:
    for value in sorted(_protected, key=len, reverse=True):
        text = text.replace(value, "***")
    text = _URL.sub(_url, text)
    text = _PROVIDER_KEY.sub("sk-***", text)
    text = _HEADER.sub(lambda m: m.group("name") + "***", text)
    return _BEARER.sub(lambda m: m.group(1) + " ***", text)


def format_exception(exc: BaseException) -> str:
    """The exception's traceback, redacted."""
    return redact("".join(traceback.format_exception(exc)))


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record))
