"""The API key: held in one object that never shows it."""

from __future__ import annotations

from collections.abc import Generator

import httpx

MASK = "***"


class Secret:
    """A credential. `repr` and `str` show `***`; `reveal()` returns the value. No
    `__dict__`: `vars()` of anything holding one shows the mask."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError("the API key must be a non-empty string")
        if value != value.strip() or any(c in value for c in "\r\n\x00"):
            raise ValueError("the API key must not contain whitespace at its ends or line breaks")
        self._value = value

    def reveal(self) -> str:
        return self._value

    def scrub(self, text: str) -> str:
        """`text` with every occurrence of the value replaced by the mask."""
        return text.replace(self._value, MASK)

    def __repr__(self) -> str:
        return f"Secret({MASK!r})"

    def __str__(self) -> str:
        return MASK


class BearerAuth(httpx.Auth):
    """Adds `Authorization: Bearer <key>` to each request as it is sent, so the key is not
    among the client's default headers."""

    def __init__(self, secret: Secret) -> None:
        self._secret = secret

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        request.headers["Authorization"] = f"Bearer {self._secret.reveal()}"
        yield request

    def __repr__(self) -> str:
        return "BearerAuth(***)"
