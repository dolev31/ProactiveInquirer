"""An incremental `text/event-stream` parser (WHATWG HTML, "Server-sent events").

Lines end in CRLF, LF or CR, and a CRLF split across two chunks is one line end. A line that
starts with ":" is a comment (the service's heartbeat). `event:` names the event, each `data:`
line adds a line to its data (joined with "\\n"), one space after the colon is dropped, `id:`
and `retry:` and unknown fields are ignored, a blank line dispatches the event (an event with
no data line is not dispatched). A byte-order mark at the start is dropped, and an event the
stream did not end with a blank line is discarded.
"""

from __future__ import annotations

import re

_LINE_END = re.compile(r"\r\n|\r|\n")


class SSEParser:
    def __init__(self) -> None:
        self._tail = ""
        self._after_cr = False  # the last chunk ended in CR: a leading LF is its CRLF's
        self._started = False
        self._event = ""
        self._data: list[str] = []

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        """The (event name, data) of every event `chunk` completes, in order."""
        if not chunk:
            return []
        if not self._started:
            self._started = True
            chunk = chunk.removeprefix("\ufeff")
        if self._after_cr and chunk.startswith("\n"):
            chunk = chunk[1:]
        text = self._tail + chunk
        self._after_cr = text.endswith("\r")
        lines = _LINE_END.split(text)
        self._tail = lines.pop()
        out: list[tuple[str, str]] = []
        for line in lines:
            event = self._line(line)
            if event is not None:
                out.append(event)
        return out

    def _line(self, line: str) -> tuple[str, str] | None:
        if line == "":
            data, name = self._data, self._event or "message"
            self._data, self._event = [], ""
            return (name, "\n".join(data)) if data else None
        if line.startswith(":"):
            return None
        name, colon, value = line.partition(":")
        if colon and value.startswith(" "):
            value = value[1:]
        if name == "event":
            self._event = value
        elif name == "data":
            self._data.append(value)
        return None
