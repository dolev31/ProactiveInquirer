"""PDF pages as text: what `pinq-seek index` reads from `.pdf` files.

`pypdf` (the `service` extra) extracts each page's text (`PageObject.extract_text()`, its
default "plain" mode); it is imported only when a PDF is read. A page's text has its line
ends made `\\n`, its lines' trailing spaces removed, a lone surrogate (from a broken
ToUnicode map) replaced by U+FFFD, and is stripped. A page whose text is then empty is "a
page without text" (`PdfText.empty`): counted and reported, never a document.

Output depends on pypdf's version as well as on the bytes, so the version enters the
recorded `extractor_version` (`"1+pypdf-<version>"`; the `1` is this module's rules).

**Failures** (`ExtractError`, the whole file): encrypted (no password support, not even an
empty user password: decrypting AES needs an optional dependency, so whether a file worked
would depend on the environment); unreadable (pypdf cannot parse it, or a page's extraction
raises: a partial file is not silently indexed); no pages; no page with text ("a scanned
PDF? OCR is not supported"); pypdf not installed.

**What pypdf logs** while reading a file (a recovered cross-reference table, a missing EOF
marker) is collected, not left to reach stderr as a line that names no file: the distinct
messages, in order, are `PdfText.warnings`, and a failure's message ends with them
(`said`). Only the reading thread's records are collected; a handler sits on the `pypdf`
logger for the duration of the call.
"""

from __future__ import annotations

import io
import logging
import re
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from pinq_service.ingest import ExtractError

EXTRACTOR = "pinq_service.ingest.pdftext"
VERSION = "1"
WARNINGS_SHOWN = 5  # pypdf messages quoted in a note or a failure; the rest are counted
_SURROGATE = re.compile("[\ud800-\udfff]")


@dataclass(frozen=True, slots=True)
class PdfText:
    """`pages`: (page number from 1, text) of the pages with text; `empty`: the numbers of
    pages without text; `n_pages`: all pages; `warnings`: what pypdf logged, distinct, in
    order."""

    pages: list[tuple[int, str]]
    empty: list[int]
    n_pages: int
    warnings: tuple[str, ...] = ()


def _pypdf():  # noqa: ANN202 - the module
    try:
        import pypdf
    except ImportError:
        raise ExtractError(
            "pypdf is not installed (PDF needs the service extra: pip install '.[service]')"
        ) from None
    return pypdf


def extractor_version() -> str:
    """The recorded version of what produced a PDF's text: these rules and pypdf's."""
    return f"{VERSION}+pypdf-{_pypdf().__version__}"


def said(warnings: tuple[str, ...]) -> str:
    """`pypdf: a; b; ...; N more`: what pypdf logged, for a note or a failure message."""
    shown = "; ".join(warnings[:WARNINGS_SHOWN])
    more = len(warnings) - WARNINGS_SHOWN
    return f"pypdf: {shown}" + (f"; {more} more" if more > 0 else "")


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.thread = threading.get_ident()
        self.messages: dict[str, None] = {}

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self.thread:
            return
        try:
            message = record.getMessage()
        except Exception:  # a malformed record: its template, not a crash
            message = str(record.msg)
        self.messages.setdefault(message, None)


@contextmanager
def _pypdf_log() -> Iterator[_Collect]:
    collect = _Collect()
    logger = logging.getLogger("pypdf")
    logger.addHandler(collect)
    try:
        yield collect
    finally:
        logger.removeHandler(collect)


def _clean(text: str) -> str:
    text = _SURROGATE.sub("\ufffd", text.replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def extract_pdf(data: bytes) -> PdfText:
    """The text of each page of a PDF; ExtractError (the reason) when it has none."""
    pypdf = _pypdf()
    with _pypdf_log() as log:
        try:
            pages, empty, n = _pages(pypdf, data)
        except ExtractError as e:
            if not log.messages:
                raise
            raise ExtractError(f"{e}; {said(tuple(log.messages))}") from None
    return PdfText(pages, empty, n, tuple(log.messages))


def _pages(pypdf, data: bytes) -> tuple[list[tuple[int, str]], list[int], int]:  # noqa: ANN001
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ExtractError(
                "encrypted: password-protected or permission-restricted PDFs are not "
                "supported (save an unencrypted copy)"
            )
        pages = reader.pages
        n = len(pages)
    except ExtractError:
        raise
    except Exception as e:  # pypdf raises many types on a damaged file
        raise ExtractError(f"unreadable PDF ({type(e).__name__})") from None
    if n == 0:
        raise ExtractError("a PDF with no pages")
    out: list[tuple[int, str]] = []
    empty: list[int] = []
    for i in range(n):
        try:
            text = _clean(pages[i].extract_text() or "")
        except Exception as e:
            raise ExtractError(f"unreadable PDF: page {i + 1} ({type(e).__name__})") from None
        if text:
            out.append((i + 1, text))
        else:
            empty.append(i + 1)
    if not out:
        raise ExtractError(
            f"no extractable text on any of its {n} pages (a scanned PDF? OCR is not supported)"
        )
    return out, empty, n
