"""Extractors that turn the bytes of a local file into text, for `pinq-seek index`.

- `htmltext`: `.html` / `.htm` (stdlib only; a tokenizer of its own, see its docstring);
- `pdftext`: `.pdf` (`pypdf`, imported only when a PDF is read);
- `manifest`: the per-file source records a collection's manifest carries, and the diff
  `index --sync` reports.

Each extractor is a pure function of the file's bytes and its recorded version: collections
are content-addressed, so an extractor that changed its output without changing its version
would move a collection's sha256 with nothing in its manifest saying why. A failure is an
`ExtractError` whose message says why and never quotes the file's text; `localdocs` prefixes
the file's path.
"""

from __future__ import annotations


class ExtractError(ValueError):
    """This file cannot be turned into text; the message is the reason (no file name)."""
