"""Source records: which files a collection was built from, and the file-level diff of a sync.

A collection published by `pinq-seek index` carries `sources` in its `manifest.json`: one
record per file read, sorted by path,

    {"path", "sha256", "bytes", "kind", "extractor", "extractor_version", "n_docs"}

`path` is relative to the indexed directory (POSIX), `sha256` and `bytes` are the file's
bytes, `kind` is how it was read (txt, md, jsonl, html, pdf), `extractor` and
`extractor_version` name the code that turned it into documents (a change there can change
the documents of an unchanged file), and `n_docs` is how many documents it gave (0 for a file
without text). The records describe the docs; they are not part of the docs bytes, so they
never move the collection's sha256.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

SOURCE_KEYS = ("path", "sha256", "bytes", "kind", "extractor", "extractor_version", "n_docs")
_SHA = re.compile(r"^[0-9a-f]{64}$")


def source_record(
    path: str, data: bytes, kind: str, extractor: str, extractor_version: str, n_docs: int
) -> dict[str, Any]:
    return {
        "path": path,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "kind": kind,
        "extractor": extractor,
        "extractor_version": extractor_version,
        "n_docs": n_docs,
    }


def _count(i: int, key: str, v: Any) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise ValueError(f"source {i}: {key!r} must be a non-negative integer")
    return v


def check_sources(sources: Iterable[Mapping[str, Any]], *, n_docs: int) -> list[dict[str, Any]]:
    """Validated copies sorted by path; ValueError for a malformed record, a repeated path, or
    document counts that do not add up to the collection's `n_docs`."""
    out: list[dict[str, Any]] = []
    for i, s in enumerate(sources):
        if not isinstance(s, Mapping) or set(s) != set(SOURCE_KEYS):
            raise ValueError(f"source {i}: needs exactly the fields {list(SOURCE_KEYS)}")
        for key in ("path", "kind", "extractor", "extractor_version"):
            if not isinstance(s[key], str) or not s[key]:
                raise ValueError(f"source {i}: {key!r} must be a non-empty string")
        if not isinstance(s["sha256"], str) or not _SHA.fullmatch(s["sha256"]):
            raise ValueError(f"source {i}: 'sha256' must be 64 lowercase hex digits")
        out.append({k: s[k] for k in SOURCE_KEYS})
        _count(i, "bytes", s["bytes"])
        _count(i, "n_docs", s["n_docs"])
    out.sort(key=lambda s: s["path"])
    paths = [s["path"] for s in out]
    if len(set(paths)) != len(paths):
        raise ValueError("source paths must be unique")
    total = sum(s["n_docs"] for s in out)
    if total != n_docs:
        raise ValueError(f"the sources give {total} documents, the collection has {n_docs}")
    return out


@dataclass
class SourceDiff:
    """Paths by status. `changed` maps a path to why: "bytes" (the file changed) or
    "extractor" (same bytes, other extractor or extractor version)."""

    added: list[str] = field(default_factory=list)
    changed: dict[str, str] = field(default_factory=dict)
    removed: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)


def diff_sources(
    old: Iterable[Mapping[str, Any]] | None, new: Iterable[Mapping[str, Any]]
) -> SourceDiff:
    """The file-level difference from `old` (a published manifest's sources; None when it
    has none, so every file is added) to `new`."""
    before = {s["path"]: s for s in old or ()}
    after = {s["path"]: s for s in new}
    d = SourceDiff()
    for path in sorted(after):
        was, now = before.get(path), after[path]
        if was is None:
            d.added.append(path)
        elif was["sha256"] != now["sha256"]:
            d.changed[path] = "bytes"
        elif (was["extractor"], was["extractor_version"]) != (
            now["extractor"],
            now["extractor_version"],
        ):
            d.changed[path] = "extractor"
        else:
            d.unchanged.append(path)
    d.removed = sorted(set(before) - set(after))
    return d
