"""What a hosted collection WITHOUT the applicability index is: the builder of the goldens in
test_applies_off.py, and the script that recorded them with the code from BEFORE this
feature.

Everything here uses only APIs that existed then, so the same code recorded the values
there and rebuilds what the tests compare here: "off is identical" is a comparison against what
the commit before produced. The creation time is frozen; nothing else is masked.

Recorded with the earlier code's `src` first on the path:
`PYTHONPATH=<checkout>/src:<checkout> python -m tests.seek._applies_base`.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pinq_service import cli
from pinq_service.canon import render_structured
from pinq_service.evidence import units_from
from pinq_service.retrieval.embedder import HashingEmbedder
from pinq_service.sources import hosted
from pinq_service.sources.base import ToolCall
from pinq_service.sources.hosted import CollectionRegistry, HostedSource

ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France.", "uri": "https://x/1"},
    {"id": "d2", "title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"id": "d3", "title": "Rome", "text": "Rome is the capital of Italy, on the Tiber."},
    {
        "id": "d4",
        "title": "Rivers",
        "text": "The Seine flows through Paris; the Spree, Berlin. " * 40,
    },
]
CALLS: tuple[dict[str, Any], ...] = (
    {"query": "capital of France", "k": 2},
    {"query": "river through Berlin"},
    {"query": "nothing matches zzz"},
    {"query": ""},
    {"query": "Paris", "k": 0},
    {"query": "Paris", "other": 1},
)


class _Frozen(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        return datetime(2026, 12, 22, 9, 0, 0, tzinfo=UTC)


@contextlib.contextmanager
def frozen_clock() -> Iterator[None]:
    real = hosted.datetime
    hosted.datetime = _Frozen  # type: ignore[misc]
    try:
        yield
    finally:
        hosted.datetime = real  # type: ignore[misc]


def _tree(d: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.iterdir())}


def _spec(spec: Any) -> dict[str, Any]:
    """The listing's fields as the code before this feature has them."""
    return {
        "source": spec.source,
        "name": spec.name,
        "description": spec.description,
        "input_schema": render_structured(spec.input_schema),
        "kind": spec.kind,
        "query_arg": spec.query_arg,
        "read_only": spec.read_only,
        "refused_reason": spec.refused_reason,
    }


def collection(root: Path, *, hybrid: bool) -> dict[str, Any]:
    """Everything observable of one collection published without the index."""
    reg = CollectionRegistry(root, unit_chars=1200, embedders=lambda identity: HashingEmbedder(64))
    with frozen_clock():
        manifest = reg.register(
            "acme", "wiki", ROWS, embedder=HashingEmbedder(64) if hybrid else None
        )
    d = root / "acme" / "wiki"
    coll = reg.get("acme", "wiki")
    src = HostedSource("hosted:wiki", coll)
    calls = []
    for args in CALLS:
        r = src.call(ToolCall("hosted:wiki", "search", args), timeout_s=30.0)
        calls.append(
            {
                "error": r.error,
                "items": [[i.doc_id, i.title, i.uri, len(i.text)] for i in r.items],
                "uids": [u.uid for u in units_from(r, unit_chars=1200)],
            }
        )
    return {
        "manifest": (d / "manifest.json").read_text(),
        "returned": json.loads(json.dumps(manifest)),
        "files": _tree(d),
        "cache_key": [list(k) for k in reg._cache],
        "cached_bytes": reg._cached_bytes,
        "identity": coll.identity,
        "listing": [_spec(s) for s in src.open()],
        "calls": calls,
        "summary": reg.listing(),
        "delete_plan": reg.delete_plan("acme", "wiki"),
    }


COMMANDS: tuple[tuple[str, ...], ...] = (
    ("index", "{docs}", "--tenant", "acme", "--name", "notes", "--dry-run"),
    ("index", "{docs}", "--tenant", "acme", "--name", "notes"),
    ("index", "{docs}", "--tenant", "acme", "--name", "notes", "--sync"),
    ("collections", "show", "--tenant", "acme", "--name", "notes"),
    ("collections", "list"),
    ("collections", "delete", "--tenant", "acme", "--name", "notes"),
)


def commands(root: Path) -> list[dict[str, Any]]:
    """What the CLI prints for `COMMANDS` over two small files (the directory shown as ROOT).
    The caller has pointed the PINQ_SEEK_* paths at `root`."""
    docs = root / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Otters hold hands while they sleep in kelp forests.")
    (docs / "b.md").write_text("# Bees\nBees dance to tell the hive where flowers are.\n")
    key = root / "acme.key"
    key.write_text("applies-key-" + "k" * 40)
    assert cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key)]) == 0
    out = []
    for argv in COMMANDS:
        so, se = io.StringIO(), io.StringIO()
        with frozen_clock(), contextlib.redirect_stdout(so), contextlib.redirect_stderr(se):
            code = cli.main([a.replace("{docs}", str(docs)) for a in argv])
        text = (so.getvalue() + se.getvalue()).replace(str(root.resolve()), "ROOT")
        out.append({"argv": list(argv), "code": code, "text": text.replace(str(root), "ROOT")})
    return out


def environment(root: Path) -> dict[str, str]:
    return {
        "PINQ_SEEK_TENANTS_FILE": str(root / "tenants.json"),
        "PINQ_SEEK_COLLECTIONS_DIR": str(root / "collections"),
        "PINQ_SEEK_RUNSTORE_DIR": str(root / "runs"),
    }


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as t:
        base = Path(t).resolve()
        for sub in ("plain", "hybrid", "cli"):
            (base / sub).mkdir()
        os.environ.update(environment(base / "cli"))
        with contextlib.redirect_stdout(io.StringIO()):
            record = {
                "plain": collection(base / "plain", hybrid=False),
                "hybrid": collection(base / "hybrid", hybrid=True),
                "cli": commands(base / "cli"),
            }
    print(json.dumps(record, indent=1, sort_keys=True, ensure_ascii=False))
