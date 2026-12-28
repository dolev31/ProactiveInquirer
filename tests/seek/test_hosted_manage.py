"""Hosted collections as something an operator maintains: the source manifest `register`
records, the docs sha a sync compares, listing, and a delete that nothing serves afterwards.

The pins at the top were recorded before the source manifest existed: without
`sources` the docs bytes, the sha and the manifest are byte for byte what they were.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from pinq_service.driver import DefaultSourceFactory
from pinq_service.ingest.manifest import diff_sources, source_record
from pinq_service.models import HostedSourceSpec
from pinq_service.settings import Settings
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.hosted import CollectionRegistry, HostedSource

PIN_ROWS = [
    {"id": "a.txt", "title": "a.txt", "text": "Alpha one.\n\nAlpha two."},
    {"id": "guide/setup.md#1", "title": "guide/setup.md", "text": "Intro   sep é"},
    {"id": "faq-1", "text": "A question.", "uri": "https://example.org/faq#1"},
]
PIN_SHA = (
    "40707ab22b5cfc42e769d9061886ad42ae6b9836861186463ac1621cc3e31556"  # pragma: allowlist secret
)
PIN_DOCS = (
    b'{"id":"a.txt","text":"Alpha one.\\n\\nAlpha two.","title":"a.txt"}\n'
    b'{"id":"guide/setup.md#1","text":"Intro \xe2\x80\xa8 sep \xc3\xa9","title":"guide/setup.md"}\n'
    b'{"id":"faq-1","text":"A question.","uri":"https://example.org/faq#1"}\n'
)


def sources_for(rows: list[dict[str, Any]], *, version: str = "1") -> list[dict[str, Any]]:
    """One source per row (a file per document), in reverse path order."""
    return [
        source_record(f"src/{r['id']}", r["text"].encode(), "txt", "x.txt", version, 1)
        for r in reversed(rows)
    ]


# ----------------------------------------------------------------- the off path, pinned


def test_register_without_sources_is_byte_identical_to_before(tmp_path: Path) -> None:
    m = CollectionRegistry(tmp_path).register("acme", "pin", PIN_ROWS)
    d = tmp_path / "acme" / "pin"
    assert sorted(p.name for p in d.iterdir()) == [
        ".lock",
        f"docs-{PIN_SHA}.jsonl",
        "manifest.json",
    ]
    assert (d / f"docs-{PIN_SHA}.jsonl").read_bytes() == PIN_DOCS
    assert set(m) == {"name", "n_docs", "sha256", "created_at", "docs"}
    expected = (
        f'{{"created_at": "{m["created_at"]}", "docs": "docs-{PIN_SHA}.jsonl", "n_docs": 3, '
        f'"name": "pin", "sha256": "{PIN_SHA}"}}'
    )
    assert (d / "manifest.json").read_bytes() == expected.encode()


# ----------------------------------------------------------------- the source manifest


def test_sources_are_recorded_sorted_and_move_nothing_else(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    m = reg.register("acme", "pin", PIN_ROWS, sources=sources_for(PIN_ROWS))
    assert m["sha256"] == PIN_SHA and m["docs"] == f"docs-{PIN_SHA}.jsonl"
    d = tmp_path / "acme" / "pin"
    assert (d / m["docs"]).read_bytes() == PIN_DOCS
    on_disk = json.loads((d / "manifest.json").read_bytes())
    assert on_disk == m
    assert [s["path"] for s in m["sources"]] == [
        "src/a.txt",
        "src/faq-1",
        "src/guide/setup.md#1",
    ]
    assert m["sources"][0] == {
        "path": "src/a.txt",
        "sha256": hashlib.sha256(b"Alpha one.\n\nAlpha two.").hexdigest(),
        "bytes": len(b"Alpha one.\n\nAlpha two."),
        "kind": "txt",
        "extractor": "x.txt",
        "extractor_version": "1",
        "n_docs": 1,
    }
    # the loaded collection's identity (corpus_hash) is the docs sha, sources or not
    assert reg.get("acme", "pin").retriever.corpus_hash == PIN_SHA


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda s: s[0].pop("kind"), "exactly the fields"),
        (lambda s: s[0].update(extra=1), "exactly the fields"),
        (lambda s: s[0].update(n_docs=2), "give 4 documents, the collection has 3"),
        (lambda s: s[1].update(path=s[0]["path"]), "unique"),
        (lambda s: s[0].update(sha256="ABC"), "64 lowercase hex"),
        (lambda s: s[0].update(bytes=True), "'bytes' must be a non-negative integer"),
        (lambda s: s[0].update(extractor=""), "'extractor' must be a non-empty string"),
    ],
)
def test_malformed_sources_are_refused_and_nothing_is_written(
    tmp_path: Path, mutate: Any, message: str
) -> None:
    sources = sources_for(PIN_ROWS)
    mutate(sources)
    with pytest.raises(ValueError, match=message):
        CollectionRegistry(tmp_path).register("acme", "pin", PIN_ROWS, sources=sources)
    assert not (tmp_path / "acme" / "pin" / "manifest.json").exists()


def test_the_docs_sha_of_rows_is_register_s_without_writing(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path, max_collection_bytes=len(PIN_DOCS))
    assert reg.docs_sha256(PIN_ROWS) == PIN_SHA
    assert not (tmp_path / "acme").exists()
    with pytest.raises(ValueError, match="unique"):
        reg.docs_sha256([*PIN_ROWS, PIN_ROWS[0]])
    with pytest.raises(ValueError, match="exceeds"):
        CollectionRegistry(tmp_path, max_collection_bytes=len(PIN_DOCS) - 1).docs_sha256(PIN_ROWS)


def test_a_sync_diff_names_added_changed_removed_and_unchanged() -> None:
    old = [
        source_record("a.txt", b"a", "txt", "x", "1", 1),
        source_record("b.pdf", b"b", "pdf", "p", "1+pypdf-5", 1),
        source_record("c.md", b"c", "md", "x", "1", 1),
        source_record("gone.txt", b"g", "txt", "x", "1", 1),
    ]
    new = [
        source_record("a.txt", b"a", "txt", "x", "1", 1),
        source_record("b.pdf", b"b", "pdf", "p", "1+pypdf-6", 1),
        source_record("c.md", b"c2", "md", "x", "1", 1),
        source_record("new.html", b"n", "html", "h", "1", 1),
    ]
    d = diff_sources(old, new)
    assert d.added == ["new.html"] and d.removed == ["gone.txt"] and d.unchanged == ["a.txt"]
    assert d.changed == {"b.pdf": "extractor", "c.md": "bytes"}
    assert diff_sources(None, new).added == ["a.txt", "b.pdf", "c.md", "new.html"]


# ----------------------------------------------------------------- reading the manifest


def test_manifest_and_listing(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    assert reg.manifest("acme", "pin") is None and reg.listing() == []
    m1 = reg.register("acme", "pin", PIN_ROWS, sources=sources_for(PIN_ROWS))
    m2 = reg.register("other", "wiki", PIN_ROWS[:1])
    assert reg.manifest("acme", "pin") == m1
    (tmp_path / "acme" / "not-a-collection").mkdir()  # no manifest: not listed
    (tmp_path / "acme" / "Bad.Name").mkdir()  # not a collection name: not listed
    (tmp_path / "acme" / "broken").mkdir()
    (tmp_path / "acme" / "broken" / "manifest.json").write_text("{not json")
    assert reg.listing() == [
        {"tenant": "acme", "name": "broken", "error": "unreadable manifest"},
        {
            "tenant": "acme",
            "name": "pin",
            "n_docs": 3,
            "sha256": PIN_SHA,
            "created_at": m1["created_at"],
            "n_sources": 3,
        },
        {
            "tenant": "other",
            "name": "wiki",
            "n_docs": 1,
            "sha256": m2["sha256"],
            "created_at": m2["created_at"],
            "n_sources": None,
        },
    ]
    assert [e["name"] for e in reg.listing("other")] == ["wiki"]
    with pytest.raises(ValueError, match="collection name"):
        reg.manifest("acme", "../other")


# ----------------------------------------------------------------- delete


def _query(coll: Any, q: str) -> list[str]:
    src = HostedSource("hosted:pin", coll)
    return [
        i.doc_id for i in src.call(ToolCall(src.name, "search", {"query": q}), timeout_s=5).items
    ]


def test_delete_removes_every_file_and_no_registry_serves_it_after(tmp_path: Path) -> None:
    """The server's registry (here `server`) has the collection loaded and cached; the
    operator's (`cli`) deletes it. The server's next request for it is "unknown collection",
    never the cached index; a request that already holds the loaded index finishes."""
    server, cli = CollectionRegistry(tmp_path), CollectionRegistry(tmp_path)
    cli.register("acme", "pin", PIN_ROWS[:2])
    cli.register("acme", "pin", PIN_ROWS)  # the first version's docs file is superseded
    held = server.get("acme", "pin")  # loaded, cached; a request in flight holds this
    assert server.get("acme", "pin") is held  # the warm path
    d = tmp_path / "acme" / "pin"
    (d / "sidecar.bin").write_bytes(b"x")  # anything else in the directory goes too
    docs = sorted(p.name for p in d.glob("docs-*.jsonl"))
    assert len(docs) == 2
    plan = cli.delete_plan("acme", "pin")
    assert plan == sorted(["manifest.json", *docs, "sidecar.bin"])
    assert cli.delete("acme", "pin") == plan
    assert sorted(p.name for p in d.iterdir()) == [".lock"]  # kept: writers serialise on it
    for reg in (server, cli):
        with pytest.raises(SourceError, match="unknown collection 'pin'"):
            reg.get("acme", "pin")
        assert reg.manifest("acme", "pin") is None and reg.listing() == []
    assert _query(held, "Alpha") == ["a.txt"]  # the in-flight index finishes its call
    factory = DefaultSourceFactory(
        Settings(collections_dir=tmp_path), registry=server, egress=None, mcp_slots=None
    )

    class Tenant:
        id = "acme"

    with pytest.raises(SourceError, match="unknown collection 'pin'"):
        factory.build(
            HostedSourceSpec(type="hosted", collection="pin"),
            name="hosted:pin",
            tenant=Tenant(),
            open_timeout_s=5,
        )
    # registering the name again works, and is served fresh
    cli.register("acme", "pin", [{"id": "z", "text": "Zebra stripes."}])
    assert _query(server.get("acme", "pin"), "zebra") == ["z"]


def test_delete_evicts_the_deleting_registry_s_cache(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "pin", PIN_ROWS)
    reg.get("acme", "pin")
    assert reg._cache and reg._fast  # loaded
    reg.delete("acme", "pin")
    assert not reg._cache and not reg._fast and reg._cached_bytes == 0


def test_delete_refuses_unknown_bad_and_symlinked_names(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    with pytest.raises(ValueError, match="unknown collection 'pin'"):
        reg.delete("acme", "pin")
    with pytest.raises(ValueError, match="collection name"):
        reg.delete("acme", "..")
    reg.register("other", "wiki", PIN_ROWS)
    (tmp_path / "acme").mkdir()
    (tmp_path / "acme" / "wiki").symlink_to(tmp_path / "other" / "wiki")
    with pytest.raises(ValueError, match="symlink"):
        reg.delete("acme", "wiki")
    assert reg.manifest("other", "wiki") is not None  # nothing was removed through it


def test_delete_and_register_serialise_on_the_collection_lock(tmp_path: Path) -> None:
    """A register racing a delete either lands before it (and is deleted) or after it (and
    is the collection): never a manifest naming a docs file that is gone."""
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "pin", PIN_ROWS)
    errors: list[BaseException] = []

    def churn() -> None:
        try:
            for i in range(30):
                reg.register("acme", "pin", [{"id": f"d{i}", "text": f"text {i}"}])
        except BaseException as e:  # pragma: no cover - the assertion below reports it
            errors.append(e)

    t = threading.Thread(target=churn)
    t.start()
    for _ in range(30):
        try:
            reg.delete("acme", "pin")
        except ValueError:
            pass  # already deleted, not yet registered again
    t.join()
    assert errors == []
    m = reg.manifest("acme", "pin")
    if m is not None:
        assert (tmp_path / "acme" / "pin" / m["docs"]).is_file()
        assert reg.get("acme", "pin").manifest["sha256"] == m["sha256"]
