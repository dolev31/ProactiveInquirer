"""Hosted collections: registration on disk, BM25 search, tenant isolation, cache identity."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from pinq_service.sources import hosted as hosted_mod
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.hosted import (
    CollectionRegistry,
    HostedSource,
    collect_superseded_docs,
)

ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France.", "uri": "https://x/1"},
    {"id": "d2", "title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"id": "d3", "title": "Rome", "text": "Rome is the capital of Italy."},
]


@pytest.fixture
def reg(tmp_path: Path) -> CollectionRegistry:
    return CollectionRegistry(tmp_path, unit_chars=1200)


def _search(src: HostedSource, query: str, k: int | None = None) -> list:
    args = {"query": query} if k is None else {"query": query, "k": k}
    return list(src.call(ToolCall(src.name, "search", args), timeout_s=1.0).items)


# --------------------------------------------------------------------------- registration


def test_register_writes_docs_and_manifest(reg: CollectionRegistry, tmp_path: Path) -> None:
    manifest = reg.register("acme", "wiki", ROWS)
    d = tmp_path / "acme" / "wiki"
    on_disk = json.loads((d / "manifest.json").read_text())
    assert on_disk == manifest
    assert manifest["name"] == "wiki" and manifest["n_docs"] == 3
    assert len(manifest["sha256"]) == 64 and manifest["created_at"]
    assert manifest["docs"] == f"docs-{manifest['sha256']}.jsonl"  # content-addressed
    assert len((d / manifest["docs"]).read_text().splitlines()) == 3


def test_identical_rows_give_identical_sha(tmp_path: Path) -> None:
    a = CollectionRegistry(tmp_path / "a").register("t", "c", ROWS)
    b = CollectionRegistry(tmp_path / "b").register("t", "c", [dict(r) for r in ROWS])
    assert a["sha256"] == b["sha256"]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"id": "d1", "text": "x"}, {"id": "d1", "text": "y"}],  # duplicate id
        [{"id": "", "text": "x"}],
        [{"id": "d1", "text": ""}],
        [{"id": "d1", "text": "   "}],
        [{"id": 1, "text": "x"}],
        [{"id": "d1", "text": 5}],
        [{"id": "d1", "text": "x", "title": 3}],
        [{"id": "d1", "text": "x", "uri": 3}],
        [{"id": "d1", "text": "x", "extra": "no"}],
        ["not a mapping"],
    ],
)
def test_register_rejects_bad_rows(reg: CollectionRegistry, rows: list) -> None:
    with pytest.raises(ValueError):
        reg.register("acme", "wiki", rows)


@pytest.mark.parametrize(
    "name", ["", "Wiki", "../b", "a/b", "a\\b", ".hidden", "-x", "a" * 65, "a b", "a\x00"]
)
def test_bad_collection_names_are_rejected(reg: CollectionRegistry, name: str) -> None:
    with pytest.raises(ValueError):
        reg.register("acme", name, ROWS)
    with pytest.raises(SourceError):
        reg.get("acme", name)


@pytest.mark.parametrize("tenant", ["", "../acme", "a/b", "ACME", "."])
def test_bad_tenant_names_are_rejected(reg: CollectionRegistry, tenant: str) -> None:
    with pytest.raises(ValueError):
        reg.register(tenant, "wiki", ROWS)
    with pytest.raises(SourceError):
        reg.get(tenant, "wiki")


# --------------------------------------------------------------------------- isolation


def test_a_tenant_cannot_load_another_tenants_collection(reg: CollectionRegistry) -> None:
    reg.register("tenant-b", "secret", ROWS)
    with pytest.raises(SourceError, match="unknown collection"):
        reg.get("tenant-a", "secret")
    assert reg.get("tenant-b", "secret").manifest["n_docs"] == 3


def test_a_symlink_out_of_the_tenant_directory_is_refused(
    reg: CollectionRegistry, tmp_path: Path
) -> None:
    reg.register("tenant-b", "secret", ROWS)
    (tmp_path / "tenant-a").mkdir()
    os.symlink(tmp_path / "tenant-b" / "secret", tmp_path / "tenant-a" / "stolen")
    with pytest.raises(SourceError):
        reg.get("tenant-a", "stolen")


def test_a_tampered_docs_file_is_refused(reg: CollectionRegistry, tmp_path: Path) -> None:
    manifest = reg.register("acme", "wiki", ROWS)
    with open(tmp_path / "acme" / "wiki" / manifest["docs"], "a") as f:
        f.write(json.dumps({"id": "evil", "text": "planted"}) + "\n")
    with pytest.raises(SourceError, match="sha256"):
        reg.get("acme", "wiki")


def test_a_corrupt_manifest_is_a_source_error(reg: CollectionRegistry, tmp_path: Path) -> None:
    reg.register("acme", "wiki", ROWS)
    (tmp_path / "acme" / "wiki" / "manifest.json").write_text("{not json")
    with pytest.raises(SourceError):
        reg.get("acme", "wiki")


# --------------------------------------------------------------------------- search


def test_search_ranks_the_matching_doc_first(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    src = HostedSource("hosted:wiki", reg.get("acme", "wiki"))
    items = _search(src, "capital of Germany")
    assert items[0].doc_id == "d2" and items[0].title == "Berlin"
    assert "Germany" in items[0].text


def test_uri_travels_with_the_result(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    src = HostedSource("hosted:wiki", reg.get("acme", "wiki"))
    (top,) = _search(src, "France", k=1)
    assert (top.doc_id, top.uri) == ("d1", "https://x/1")


def test_k_limits_results(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    src = HostedSource("hosted:wiki", reg.get("acme", "wiki"))
    assert len(_search(src, "capital", k=2)) == 2


def test_a_hosted_search_is_the_reference_bm25(reg: CollectionRegistry) -> None:
    """Hosted collections search with the postings index, and it ranks exactly as the
    measuring instrument's BM25Retriever over the same units (tests/seek/test_bm25_postings.py
    pins the equivalence in general)."""
    from pinq_adapters.retrieval.bm25 import BM25Retriever
    from pinq_service.bm25 import BM25PostingsRetriever

    reg.register("acme", "c", _english_like(300))
    coll = reg.get("acme", "c")
    assert isinstance(coll.retriever, BM25PostingsRetriever)
    units = coll.retriever._units
    ref = BM25Retriever(units, corpus_id=coll.retriever.corpus_id, corpus_hash="x")
    for q in ("the history of the river", "a b c", "north south east west 1999", "zzzz"):
        for k in (1, 5, 20):
            assert coll.retriever.search(q, k) == ref.search(q, k)


def test_a_long_document_yields_several_windows(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path, unit_chars=40)
    long = " ".join(f"word{i} zebra" for i in range(30))
    reg.register("acme", "long", [{"id": "big", "text": long}])
    src = HostedSource("hosted:long", reg.get("acme", "long"))
    items = _search(src, "zebra", k=50)
    assert len(items) > 3
    assert all(i.doc_id == "big" and len(i.text) <= 40 for i in items)
    assert len({i.text for i in items}) == len(items)


def test_the_tool_spec_is_one_read_only_search(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    (spec,) = HostedSource("hosted:wiki", reg.get("acme", "wiki")).open()
    assert (spec.source, spec.name, spec.kind, spec.query_arg) == (
        "hosted:wiki",
        "search",
        "search",
        "query",
    )
    assert spec.read_only and spec.usable


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("other", {"query": "x"}),
        ("search", {}),
        ("search", {"query": ""}),
        ("search", {"query": 3}),
        ("search", {"query": "x", "k": 0}),
        ("search", {"query": "x", "k": True}),
        ("search", {"query": "x", "k": "3"}),
        ("search", {"query": "x", "k": 10_000}),
        ("search", {"query": "x", "extra": 1}),
    ],
)
def test_bad_calls_are_errors_not_exceptions(
    reg: CollectionRegistry, tool: str, args: dict
) -> None:
    reg.register("acme", "wiki", ROWS)
    src = HostedSource("hosted:wiki", reg.get("acme", "wiki"))
    res = src.call(ToolCall(src.name, tool, args), timeout_s=1.0)
    assert res.is_error and res.error and res.items == ()


def test_a_call_for_another_source_is_an_error(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    src = HostedSource("hosted:wiki", reg.get("acme", "wiki"))
    res = src.call(ToolCall("hosted:other", "search", {"query": "x"}), timeout_s=1.0)
    assert res.is_error


# --------------------------------------------------------------------------- cache


def test_get_is_cached_while_the_sha_is_unchanged(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    assert reg.get("acme", "wiki") is reg.get("acme", "wiki")


def test_re_registering_invalidates_the_cache(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    first = reg.get("acme", "wiki")
    reg.register("acme", "wiki", [{"id": "n1", "title": "Oslo", "text": "Oslo is in Norway."}])
    second = reg.get("acme", "wiki")
    assert second is not first
    src = HostedSource("hosted:wiki", second)
    assert [i.doc_id for i in _search(src, "Norway")] == ["n1"]
    assert _search(src, "Germany") == []


def test_cache_is_keyed_by_tenant(reg: CollectionRegistry) -> None:
    reg.register("a", "wiki", ROWS)
    reg.register("b", "wiki", ROWS)  # identical content, identical sha
    assert reg.get("a", "wiki") is not reg.get("b", "wiki")


def test_cache_is_bounded(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path, cache_size=2)
    for n in ("c1", "c2", "c3"):
        reg.register("acme", n, ROWS)
    first = reg.get("acme", "c1")
    reg.get("acme", "c2")
    reg.get("acme", "c3")  # evicts c1
    assert reg.get("acme", "c1") is not first


def test_concurrent_gets_are_safe(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    out: list = []
    threads = [
        threading.Thread(target=lambda: out.append(reg.get("acme", "wiki"))) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 8 and all(o.manifest == out[0].manifest for o in out)


# --------------------------------------------------------------------------- concurrency


def _rows(tag: str) -> list[dict]:
    return [{"id": "1", "text": f"doc {tag} " * 50}]


def test_concurrent_registers_never_leave_a_mismatched_collection(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    for trial in range(60):
        barrier = threading.Barrier(2)

        def write(tag: str) -> None:
            barrier.wait()
            reg.register("t1", "c", _rows(f"{tag}{trial}"))

        threads = [threading.Thread(target=write, args=(x,)) for x in ("A", "B")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        got = reg.get("t1", "c")  # must never raise
        assert got.manifest["n_docs"] == 1
    # superseded docs files stay for readers in flight; the sweeper collects them after the
    # grace, and exactly the live one remains
    live = reg.get("t1", "c").manifest["docs"]
    assert live in [p.name for p in (tmp_path / "t1" / "c").glob("docs-*.jsonl")]
    collect_superseded_docs(tmp_path, grace_s=0.0)
    assert [p.name for p in (tmp_path / "t1" / "c").glob("docs-*.jsonl")] == [live]


def test_readers_racing_a_writer_always_see_a_whole_collection(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    reg.register("t1", "c", _rows("seed"))
    errors: list[Exception] = []
    stop = threading.Event()

    def read() -> None:
        while not stop.is_set():
            try:
                reg.get("t1", "c")
            except Exception as e:  # pragma: no cover - the failure being tested for
                errors.append(e)

    readers = [threading.Thread(target=read) for _ in range(3)]
    for t in readers:
        t.start()
    for i in range(40):
        reg.register("t1", "c", _rows(f"v{i}"))
    stop.set()
    for t in readers:
        t.join()
    assert errors == []


# --------------------------------------------------------------------------- containment


def test_register_refuses_a_symlinked_tenant_directory(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    os.symlink(outside, root / "acme")
    with pytest.raises(ValueError, match="symlink|outside"):
        CollectionRegistry(root).register("acme", "wiki", ROWS)
    assert list(outside.iterdir()) == []


def test_register_refuses_a_symlinked_collection_directory(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path / "root")
    reg.register("tenant-b", "secret", ROWS)
    (tmp_path / "root" / "tenant-a").mkdir()
    os.symlink(tmp_path / "root" / "tenant-b" / "secret", tmp_path / "root" / "tenant-a" / "x")
    before = reg.get("tenant-b", "secret").manifest
    with pytest.raises(ValueError, match="symlink|outside"):
        reg.register("tenant-a", "x", [{"id": "evil", "text": "planted"}])
    assert reg.get("tenant-b", "secret").manifest == before


# --------------------------------------------------------------------------- get cost


def test_a_warm_get_does_not_reread_the_collection(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    first = reg.get("acme", "wiki")
    reads: list[Path] = []
    original = reg._read
    reg._read = lambda d: (reads.append(d), original(d))[1]  # type: ignore[method-assign]
    assert reg.get("acme", "wiki") is first
    assert reads == []
    reg.register("acme", "wiki", _rows("new"))  # a new manifest file: the fast path misses
    assert reg.get("acme", "wiki") is not first and len(reads) == 1


def test_concurrent_cold_gets_build_once(reg: CollectionRegistry) -> None:
    import time

    reg.register("acme", "wiki", ROWS)
    builds: list[int] = []
    original = reg._build

    def slow_build(*a: Any) -> Any:
        builds.append(1)
        time.sleep(0.2)
        return original(*a)

    reg._build = slow_build  # type: ignore[method-assign]
    out: list[Any] = []
    threads = [
        threading.Thread(target=lambda: out.append(reg.get("acme", "wiki"))) for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(builds) == 1 and len(out) == 8 and all(o is out[0] for o in out)


def test_the_cache_is_bounded_by_bytes(tmp_path: Path) -> None:
    rows = [{"id": "1", "text": "x " * 500}]  # ~1 KB of docs
    # the cache is accounted in estimated INDEX bytes (hosted.INDEX_BYTES_PER_DOC_BYTE)
    reg = CollectionRegistry(
        tmp_path, cache_size=16, cache_bytes=2500 * hosted_mod.INDEX_BYTES_PER_DOC_BYTE
    )
    for n in ("c1", "c2", "c3"):
        reg.register("acme", n, rows)
    first = reg.get("acme", "c1")
    reg.get("acme", "c2")
    reg.get("acme", "c3")  # three ~1 KB collections' indexes exceed the budget: c1 goes
    assert reg.get("acme", "c1") is not first


def test_a_collection_larger_than_the_cache_is_served_but_not_cached(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path, cache_bytes=100)
    reg.register("acme", "big", [{"id": "1", "text": "y " * 500}])
    a = reg.get("acme", "big")
    assert a.manifest["n_docs"] == 1
    assert reg.get("acme", "big") is not a


def test_register_enforces_the_collection_size_limit(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path, max_collection_bytes=1000)
    with pytest.raises(ValueError, match="exceeds"):
        reg.register("acme", "big", [{"id": "1", "text": "z " * 1000}])
    assert not (tmp_path / "acme" / "big" / "manifest.json").exists()


def test_hosted_source_declares_its_concurrency(reg: CollectionRegistry) -> None:
    reg.register("acme", "wiki", ROWS)
    assert HostedSource("hosted:wiki", reg.get("acme", "wiki")).max_concurrency == 8


def test_an_in_place_manifest_rewrite_misses_the_fast_path(
    reg: CollectionRegistry, tmp_path: Path
) -> None:
    reg.register("acme", "wiki", ROWS)
    reg.get("acme", "wiki")
    manifest = tmp_path / "acme" / "wiki" / "manifest.json"
    st = manifest.stat()
    with open(manifest, "r+b") as f:  # same inode, same size, mtime restored: only ctime moves
        data = f.read()
        f.seek(0)
        f.write(data)
    os.utime(manifest, ns=(st.st_atime_ns, st.st_mtime_ns))
    reads: list[Path] = []
    original = reg._read
    reg._read = lambda d: (reads.append(d), original(d))[1]  # type: ignore[method-assign]
    reg.get("acme", "wiki")
    assert len(reads) == 1


# --------------------------------------------------------------------------- superseded docs


def test_a_reader_survives_three_registers_between_its_manifest_and_its_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deterministic form of the reader/writer race: a register lands between the reader's
    manifest read and its docs open, three times running. When register deleted superseded
    docs files at once, the reader found its docs gone every time and gave up ("changed too
    often to be read"); now the docs file it was told about is still there."""
    reg = CollectionRegistry(tmp_path)
    reg.register("t1", "c", _rows("seed"))
    real_loads = json.loads
    injected = {"n": 0}
    busy: list[int] = []

    class Shim:
        @staticmethod
        def loads(raw: Any, *a: Any, **kw: Any) -> Any:
            out = real_loads(raw, *a, **kw)
            if isinstance(out, dict) and "docs" in out and injected["n"] < 3 and not busy:
                injected["n"] += 1
                busy.append(1)  # the register reads the manifest too: no re-entry
                try:
                    reg.register("t1", "c", _rows(f"v{injected['n']}"))
                finally:
                    busy.clear()
            return out

        dumps = staticmethod(json.dumps)

    monkeypatch.setattr(hosted_mod, "json", Shim)
    for _ in range(3):  # three cold reads (fresh registries), each raced by a register
        got = CollectionRegistry(tmp_path).get("t1", "c")
        assert got.manifest["n_docs"] == 1
    assert injected["n"] == 3


def test_superseded_docs_are_collected_only_after_the_grace(tmp_path: Path) -> None:
    import time as _time

    reg = CollectionRegistry(tmp_path)
    reg.register("t1", "c", _rows("old"))
    d = tmp_path / "t1" / "c"
    (old,) = d.glob("docs-*.jsonl")
    ancient = _time.time() - 10 * 86400
    os.utime(old, (ancient, ancient))  # written long ago ...
    reg.register("t1", "c", _rows("new"))  # ... and superseded just now
    live = reg.get("t1", "c").manifest["docs"]
    assert collect_superseded_docs(tmp_path, grace_s=600.0) == 0  # within the grace: kept
    assert old.exists()
    later = _time.time() + 601
    assert collect_superseded_docs(tmp_path, grace_s=600.0, now=later) == 1
    assert not old.exists() and (d / live).exists()
    assert collect_superseded_docs(tmp_path, grace_s=0.0, now=later) == 0  # never the live one


# --------------------------------------------------------------------------- memory and time


def _english_like(n_docs: int, seed: int = 0) -> list[dict]:
    import random

    rng = random.Random(seed)
    words = [
        "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2, 10)))
        for _ in range(5000)
    ]
    return [
        {
            "id": str(i),
            "title": " ".join(rng.choice(words) for _ in range(4)),
            "text": " ".join(rng.choice(words) for _ in range(rng.randint(80, 400))),
        }
        for i in range(n_docs)
    ]


def test_the_index_estimate_covers_the_measured_build_peak(tmp_path: Path) -> None:
    """INDEX_BYTES_PER_DOC_BYTE bounds what a build actually allocates (traced peak; the
    measured process RSS is ~13x docs bytes, allocator overhead included)."""
    import gc
    import tracemalloc

    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "c", _english_like(600))
    docs = next((tmp_path / "acme" / "c").glob("docs-*.jsonl")).stat().st_size
    gc.collect()
    tracemalloc.start()
    try:
        reg.get("acme", "c")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak <= hosted_mod.INDEX_BYTES_PER_DOC_BYTE * docs
    assert peak >= 3 * docs  # the estimate is not wildly loose either


def test_the_defaults_fit_one_largest_collection_in_the_cache() -> None:
    from pinq_service.settings import Settings

    s = Settings()
    assert s.hosted_cache_bytes == int(1.5 * 2**30)
    assert s.hosted_max_collection_bytes == 64 * 2**20
    assert (
        s.hosted_max_collection_bytes * hosted_mod.INDEX_BYTES_PER_DOC_BYTE <= s.hosted_cache_bytes
    )


def test_a_cold_build_is_bounded_by_the_caller_s_timeout_and_finishes_in_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "c", _rows("x"))
    release = threading.Event()
    real_build = reg._build

    def slow_build(*a: Any, **kw: Any) -> Any:
        release.wait(5)
        return real_build(*a, **kw)

    monkeypatch.setattr(reg, "_build", slow_build)
    t0 = time.monotonic()
    with pytest.raises(SourceError, match="loading"):
        reg.get("acme", "c", timeout_s=0.05)
    assert time.monotonic() - t0 < 1.0
    release.set()
    built = reg.get("acme", "c")  # the background build, not a second one
    assert reg.get("acme", "c", timeout_s=0.001) is built


def test_prewarm_builds_every_registered_collection_in_the_background(tmp_path: Path) -> None:
    writer = CollectionRegistry(tmp_path)
    writer.register("acme", "a", _rows("a"))
    writer.register("other", "b", _rows("b"))
    reg = CollectionRegistry(tmp_path)
    futures = reg.prewarm()
    assert len(futures) == 2
    for f in futures:
        f.result(5)
    assert reg.get("acme", "a", timeout_s=0.001).manifest["n_docs"] == 1
    assert reg.get("other", "b", timeout_s=0.001).manifest["n_docs"] == 1


def test_a_collection_slower_than_the_call_timeout_is_refused_unsent(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "c", _rows("q"))
    coll = reg.get("acme", "c")
    src = HostedSource("hosted:c", coll)
    call = ToolCall("hosted:c", "search", {"query": "doc", "k": 2})
    ok = src.call(call, timeout_s=5.0)
    assert not ok.is_error and coll.stats.last_s is not None  # measured
    coll.stats.last_s = 3.0  # say the last query took 3 s
    searched: list[str] = []
    real = coll.retriever.search
    coll.retriever.search = lambda q, k: searched.append(q) or real(q, k)  # type: ignore[method-assign]
    late = src.call(call, timeout_s=1.0)
    assert late.is_error and late.error == "timeout" and searched == []
    assert not src.call(call, timeout_s=5.0).is_error and searched == ["doc"]


class _FakeTime:
    """A controllable `time` for the hosted module: a stub search advances it."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def _timed_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, durations: list[float]):
    """A HostedSource whose searches take `durations` seconds (then 0.01 s) on a fake clock."""
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "c", _rows("q"))
    coll = reg.get("acme", "c")
    fake = _FakeTime()
    monkeypatch.setattr(hosted_mod, "time", fake)
    real = coll.retriever.search
    searched: list[str] = []

    def search(q: str, k: int) -> Any:
        searched.append(q)
        fake.now += durations.pop(0) if durations else 0.01
        return real(q, k)

    coll.retriever.search = search  # type: ignore[method-assign]
    return HostedSource("hosted:c", coll), coll, fake, searched


def test_one_slow_search_does_not_refuse_a_collection_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single search slower than the call timeout (a load spike) refuses calls for a while;
    then one call re-measures, and a fast re-measure restores the collection. Before the fix
    the refusal never lifted: a refused call is never measured, and the resolver never offers
    a timeout above `call_timeout_s`."""
    src, _, fake, searched = _timed_source(tmp_path, monkeypatch, [9.0])
    call = ToolCall("hosted:c", "search", {"query": "doc", "k": 2})
    assert not src.call(call, timeout_s=8.0).is_error  # nothing measured yet: it runs (9 s)
    refused = src.call(call, timeout_s=8.0)
    assert refused.is_error and refused.error == "timeout" and searched == ["doc"]
    fake.now += hosted_mod.REMEASURE_AFTER_S - 0.5
    assert src.call(call, timeout_s=8.0).error == "timeout" and len(searched) == 1  # still fresh
    fake.now += 1.0
    again = src.call(call, timeout_s=8.0)
    assert not again.is_error and len(searched) == 2  # re-measured, fast now
    assert not src.call(call, timeout_s=8.0).is_error and len(searched) == 3  # served again


def test_only_one_call_re_measures_a_slow_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """While one call re-measures a slow collection, any other call is refused unsent, and a
    re-measure that is still slow keeps the collection refused for another window."""
    src, coll, fake, searched = _timed_source(tmp_path, monkeypatch, [9.0])
    call = ToolCall("hosted:c", "search", {"query": "doc", "k": 2})
    src.call(call, timeout_s=8.0)  # 9 s: now slow
    fake.now += hosted_mod.REMEASURE_AFTER_S + 0.1
    timed = coll.retriever.search
    during: list[Any] = []

    def probe(q: str, k: int) -> Any:
        during.append(src.call(call, timeout_s=8.0))  # a concurrent call meanwhile
        fake.now += 9.0  # still slow
        return timed(q, k)

    coll.retriever.search = probe  # type: ignore[method-assign]
    assert not src.call(call, timeout_s=8.0).is_error  # the re-measure ran and answers
    assert len(during) == 1 and during[0].error == "timeout"  # the other call was refused
    assert src.call(call, timeout_s=8.0).error == "timeout"  # slow again: refused anew
    assert len(during) == 1 and searched == ["doc", "doc"]
