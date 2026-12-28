"""The applicability index in hosted collections (opt-in per collection, recorded in its
manifest), alone and with hybrid: published whole or not at all, verified on load, never paid for
twice, collected and deleted with the collection. What a collection without it is, is pinned in
test_applies_off.py."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from tests.seek._applies_fakes import FakeModel, entry, reply

from pinq_service.applicability import (
    ApplicabilityBuilder,
    ApplicabilityError,
    from_bytes,
    identity_of,
)
from pinq_service.driver import DefaultSourceFactory
from pinq_service.models import HostedSourceSpec
from pinq_service.retrieval.embedder import EmbeddingError, HashingEmbedder
from pinq_service.retrieval.hybrid import HybridRetriever
from pinq_service.settings import Settings
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.hosted import (
    INDEX_BYTES_PER_DOC_BYTE,
    JOURNAL_KEEP_S,
    CollectionRegistry,
    HostedSource,
    collect_superseded_docs,
)

ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France.", "uri": "https://x/1"},
    {"id": "d2", "title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"id": "d3", "title": "Rome", "text": "Rome is the capital of Italy, on the Tiber."},
    {"id": "d4", "title": "Rivers", "text": "The Seine flows through Paris; the Spree, Berlin."},
    {"id": "d5", "title": "Hills", "text": "Rome has seven of them."},
]
FIVE = {"name", "n_docs", "sha256", "created_at", "docs"}
ID = identity_of("m", "low")


def _reg(root: Path) -> CollectionRegistry:
    return CollectionRegistry(root, unit_chars=1200, embedders=lambda identity: HashingEmbedder(64))


def _builder(fake: Any, model: str = "m") -> ApplicabilityBuilder:
    return ApplicabilityBuilder(fake, model=model, nonce_secret="s", concurrency=1)


def _publish(root: Path, fake: Any = None, rows: Any = ROWS, **kw: Any) -> dict:
    model = kw.pop("model", "m")
    return _reg(root).register(
        "acme", "wiki", rows, applies=_builder(fake or FakeModel(), model), **kw
    )


def _digest(identity: str) -> str:
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def _search(coll: Any, query: str, **args: Any) -> list[str]:
    src = HostedSource("hosted:wiki", coll)
    r = src.call(ToolCall(src.name, "search", {"query": query, **args}), timeout_s=5.0)
    assert not r.is_error, r.error
    return [i.doc_id or "" for i in r.items]


def _files(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "acme" / "wiki").iterdir())


# ------------------------------------------------------------------------- published


def test_register_writes_a_file_the_manifest_describes(tmp_path: Path) -> None:
    m = _publish(tmp_path)
    sha = m["sha256"]
    d = tmp_path / "acme" / "wiki"
    artifact = f"applies-{sha}-{_digest(ID)}.jsonl"
    blob = (d / artifact).read_bytes()
    assert m["applies"] == {
        "identity": ID,
        "artifact": artifact,
        "artifact_bytes": len(blob),
        "artifact_sha256": hashlib.sha256(blob).hexdigest(),
        "passages": 5,
    }
    assert set(m) == FIVE | {"applies"}
    assert json.loads((d / "manifest.json").read_text()) == m
    assert _files(tmp_path) == [".lock", artifact, m["docs"], "manifest.json"]  # no journal
    units = _reg(tmp_path).get("acme", "wiki").retriever._units  # type: ignore[union-attr]
    assert len(from_bytes(blob, units=units, identity=ID)) == 5


def test_the_loaded_collection_searches_by_situation(tmp_path: Path) -> None:
    _publish(tmp_path)
    coll = _reg(tmp_path).get("acme", "wiki")
    assert _search(coll, "hills question", applies_to=True, k=1) == ["d5"]
    assert _search(coll, "matters", applies_to=True) and _search(coll, "matters") == []
    (spec,) = HostedSource("hosted:wiki", coll).open()
    assert spec.applies and spec.description == (
        "Keyword (BM25) search over the collection 'wiki'."
    )


def test_identity_cache_key_and_cost_name_the_file(tmp_path: Path) -> None:
    m = _publish(tmp_path)
    a = m["applies"]
    reg = _reg(tmp_path)
    coll = reg.get("acme", "wiki")
    assert coll.identity == (
        f"hosted:acme/wiki@{m['sha256']}+applies:{_digest(ID)}:{a['artifact_sha256'][:16]}"
    )
    version = f"{m['sha256']}+{a['artifact']}@{a['artifact_sha256']}"
    assert list(reg._cache) == [("acme", "wiki", version)]
    docs_bytes = (tmp_path / "acme" / "wiki" / m["docs"]).stat().st_size
    assert reg._cached_bytes == INDEX_BYTES_PER_DOC_BYTE * (docs_bytes + a["artifact_bytes"])
    built = DefaultSourceFactory(
        Settings(collections_dir=tmp_path), registry=reg, egress=None, mcp_slots=None
    ).build(
        HostedSourceSpec(type="hosted", collection="wiki"),
        name="hosted:wiki",
        tenant=type("T", (), {"id": "acme"})(),
        open_timeout_s=5,
    )
    assert built.identity == coll.identity


def test_it_combines_with_hybrid(tmp_path: Path) -> None:
    emb = HashingEmbedder(64)
    m = _publish(tmp_path, embedder=emb)
    r, a = m["retrieval"], m["applies"]
    v = a["dense"]  # its own vectors (test_applies_by_meaning.py)
    assert set(m) == FIVE | {"retrieval", "applies"}
    reg = _reg(tmp_path)
    coll = reg.get("acme", "wiki")
    assert isinstance(coll.retriever, HybridRetriever)
    assert coll.identity == (
        f"hosted:acme/wiki@{m['sha256']}+hybrid:{_digest(emb.identity())}"
        f":{r['artifact_sha256'][:16]}:rrf_k=60:depth=100"
        f"+applies:{_digest(ID)}:{a['artifact_sha256'][:16]}"
        f":dense:{v['artifact_sha256'][:16]}"
    )
    assert list(reg._cache)[0][2] == (
        f"{m['sha256']}+{r['artifact']}@{r['artifact_sha256']}"
        f"+{a['artifact']}@{a['artifact_sha256']}+{v['artifact']}@{v['artifact_sha256']}"
    )
    docs_bytes = (tmp_path / "acme" / "wiki" / m["docs"]).stat().st_size
    assert reg._cached_bytes == (
        INDEX_BYTES_PER_DOC_BYTE * (docs_bytes + a["artifact_bytes"])
        + r["artifact_bytes"]
        + v["artifact_bytes"]
    )
    alone = _reg(tmp_path / "h").register("acme", "wiki", ROWS, embedder=emb)
    assert alone["retrieval"] == r  # the dense file does not depend on it
    for q in ("capital of France", "river through Berlin"):
        want = _search(_reg(tmp_path / "h").get("acme", "wiki"), q)
        assert _search(coll, q) == want == _search(coll, q, applies_to=False)
    (spec,) = HostedSource("hosted:wiki", coll).open()
    assert spec.applies and spec.description.startswith("Hybrid")


def test_the_plain_search_is_untouched_by_the_index(tmp_path: Path) -> None:
    _publish(tmp_path / "a")
    _reg(tmp_path / "p").register("acme", "wiki", ROWS)
    with_it, without = (_reg(tmp_path / x).get("acme", "wiki") for x in "ap")
    for q in ("capital of France", "Tiber", "question", "deal with matters"):
        assert with_it.retriever.search(q, 5) == without.retriever.search(q, 5)


# ------------------------------------------------------------------------ paid for once


def test_unchanged_docs_ask_nothing_and_rewrite_nothing(tmp_path: Path) -> None:
    first = _publish(tmp_path)
    path = tmp_path / "acme" / "wiki" / first["applies"]["artifact"]
    ino = path.stat().st_ino
    again = FakeModel()
    assert _publish(tmp_path, again)["applies"] == first["applies"]
    assert again.calls == 0 and path.stat().st_ino == ino


def test_only_new_and_changed_passages_are_asked(tmp_path: Path) -> None:
    _publish(tmp_path)
    rows = [
        {**ROWS[0], "id": "moved.txt", "uri": "https://x/9"},  # same passage, another place
        ROWS[1],
        {**ROWS[2], "text": "Rome was the capital of an empire."},
        {"id": "d9", "title": "Oslo", "text": "Oslo is by a fjord."},
        ROWS[4],
    ]
    fake = FakeModel()
    m = _publish(tmp_path, fake, rows)
    assert sorted(b.split("\n")[0] for b in fake.bodies) == ["Oslo", "Rome"]
    coll = _reg(tmp_path).get("acme", "wiki")
    assert _search(coll, "paris question", applies_to=True, k=1) == ["moved.txt"]
    assert m["applies"]["passages"] == 5


def test_another_model_is_another_index(tmp_path: Path) -> None:
    a = _publish(tmp_path)
    fake = FakeModel()
    b = _publish(tmp_path, fake, model="other")
    assert len(fake.bodies) == 5 and a["applies"]["artifact"] != b["applies"]["artifact"]


def test_a_failed_build_publishes_nothing_and_the_next_asks_only_for_the_rest(
    tmp_path: Path,
) -> None:
    old = _reg(tmp_path).register("acme", "wiki", ROWS[:2])

    def script(p: dict[int, str], i: int) -> str:
        return reply([entry(n, b) for n, b in p.items() if "Hills" not in b])

    with pytest.raises(ApplicabilityError, match="d5: the reply left it out"):
        _publish(tmp_path, FakeModel(script))
    assert _reg(tmp_path).manifest("acme", "wiki") == old
    assert not [f for f in _files(tmp_path) if f.startswith("docs-") and f != old["docs"]]
    again = FakeModel()
    m = _publish(tmp_path, again)
    assert again.bodies == ["Hills\nRome has seven of them."]
    assert m["applies"]["passages"] == 5
    assert not [f for f in _files(tmp_path) if f.endswith(".partial")]


def test_an_embedder_that_fails_afterwards_does_not_lose_the_replies(tmp_path: Path) -> None:
    class Broken(HashingEmbedder):
        def embed_documents(self, texts: Any) -> Any:
            raise EmbeddingError("down")

    with pytest.raises(EmbeddingError):
        _publish(tmp_path, embedder=Broken(64))
    assert _reg(tmp_path).manifest("acme", "wiki") is None
    again = FakeModel()
    _publish(tmp_path, again, embedder=HashingEmbedder(64))
    assert again.calls == 0


def test_a_damaged_published_file_is_built_again(tmp_path: Path) -> None:
    m = _publish(tmp_path)
    path = tmp_path / "acme" / "wiki" / m["applies"]["artifact"]
    path.write_bytes(path.read_bytes()[:-9])
    fake = FakeModel()
    assert _publish(tmp_path, fake)["applies"] == m["applies"]
    assert len(fake.bodies) == 5
    _reg(tmp_path).get("acme", "wiki")


def test_the_plan_counts_without_writing_or_asking(tmp_path: Path) -> None:
    reg = _reg(tmp_path)
    assert reg.applies_plan("acme", "wiki", ROWS, ID) == (5, 5)
    assert not (tmp_path / "acme").exists()
    _publish(tmp_path)
    before = {f: (tmp_path / "acme" / "wiki" / f).stat().st_mtime_ns for f in _files(tmp_path)}
    assert reg.applies_plan("acme", "wiki", ROWS, ID) == (5, 0)
    changed = [*ROWS[:4], {**ROWS[4], "text": "other"}]
    assert reg.applies_plan("acme", "wiki", changed, ID) == (5, 1)
    assert reg.applies_plan("acme", "wiki", ROWS, identity_of("n", "low")) == (5, 5)
    after = {f: (tmp_path / "acme" / "wiki" / f).stat().st_mtime_ns for f in _files(tmp_path)}
    assert after == before


# ------------------------------------------------------------------------ on load


@pytest.mark.parametrize("damage", ["flip", "truncate", "swap"])
def test_a_file_that_does_not_match_the_manifest_is_refused(tmp_path: Path, damage: str) -> None:
    m = _publish(tmp_path)
    path = tmp_path / "acme" / "wiki" / m["applies"]["artifact"]
    blob = bytearray(path.read_bytes())
    if damage == "flip":
        blob[len(blob) // 2] ^= 0x01
    elif damage == "truncate":
        blob = blob[:-9]
    else:  # a whole file, of other expansions
        other = _publish(
            tmp_path / "o",
            FakeModel(lambda p, i: reply([entry(n, "zulu") for n in p])),
        )
        blob = bytearray(
            (tmp_path / "o" / "acme" / "wiki" / other["applies"]["artifact"]).read_bytes()
        )
    path.write_bytes(bytes(blob))
    with pytest.raises(SourceError, match="applicability file does not match the manifest"):
        _reg(tmp_path).get("acme", "wiki")


@pytest.mark.parametrize(
    "change",
    [
        {"artifact": "../../x"},
        {"artifact": "applies-0.jsonl"},
        {"artifact_bytes": "1"},
        {"artifact_sha256": "x"},
        {"identity": 3},
        {"passages": None},
        {"extra": 1},
    ],
)
def test_a_malformed_option_is_refused(tmp_path: Path, change: dict[str, Any]) -> None:
    _publish(tmp_path)
    path = tmp_path / "acme" / "wiki" / "manifest.json"
    m = json.loads(path.read_text())
    m["applies"].update(change)
    path.write_text(json.dumps(m))
    with pytest.raises(SourceError, match="malformed applies option"):
        _reg(tmp_path).get("acme", "wiki")


# ------------------------------------------------------------------ GC, delete, off again


def test_off_again_drops_the_option_and_the_file_is_collected_after_the_grace(
    tmp_path: Path,
) -> None:
    m = _publish(tmp_path)
    old = tmp_path / "acme" / "wiki" / m["applies"]["artifact"]
    ancient = time.time() - 10 * 86400
    os.utime(old, (ancient, ancient))
    plain = _reg(tmp_path).register("acme", "wiki", ROWS)
    assert set(plain) == FIVE
    assert _reg(tmp_path).get("acme", "wiki").applies is None
    assert collect_superseded_docs(tmp_path, grace_s=600.0) == 0 and old.exists()
    later = time.time() + 601
    assert collect_superseded_docs(tmp_path, grace_s=600.0, now=later) == 1 and not old.exists()
    live = _publish(tmp_path)["applies"]["artifact"]
    assert collect_superseded_docs(tmp_path, grace_s=0.0, now=later + 10) == 0
    assert (old.parent / live).exists()


def test_an_abandoned_journal_is_kept_for_a_week_then_collected(tmp_path: Path) -> None:
    """It holds what a stopped build paid for, and also words about documents that may be gone."""
    with pytest.raises(ApplicabilityError):
        _publish(tmp_path, FakeModel(lambda p, i: ConnectionError("x") if i else reply(
            [entry(n, b) for n, b in p.items()])))  # fmt: skip
    (journal,) = [f for f in _files(tmp_path) if f.endswith(".partial")]
    now = time.time()
    assert collect_superseded_docs(tmp_path, grace_s=0.0, now=now + JOURNAL_KEEP_S - 60) == 0
    assert journal in _files(tmp_path)
    assert collect_superseded_docs(tmp_path, grace_s=0.0, now=now + JOURNAL_KEEP_S + 60) == 1
    assert journal not in _files(tmp_path)


def test_delete_removes_the_file_and_a_journal(tmp_path: Path) -> None:
    reg = _reg(tmp_path)
    m = _publish(tmp_path)
    with pytest.raises(ApplicabilityError):
        _publish(tmp_path, FakeModel(lambda p, i: "no"), model="other")
    plan = reg.delete_plan("acme", "wiki")
    assert m["applies"]["artifact"] in plan and any(f.endswith(".partial") for f in plan)
    reg.delete("acme", "wiki")
    assert _files(tmp_path) == [".lock"]


def test_one_build_at_a_time(tmp_path: Path) -> None:
    def second(i: int) -> None:
        with pytest.raises(ApplicabilityError, match="another build"):
            _publish(tmp_path)

    _publish(tmp_path, FakeModel(on_call=second))
