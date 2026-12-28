"""Hybrid retrieval in hosted collections (opt-in per collection, recorded in its manifest).

Without the option a collection is exactly what it was: the same manifest keys, files, cache
key, cost, identity string and BM25 search. With it, `register(..., embedder=)` writes a dense
index file next to the docs, recorded in the manifest with its size and sha256 so that loading
verifies it and never rebuilds it; loading builds a `HybridRetriever`, and an embedder that
cannot be constructed is a source problem, never a silent BM25."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pinq_service.bm25 import BM25PostingsRetriever
from pinq_service.driver import DefaultSourceFactory
from pinq_service.models import HostedSourceSpec
from pinq_service.retrieval.dense import DenseIndex
from pinq_service.retrieval.embedder import EmbeddingError, HashingEmbedder
from pinq_service.retrieval.hybrid import HybridRetriever, document_text
from pinq_service.settings import Settings
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.hosted import (
    INDEX_BYTES_PER_DOC_BYTE,
    CollectionRegistry,
    HostedSource,
    collect_superseded_docs,
)

ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France.", "uri": "https://x/1"},
    {"id": "d2", "title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"id": "d3", "title": "Rome", "text": "Rome is the capital of Italy, on the Tiber."},
    {"id": "d4", "title": "Rivers", "text": "The Seine flows through Paris; the Spree, Berlin."},
]
FIVE = {"name", "n_docs", "sha256", "created_at", "docs"}


class Counting(HashingEmbedder):
    """The hashing fake, counting the documents it embeds."""

    def __init__(self, dim: int = 64) -> None:
        super().__init__(dim)
        self.documents = 0

    def embed_documents(self, texts: Any) -> np.ndarray:
        self.documents += len(texts)
        return super().embed_documents(texts)


def _reg(root: Path, **kw: Any) -> CollectionRegistry:
    kw.setdefault("embedders", lambda identity: HashingEmbedder(64))
    return CollectionRegistry(root, unit_chars=1200, **kw)


def _search(src: HostedSource, query: str, k: int = 3) -> list[str]:
    result = src.call(ToolCall(src.name, "search", {"query": query, "k": k}), timeout_s=5.0)
    assert not result.is_error, result.error
    return [i.doc_id for i in result.items]


def _digest(identity: str) -> str:
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


# --------------------------------------------------------------------------- without the option


def test_a_collection_without_the_option_is_exactly_todays(tmp_path: Path) -> None:
    reg = _reg(tmp_path)
    manifest = reg.register("acme", "wiki", ROWS)
    sha = manifest["sha256"]
    d = tmp_path / "acme" / "wiki"
    assert set(manifest) == FIVE
    assert sorted(p.name for p in d.iterdir()) == [".lock", f"docs-{sha}.jsonl", "manifest.json"]
    coll = reg.get("acme", "wiki")
    assert type(coll.retriever) is BM25PostingsRetriever
    assert coll.identity == f"hosted:acme/wiki@{sha}"  # the string the driver always built
    assert list(reg._cache) == [("acme", "wiki", sha)]
    docs_bytes = (d / f"docs-{sha}.jsonl").stat().st_size
    assert reg._cached_bytes == INDEX_BYTES_PER_DOC_BYTE * docs_bytes
    src = HostedSource("hosted:wiki", coll)
    (spec,) = src.open()
    assert spec.description == "Keyword (BM25) search over the collection 'wiki'."
    ref = BM25PostingsRetriever(
        coll.retriever._units, corpus_id="hosted/acme/wiki", corpus_hash=sha
    )
    assert _search(src, "capital of France") == [
        u.doc_id for u in ref.search("capital of France", 3)
    ]
    built = DefaultSourceFactory(
        Settings(collections_dir=tmp_path), registry=reg, egress=None, mcp_slots=None
    ).build(
        HostedSourceSpec(type="hosted", collection="wiki"),
        name="hosted:wiki",
        tenant=type("T", (), {"id": "acme"})(),
        open_timeout_s=5,
    )
    assert built.identity == f"hosted:acme/wiki@{sha}"


# --------------------------------------------------------------------------- with the option


def test_register_with_an_embedder_writes_a_self_verifying_dense_file(tmp_path: Path) -> None:
    emb = HashingEmbedder(64)
    reg = _reg(tmp_path)
    manifest = reg.register("acme", "wiki", ROWS, embedder=emb)
    sha = manifest["sha256"]
    d = tmp_path / "acme" / "wiki"
    artifact = f"emb-{sha}-{_digest(emb.identity())}.f32"
    blob = (d / artifact).read_bytes()
    assert manifest["retrieval"] == {
        "mode": "hybrid",
        "embedder": emb.identity(),
        "artifact": artifact,
        "artifact_bytes": len(blob),
        "artifact_sha256": hashlib.sha256(blob).hexdigest(),
        "rrf_k": 60,
        "depth": 100,
    }
    assert json.loads((d / "manifest.json").read_text()) == manifest
    assert set(manifest) == FIVE | {"retrieval"}  # the docs sha256 is the docs' alone
    assert manifest["sha256"] == _reg(tmp_path / "plain").register("acme", "wiki", ROWS)["sha256"]
    units = reg.get("acme", "wiki").retriever.bm25._units
    loaded = DenseIndex.from_bytes(blob, expect_units=units, expect_embedder_id=emb.identity())
    want = emb.embed_documents([document_text(u) for u in units])
    assert loaded.vectors.tobytes() == want.tobytes()


def test_a_hybrid_collection_searches_with_the_hybrid_retriever(tmp_path: Path) -> None:
    emb = HashingEmbedder(64)
    reg = _reg(tmp_path)
    sha = reg.register("acme", "wiki", ROWS, embedder=emb)["sha256"]
    coll = reg.get("acme", "wiki")
    assert isinstance(coll.retriever, HybridRetriever)
    units = coll.retriever.bm25._units
    bm25 = BM25PostingsRetriever(units, corpus_id="hosted/acme/wiki", corpus_hash=sha)
    dense = DenseIndex(
        units, emb.embed_documents([document_text(u) for u in units]), emb.identity()
    )
    by_hand = HybridRetriever(bm25, dense, emb, depth=100, rrf_k=60)
    src = HostedSource("hosted:wiki", coll)
    for q in ("capital of France", "river through Berlin", "Tiber"):
        assert coll.retriever.search(q, 3) == by_hand.search(q, 3)
        assert _search(src, q) == [u.doc_id for u in by_hand.search(q, 3)]
    (spec,) = src.open()
    assert spec.description == "Hybrid (BM25 and dense, fused) search over the collection 'wiki'."


def test_identity_cache_key_and_cost_carry_the_dense_file_only_when_hybrid(tmp_path: Path) -> None:
    emb = HashingEmbedder(64)
    reg = _reg(tmp_path)
    m = reg.register("acme", "wiki", ROWS, embedder=emb)
    r = m["retrieval"]
    coll = reg.get("acme", "wiki")
    assert coll.identity == (
        f"hosted:acme/wiki@{m['sha256']}+hybrid:{_digest(emb.identity())}"
        f":{r['artifact_sha256'][:16]}:rrf_k=60:depth=100"
    )
    assert list(reg._cache) == [
        ("acme", "wiki", f"{m['sha256']}+{r['artifact']}@{r['artifact_sha256']}")
    ]
    docs_bytes = (tmp_path / "acme" / "wiki" / m["docs"]).stat().st_size
    assert reg._cached_bytes == INDEX_BYTES_PER_DOC_BYTE * docs_bytes + r["artifact_bytes"]
    built = DefaultSourceFactory(
        Settings(collections_dir=tmp_path), registry=reg, egress=None, mcp_slots=None
    ).build(
        HostedSourceSpec(type="hosted", collection="wiki"),
        name="hosted:wiki",
        tenant=type("T", (), {"id": "acme"})(),
        open_timeout_s=5,
    )
    assert built.identity == coll.identity


@pytest.mark.parametrize("damage", ["flip", "truncate", "remove-and-replace"])
def test_a_dense_file_that_does_not_match_the_manifest_is_refused(
    tmp_path: Path, damage: str
) -> None:
    reg = _reg(tmp_path)
    m = reg.register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
    path = tmp_path / "acme" / "wiki" / m["retrieval"]["artifact"]
    blob = bytearray(path.read_bytes())
    if damage == "flip":
        blob[len(blob) // 2] ^= 0x01
    elif damage == "truncate":
        blob = blob[:-9]
    else:  # a valid index of other vectors: the manifest's sha256 still tells them apart
        other = _reg(tmp_path / "o").register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
        blob = bytearray(
            (tmp_path / "o" / "acme" / "wiki" / other["retrieval"]["artifact"]).read_bytes()
        )
        blob[-40] ^= 0x01
    path.write_bytes(bytes(blob))
    with pytest.raises(SourceError, match="dense index file does not match the manifest"):
        _reg(tmp_path).get("acme", "wiki")


@pytest.mark.parametrize(
    "error", [EmbeddingError("no model"), ImportError('install the optional "hybrid" extra')]
)
def test_an_embedder_that_cannot_be_constructed_is_a_source_problem(
    tmp_path: Path, error: Exception
) -> None:
    _reg(tmp_path).register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))

    def refuse(identity: str) -> Any:
        raise error

    with pytest.raises(SourceError, match="its embedder cannot be constructed"):
        _reg(tmp_path, embedders=refuse).get("acme", "wiki")


def test_why_an_embedder_cannot_be_constructed_is_for_the_log_and_not_the_caller(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The caller's 422 named a path of the server."""
    _reg(tmp_path).register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))

    def refuse(identity: str) -> Any:
        raise PermissionError(13, "Permission denied", "/var/lib/pinq-seek/models/tmp")

    with pytest.raises(SourceError) as raised, caplog.at_level("WARNING"):
        _reg(tmp_path, embedders=refuse).get("acme", "wiki")
    assert str(raised.value).endswith("its embedder cannot be constructed (PermissionError)")
    assert "/var/lib/pinq-seek/models/tmp" in caplog.text


def test_an_embedder_of_another_identity_is_refused(tmp_path: Path) -> None:
    _reg(tmp_path).register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
    with pytest.raises(SourceError, match="its embedder cannot be constructed"):
        _reg(tmp_path, embedders=lambda identity: HashingEmbedder(32)).get("acme", "wiki")


def test_an_embedder_failure_at_query_time_is_a_failed_search(tmp_path: Path) -> None:
    class Broken(HashingEmbedder):
        def embed_query(self, text: str) -> np.ndarray:
            raise EmbeddingError("provider down")

    _reg(tmp_path).register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
    coll = _reg(tmp_path, embedders=lambda identity: Broken(64)).get("acme", "wiki")
    src = HostedSource("hosted:wiki", coll)
    result = src.call(ToolCall(src.name, "search", {"query": "Paris"}), timeout_s=5.0)
    assert result.is_error and result.error == "search failed: EmbeddingError"
    assert not result.items


def test_unchanged_docs_with_the_same_embedder_reuse_the_dense_file(tmp_path: Path) -> None:
    emb = Counting()
    reg = _reg(tmp_path)
    first = reg.register("acme", "wiki", ROWS, embedder=emb)
    embedded = emb.documents
    assert embedded > 0
    again = reg.register("acme", "wiki", [dict(r) for r in ROWS], embedder=emb)
    assert emb.documents == embedded  # nothing embedded again
    assert again["retrieval"] == first["retrieval"]


def test_back_to_bm25_drops_the_option_and_the_old_file_is_collected_after_the_grace(
    tmp_path: Path,
) -> None:
    reg = _reg(tmp_path)
    m = reg.register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
    d = tmp_path / "acme" / "wiki"
    old = d / m["retrieval"]["artifact"]
    ancient = time.time() - 10 * 86400
    os.utime(old, (ancient, ancient))  # written long ago ...
    plain = reg.register("acme", "wiki", ROWS)  # ... and superseded just now
    assert set(plain) == FIVE
    assert type(reg.get("acme", "wiki").retriever) is BM25PostingsRetriever
    assert collect_superseded_docs(tmp_path, grace_s=600.0) == 0  # within the grace: kept
    assert old.exists()
    later = time.time() + 601
    assert collect_superseded_docs(tmp_path, grace_s=600.0, now=later) == 1
    assert not old.exists()
    # the live dense file is never collected
    live = reg.register("acme", "wiki", ROWS, embedder=HashingEmbedder(32))["retrieval"]
    assert collect_superseded_docs(tmp_path, grace_s=0.0, now=later + 10) == 0
    assert (d / live["artifact"]).exists()


def test_delete_removes_the_dense_file(tmp_path: Path) -> None:
    reg = _reg(tmp_path)
    m = reg.register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
    artifact = m["retrieval"]["artifact"]
    assert artifact in reg.delete_plan("acme", "wiki")
    assert artifact in reg.delete("acme", "wiki")
    assert sorted(p.name for p in (tmp_path / "acme" / "wiki").iterdir()) == [".lock"]


def test_a_malformed_retrieval_option_is_refused(tmp_path: Path) -> None:
    reg = _reg(tmp_path)
    reg.register("acme", "wiki", ROWS, embedder=HashingEmbedder(64))
    path = tmp_path / "acme" / "wiki" / "manifest.json"
    m = json.loads(path.read_text())
    m["retrieval"]["mode"] = "dense"
    path.write_text(json.dumps(m))
    with pytest.raises(SourceError, match="malformed retrieval option"):
        _reg(tmp_path).get("acme", "wiki")
