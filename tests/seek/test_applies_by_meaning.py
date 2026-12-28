"""The applicability index of a HYBRID collection is ranked by meaning too.

A rule's phrases say "you hold a listed building"; the person says "my old mill". Words alone do
not connect them, so when the collection has an embedder its expansions are embedded as well and
the situation is searched as the text is: BM25 and dense, fused. Without an embedder nothing here
runs (test_applies_hosted.py, test_applies_off.py)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from tests.seek._applies_fakes import FakeModel, entry, reply

from pinq_service.applicability import ApplicabilityBuilder, identity_of
from pinq_service.retrieval.embedder import EmbeddingError, HashingEmbedder
from pinq_service.retrieval.hybrid import HybridRetriever
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.hosted import (
    INDEX_BYTES_PER_DOC_BYTE,
    CollectionRegistry,
    HostedSource,
    collect_superseded_docs,
)

ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France."},
    {"id": "d2", "title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"id": "d3", "title": "Rome", "text": "Rome is the capital of Italy, on the Tiber."},
    {"id": "d5", "title": "Hills", "text": "Rome has seven of them."},
]
ID = identity_of("m", "low")
MEANT = {"slopes": "hills", "steep": "hills"}  # what this embedder knows and BM25 does not


class Meaning(HashingEmbedder):
    """The hashing fake with synonyms. Counts and keeps the documents it embeds."""

    def __init__(self) -> None:
        super().__init__(64)
        self.documents: list[str] = []

    def _one(self, text: str) -> Any:
        return super()._one(" ".join(MEANT.get(w, w) for w in text.lower().split()))

    def embed_documents(self, texts: Any) -> Any:
        self.documents += list(texts)
        return super().embed_documents(texts)


def _reg(root: Path) -> CollectionRegistry:
    return CollectionRegistry(root, unit_chars=1200, embedders=lambda identity: Meaning())


def _publish(root: Path, embedder: Any = None, *, fake: Any = None, rows: Any = ROWS) -> dict:
    builder = ApplicabilityBuilder(fake or FakeModel(), model="m", nonce_secret="s", concurrency=1)
    return _reg(root).register("acme", "wiki", rows, applies=builder, embedder=embedder)


def _search(coll: Any, query: str, **args: Any) -> list[str]:
    src = HostedSource("hosted:wiki", coll)
    r = src.call(ToolCall(src.name, "search", {"query": query, **args}), timeout_s=5.0)
    assert not r.is_error, r.error
    return [i.doc_id or "" for i in r.items]


def _digest(identity: str) -> str:
    return hashlib.sha256(identity.encode()).hexdigest()[:16]


def _dir(root: Path) -> Path:
    return root / "acme" / "wiki"


def test_a_situation_in_other_words_finds_the_passage(tmp_path: Path) -> None:
    _publish(tmp_path / "words")
    _publish(tmp_path / "both", Meaning())
    words, both = (_reg(tmp_path / x).get("acme", "wiki") for x in ("words", "both"))
    assert _search(words, "steep slopes", applies_to=True) == []
    assert _search(both, "steep slopes", applies_to=True, k=1) == ["d5"]
    # what comes back is the passage: its own text and title, not the phrases
    src = HostedSource("hosted:wiki", both)
    call = ToolCall(src.name, "search", {"query": "steep slopes", "k": 1, "applies_to": True})
    (item,) = src.call(call, timeout_s=5.0).items
    assert (item.title, item.text) == ("Hills", "Rome has seven of them.")


def test_the_phrases_are_embedded_with_the_title_after_the_text(tmp_path: Path) -> None:
    emb = Meaning()
    _publish(tmp_path, emb)
    assert len(emb.documents) == 8
    assert emb.documents[:4] == [f"{r['title']} {r['text']}" for r in ROWS]
    assert emb.documents[7].startswith("Hills you deal with hills matters")


def test_the_manifest_describes_the_file(tmp_path: Path) -> None:
    emb = Meaning()
    m = _publish(tmp_path, emb)
    dense = m["applies"]["dense"]
    blob = (_dir(tmp_path) / dense["artifact"]).read_bytes()
    assert dense == {
        "embedder": emb.identity(),
        "artifact": dense["artifact"],
        "artifact_bytes": len(blob),
        "artifact_sha256": hashlib.sha256(blob).hexdigest(),
    }
    assert dense["artifact"] != m["retrieval"]["artifact"]
    assert dense["artifact"].endswith(f"-{_digest(emb.identity())}.f32")
    assert "dense" not in _publish(tmp_path / "w")["applies"]


def test_identity_cache_key_and_memory_name_it(tmp_path: Path) -> None:
    m = _publish(tmp_path, Meaning())
    a, dense = m["applies"], m["applies"]["dense"]
    reg = _reg(tmp_path)
    coll = reg.get("acme", "wiki")
    assert coll.identity.endswith(
        f"+applies:{_digest(ID)}:{a['artifact_sha256'][:16]}:dense:{dense['artifact_sha256'][:16]}"
    )
    assert list(reg._cache)[0][2].endswith(f"+{dense['artifact']}@{dense['artifact_sha256']}")
    docs = (_dir(tmp_path) / m["docs"]).stat().st_size
    assert reg._cached_bytes == (
        INDEX_BYTES_PER_DOC_BYTE * (docs + a["artifact_bytes"])
        + m["retrieval"]["artifact_bytes"]
        + dense["artifact_bytes"]
    )


def test_unchanged_docs_embed_nothing_and_rewrite_nothing(tmp_path: Path) -> None:
    first = _publish(tmp_path, Meaning())
    path = _dir(tmp_path) / first["applies"]["dense"]["artifact"]
    ino = path.stat().st_ino
    again = Meaning()
    assert _publish(tmp_path, again)["applies"] == first["applies"]
    assert again.documents == [] and path.stat().st_ino == ino


def test_other_phrases_are_another_file(tmp_path: Path) -> None:
    """The same documents under the same model can get other phrases (a damaged file is written
    again): the vectors of the first are not the second's, and a reader keeps the file it knows."""
    first = _publish(tmp_path, Meaning())
    (_dir(tmp_path) / first["applies"]["artifact"]).unlink()
    other = FakeModel(lambda p, i: reply([entry(n, "zulu") for n in p]))
    second = _publish(tmp_path, Meaning(), fake=other)
    assert second["applies"]["artifact"] == first["applies"]["artifact"]
    assert second["applies"]["dense"]["artifact"] != first["applies"]["dense"]["artifact"]
    assert (_dir(tmp_path) / first["applies"]["dense"]["artifact"]).exists()
    _reg(tmp_path).get("acme", "wiki")


def test_a_library_in_which_no_passage_applies_to_anyone_has_none(tmp_path: Path) -> None:
    nobody = FakeModel(
        lambda p, i: reply(
            [{"n": n, "organisation": "", "applies_when": [], "said_as": []} for n in p]
        )
    )
    m = _publish(tmp_path, Meaning(), fake=nobody)
    assert "dense" not in m["applies"]
    assert _search(_reg(tmp_path).get("acme", "wiki"), "hills", applies_to=True) == []


@pytest.mark.parametrize("damage", ["flip", "swap", "gone"])
def test_a_file_that_is_not_the_manifests_is_refused(tmp_path: Path, damage: str) -> None:
    m = _publish(tmp_path, Meaning())
    path = _dir(tmp_path) / m["applies"]["dense"]["artifact"]
    if damage == "gone":
        path.unlink()
    elif damage == "swap":  # a whole valid file, of the texts' vectors
        path.write_bytes((_dir(tmp_path) / m["retrieval"]["artifact"]).read_bytes())
    else:
        blob = bytearray(path.read_bytes())
        blob[len(blob) // 2] ^= 1
        path.write_bytes(bytes(blob))
    with pytest.raises(SourceError, match="does not match the manifest|changed too often"):
        _reg(tmp_path).get("acme", "wiki")


@pytest.mark.parametrize(
    "change",
    [
        {"artifact": "../../x"},
        {"artifact": "emb-0.f32"},
        {"artifact_bytes": "1"},
        {"artifact_sha256": "x"},
        {"embedder": 3},
        {"embedder": "another"},
        {"extra": 1},
    ],
)
def test_a_malformed_option_is_refused(tmp_path: Path, change: dict[str, Any]) -> None:
    _publish(tmp_path, Meaning())
    path = _dir(tmp_path) / "manifest.json"
    m = json.loads(path.read_text())
    m["applies"]["dense"].update(change)
    path.write_text(json.dumps(m))
    with pytest.raises(SourceError, match="malformed applies option"):
        _reg(tmp_path).get("acme", "wiki")


def test_an_embedder_that_fails_on_the_phrases_publishes_nothing_and_loses_no_reply(
    tmp_path: Path,
) -> None:
    class Breaks(Meaning):
        def embed_documents(self, texts: Any) -> Any:
            if "matters" in texts[0]:
                raise EmbeddingError("down")
            return super().embed_documents(texts)

    with pytest.raises(EmbeddingError):
        _publish(tmp_path, Breaks())
    assert _reg(tmp_path).manifest("acme", "wiki") is None
    again = FakeModel()
    _publish(tmp_path, Meaning(), fake=again)
    assert again.calls == 0


def test_a_query_that_cannot_be_embedded_fails_that_search_only(tmp_path: Path) -> None:
    class Deaf(Meaning):
        def embed_query(self, text: str) -> Any:
            raise EmbeddingError("down")

    _publish(tmp_path, Meaning())
    reg = CollectionRegistry(tmp_path, unit_chars=1200, embedders=lambda identity: Deaf())
    src = HostedSource("hosted:wiki", reg.get("acme", "wiki"))
    r = src.call(ToolCall(src.name, "search", {"query": "x", "applies_to": True}), timeout_s=5)
    assert r.is_error and r.error == "search failed: EmbeddingError"


def test_a_superseded_file_is_collected_after_the_grace_and_a_live_one_kept(
    tmp_path: Path,
) -> None:
    m = _publish(tmp_path, Meaning())
    dense = _dir(tmp_path) / m["applies"]["dense"]["artifact"]
    now = time.time()
    assert collect_superseded_docs(tmp_path, grace_s=0.0, now=now + 10) == 0 and dense.exists()
    ancient = now - 10 * 86400
    os.utime(dense, (ancient, ancient))
    words = _publish(tmp_path)  # hybrid off: both dense files are superseded now, not then
    assert set(words["applies"]) == set(m["applies"]) - {"dense"}
    assert collect_superseded_docs(tmp_path, grace_s=600.0) == 0 and dense.exists()
    assert collect_superseded_docs(tmp_path, grace_s=600.0, now=time.time() + 601) == 2
    assert not dense.exists()


def test_a_collection_published_before_this_loads_and_ranks_by_words(tmp_path: Path) -> None:
    """Such a manifest has no `dense`: nothing is embedded behind the operator's back."""
    _publish(tmp_path, Meaning())
    path = _dir(tmp_path) / "manifest.json"
    m = json.loads(path.read_text())
    del m["applies"]["dense"]
    path.write_text(json.dumps(m))
    coll = _reg(tmp_path).get("acme", "wiki")
    assert isinstance(coll.retriever, HybridRetriever)
    assert _search(coll, "steep slopes", applies_to=True) == []
    assert _search(coll, "hills question", applies_to=True, k=1) == ["d5"]
