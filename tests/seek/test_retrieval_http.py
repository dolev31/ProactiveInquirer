"""A hybrid collection served by the real service over HTTP: `create_app` builds its source
factory from settings (`DefaultSourceFactory.from_settings`, whose `EmbedderPool` rebuilds the
recorded embedder), the request is the unchanged hosted spec, and the corpus_hash the run is
resolved under is the hybrid identity's. The Questioner, drafter and answerer are scripted: no
model is called."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.seek.test_api import AUTH, body, cfg, wait_ready, write_tenants
from tests.seek.test_driver import HAPPY, LLMs

from pinq_service import driver as driver_mod
from pinq_service.api import create_app
from pinq_service.probe import ProbeResult
from pinq_service.retrieval.embedder import HashingEmbedder
from pinq_service.sources.hosted import CollectionRegistry

ROWS = [
    {"id": "tesla", "title": "Tesla", "text": "Tesla, Inc. makes the Model S electric car."},
    {
        "id": "founders",
        "title": "Founders",
        "text": "Tesla was founded by Eberhard and Tarpenning.",
    },
    {"id": "otters", "title": "Otters", "text": "Otters hold hands while they sleep in kelp."},
]


def _seek(
    root: Path, embedder: HashingEmbedder | None, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, dict[str, Any], list[str]]:
    """Publish ROWS as acme/wiki, run one /v1/seek over HTTP; the identity, the response, and
    the corpus_hash every Resolver of the run was built with."""
    seen: list[str] = []
    real = driver_mod.Resolver

    def resolver(*a: Any, **kw: Any) -> Any:
        seen.append(kw["corpus_hash"])
        return real(*a, **kw)

    monkeypatch.setattr(driver_mod, "Resolver", resolver)
    root.mkdir()
    s = cfg(root)
    write_tenants(s.tenants_file)
    reg = CollectionRegistry(s.collections_dir, embedders=lambda identity: HashingEmbedder(32))
    reg.register("acme", "wiki", ROWS, embedder=embedder)
    identity = reg.get("acme", "wiki").identity
    app = create_app(s, llm_factory=LLMs(HAPPY), probe=lambda: ProbeResult(True, "ok"))
    with TestClient(app) as c:
        wait_ready(c)
        r = c.post("/v1/seek", json=body(), headers=AUTH)
        assert r.status_code == 200, r.text
    return identity, r.json(), seen


def _hash(identity: str) -> str:
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]


def test_a_hybrid_collection_is_served_over_http_under_its_own_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    identity, out, seen = _seek(tmp_path / "hybrid", HashingEmbedder(32), monkeypatch)
    assert "+hybrid:" in identity
    assert {e["doc_id"] for e in out["evidence"]} >= {"tesla", "founders"}
    assert seen == [_hash(identity)]
    # the same documents published as BM25: the identity without the suffix, another hash
    plain_identity, plain, plain_seen = _seek(tmp_path / "bm25", None, monkeypatch)
    assert plain_identity == identity.split("+hybrid:")[0]
    assert plain_seen == [_hash(plain_identity)] != seen
    assert {e["doc_id"] for e in plain["evidence"]} >= {"tesla", "founders"}
