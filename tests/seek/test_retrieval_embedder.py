"""Embedders (pinq_service.retrieval.embedder): the protocol's obligations, each backend's request
shape, and the deterministic fake. fastembed and litellm are never called: fakes stand in."""

from __future__ import annotations

import json
import os
import sys
import threading
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pinq_service.retrieval import embedder as emb
from pinq_service.retrieval.embedder import (
    BGE_QUERY_PREFIX,
    EmbeddingError,
    EmbeddingUsage,
    FastEmbedEmbedder,
    HashingEmbedder,
    LiteLLMEmbedder,
    l2_normalize,
)


def _unit_rows(m: np.ndarray) -> bool:
    norms = np.linalg.norm(m.astype(np.float64), axis=1)
    return bool(np.all((np.abs(norms - 1.0) < 1e-5) | (norms == 0.0)))


# --------------------------------------------------------------------------- l2_normalize


def test_l2_normalize_gives_unit_float32_rows_and_keeps_zero_rows_zero() -> None:
    m = np.array([[3.0, 4.0], [0.0, 0.0], [1e-30, 0.0]])
    out = l2_normalize(m)
    assert out.dtype == np.float32
    assert out.tolist()[0] == pytest.approx([0.6, 0.8])
    assert out.tolist()[1] == [0.0, 0.0]  # no division by zero, no NaN
    assert out.tolist()[2] == [1.0, 0.0]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_l2_normalize_refuses_a_non_finite_vector(bad: float) -> None:
    with pytest.raises(EmbeddingError, match="finite"):
        l2_normalize(np.array([[1.0, bad]]))


# --------------------------------------------------------------------------- HashingEmbedder


def test_hashing_embedder_is_deterministic_normalised_float32() -> None:
    a, b = HashingEmbedder(dim=64), HashingEmbedder(dim=64)
    texts = ["Paris is the capital of France", "", "1999 1999 euro"]
    va, vb = a.embed_documents(texts), b.embed_documents(texts)
    assert va.dtype == np.float32 and va.shape == (3, 64)
    assert va.tobytes() == vb.tobytes()
    assert _unit_rows(va)
    assert not va[1].any()  # no token: the zero vector
    assert a.embed_query(texts[0]).tobytes() == va[0].tobytes()  # no prefix on either side
    assert a.embed_query(texts[0]).shape == (64,)
    assert a.embed_documents([]).shape == (0, 64)


def test_hashing_embedder_shares_tokens_as_positive_cosine() -> None:
    e = HashingEmbedder(dim=1024)
    q = e.embed_query("capital of France")
    docs = e.embed_documents(["the capital of France is Paris", "bananas are yellow"])
    sims = docs.astype(np.float64) @ q.astype(np.float64)
    assert sims[0] > 0.5 > abs(sims[1])


def test_hashing_embedder_identity_names_dim_seed_and_normalisation() -> None:
    ident = json.loads(HashingEmbedder(dim=32, seed="s").identity())
    assert ident == {"backend": "hashing", "version": 1, "dim": 32, "seed": "s", "norm": "l2"}
    assert HashingEmbedder(dim=32, seed="t").identity() != HashingEmbedder(dim=32).identity()
    one = HashingEmbedder(dim=32, seed="t").embed_query("alpha beta gamma")
    other = HashingEmbedder(dim=32).embed_query("alpha beta gamma")
    assert one.tobytes() != other.tobytes()


# --------------------------------------------------------------------------- FastEmbedEmbedder


class FakeTextEmbedding:
    """fastembed.TextEmbedding's surface: constructor, embedding_size, embed(), .model._model_dir."""

    instances: list[FakeTextEmbedding] = []
    model_dir: Path
    size = 4  # the dimension the model declares; embed() always returns 4 components

    def __init__(self, model_name: str, cache_dir: str | None = None, threads: int | None = None):
        self.model_name, self.cache_dir, self.threads = model_name, cache_dir, threads
        self.embedding_size = FakeTextEmbedding.size
        self.model = types.SimpleNamespace(_model_dir=FakeTextEmbedding.model_dir)
        self.calls: list[tuple[list[str], int]] = []
        FakeTextEmbedding.instances.append(self)

    def embed(self, documents: Any, batch_size: int = 256, **kw: Any) -> Any:
        docs = list(documents)
        self.calls.append((docs, batch_size))
        for d in docs:  # unnormalised on purpose: the backend normalises
            yield np.array([len(d), 1.0, 0.0, 2.0], dtype=np.float32)


@pytest.fixture
def fake_fastembed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.ModuleType:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model_optimized.onnx").write_bytes(b"weights-v1")
    (model_dir / "tokenizer.json").write_text("{}")
    FakeTextEmbedding.model_dir = model_dir
    FakeTextEmbedding.instances = []
    mod = types.ModuleType("fastembed")
    mod.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    mod.__version__ = "0.0.test"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", mod)
    return mod


def test_fastembed_applies_the_model_cards_prefixes(fake_fastembed: types.ModuleType) -> None:
    e = FastEmbedEmbedder(batch_size=7, cache_dir="/somewhere", threads=2)
    inner = FakeTextEmbedding.instances[-1]
    assert (inner.model_name, inner.cache_dir, inner.threads) == (
        "BAAI/bge-small-en-v1.5",
        "/somewhere",
        2,
    )
    docs = e.embed_documents(["Paris", "Rome is old"])
    q = e.embed_query("capital of France")
    # BGE v1.5's model card: the retrieval instruction on the query, nothing on passages
    assert BGE_QUERY_PREFIX == "Represent this sentence for searching relevant passages: "
    assert inner.calls == [
        (["Paris", "Rome is old"], 7),
        ([BGE_QUERY_PREFIX + "capital of France"], 1),
    ]
    assert docs.dtype == np.float32 and docs.shape == (2, 4) and _unit_rows(docs)
    assert q.dtype == np.float32 and q.shape == (4,) and _unit_rows(q[None, :])


def test_fastembed_identity_records_model_files_versions_and_prefixes(
    fake_fastembed: types.ModuleType,
) -> None:
    ident = json.loads(FastEmbedEmbedder().identity())
    assert ident["backend"] == "fastembed"
    assert ident["model"] == "BAAI/bge-small-en-v1.5"
    assert ident["dim"] == 4 and ident["norm"] == "l2"
    assert ident["query_prefix"] == BGE_QUERY_PREFIX and ident["document_prefix"] == ""
    assert ident["fastembed"] == "0.0.test"
    assert "onnxruntime" in ident
    assert len(ident["model_files_sha256"]) == 64
    before = ident["model_files_sha256"]
    (FakeTextEmbedding.model_dir / "model_optimized.onnx").write_bytes(b"weights-v2")
    assert json.loads(FastEmbedEmbedder().identity())["model_files_sha256"] != before


def test_fastembed_refuses_a_model_whose_prefixes_it_does_not_know(
    fake_fastembed: types.ModuleType,
) -> None:
    with pytest.raises(ValueError, match="prefix"):
        FastEmbedEmbedder("some/other-model")
    e = FastEmbedEmbedder("some/other-model", query_prefix="query: ", document_prefix="passage: ")
    e.embed_documents(["x"])
    e.embed_query("y")
    assert FakeTextEmbedding.instances[-1].calls == [(["passage: x"], 64), (["query: y"], 1)]
    assert json.loads(e.identity())["document_prefix"] == "passage: "


def test_fastembed_refuses_vectors_of_the_wrong_dimension(
    fake_fastembed: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    e = FastEmbedEmbedder()
    monkeypatch.setattr(FakeTextEmbedding, "size", 5)  # declares 5, returns 4
    e2 = FastEmbedEmbedder()
    with pytest.raises(EmbeddingError, match="dimension"):
        e2.embed_query("q")
    assert e.embed_query("q").shape == (4,)


def test_fastembed_missing_names_the_hybrid_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)  # import fastembed -> ImportError
    with pytest.raises(ImportError, match=r"\"hybrid\" extra: python -m pip install fastembed"):
        FastEmbedEmbedder()


# --------------------------------------------------------------------------- LiteLLMEmbedder


class FakeEmbeddingAPI:
    """litellm.embedding's surface: keyword arguments in, {"data": [...], "usage": ...} out."""

    def __init__(self, dim: int = 3, fail: list[BaseException] | None = None) -> None:
        self.dim = dim
        self.fail = list(fail or [])
        self.calls: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def __call__(self, **kw: Any) -> dict[str, Any]:
        with self.lock:
            self.calls.append(kw)
            if self.fail:
                raise self.fail.pop(0)
        data = [
            {
                "index": i,
                "embedding": [float(len(t)), 1.0, 0.0][: self.dim] + [0.0] * (self.dim - 3),
            }
            for i, t in enumerate(kw["input"])
        ]
        data.reverse()  # providers need not return the order they were given: index decides
        return {"data": data, "usage": {"prompt_tokens": 10 * len(kw["input"])}}


def _litellm(api: FakeEmbeddingAPI, **kw: Any) -> tuple[LiteLLMEmbedder, list[EmbeddingUsage]]:
    usage: list[EmbeddingUsage] = []
    kw.setdefault("sleep", lambda s: None)
    e = LiteLLMEmbedder(
        "openai/text-embedding-x",
        dim=3,
        embedding_fn=api,
        cost_fn=lambda resp: 0.001,
        on_usage=usage.append,
        **kw,
    )
    return e, usage


def test_litellm_batches_in_order_with_prefixes_timeout_and_no_inner_retries() -> None:
    api = FakeEmbeddingAPI()
    e, usage = _litellm(api, batch_size=2, timeout_s=12.5, document_prefix="passage: ")
    out = e.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [c["input"] for c in api.calls] == [
        ["passage: a", "passage: bb"],
        ["passage: ccc", "passage: dddd"],
        ["passage: eeeee"],
    ]
    assert all(c["timeout"] == 12.5 and c["model"] == "openai/text-embedding-x" for c in api.calls)
    assert all(c["num_retries"] == 0 for c in api.calls)  # tenacity owns retries
    # index order, not response order: row i is text i (first component = prefixed length,
    # len("passage: ") = 9 plus the text's n characters)
    want = l2_normalize(np.array([[9 + n, 1.0, 0.0] for n in range(1, 6)]))
    assert out.tobytes() == want.tobytes()
    assert [u.n_inputs for u in usage] == [2, 2, 1]
    assert [u.usd for u in usage] == [0.001, 0.001, 0.001]
    assert [u.prompt_tokens for u in usage] == [20, 20, 10]
    assert all(u.attempts == 1 and u.model == "openai/text-embedding-x" for u in usage)


def test_litellm_query_prefix_and_shape() -> None:
    api = FakeEmbeddingAPI()
    e, _ = _litellm(api, query_prefix="query: ")
    q = e.embed_query("hi")
    assert api.calls[0]["input"] == ["query: hi"]
    assert q.shape == (3,) and q.dtype == np.float32


def test_litellm_retries_a_transport_failure_then_succeeds() -> None:
    api = FakeEmbeddingAPI(fail=[ConnectionError("reset"), TimeoutError("slow")])
    slept: list[float] = []
    e, usage = _litellm(api, max_attempts=4, sleep=slept.append)
    e.embed_query("q")
    assert len(api.calls) == 3 and len(slept) == 2
    assert usage[0].attempts == 3


def test_litellm_does_not_retry_a_request_error() -> None:
    api = FakeEmbeddingAPI(fail=[ValueError("bad request")])
    e, usage = _litellm(api, max_attempts=4)
    with pytest.raises(ValueError, match="bad request"):
        e.embed_query("q")
    assert len(api.calls) == 1 and usage == []


def test_litellm_gives_up_after_max_attempts() -> None:
    api = FakeEmbeddingAPI(fail=[ConnectionError("x")] * 10)
    e, _ = _litellm(api, max_attempts=3)
    with pytest.raises(ConnectionError):
        e.embed_documents(["a"])
    assert len(api.calls) == 3


@pytest.mark.parametrize(
    "response, match",
    [
        ({"data": [{"index": 0, "embedding": [1.0, 0.0]}]}, "dimension"),
        ({"data": []}, "vectors"),
        ({"data": [{"index": 3, "embedding": [1.0, 0.0, 0.0]}]}, "index"),
        ({"data": [{"index": 0, "embedding": [1.0, float("nan"), 0.0]}]}, "finite"),
    ],
)
def test_litellm_refuses_a_malformed_response(response: dict, match: str) -> None:
    e = LiteLLMEmbedder("m", dim=3, embedding_fn=lambda **kw: response, cost_fn=lambda r: None)
    with pytest.raises(EmbeddingError, match=match):
        e.embed_query("q")


def test_litellm_reads_response_objects_as_litellm_returns_them() -> None:
    item = types.SimpleNamespace(index=0, embedding=[0.0, 2.0, 0.0])
    resp = types.SimpleNamespace(data=[item], usage=types.SimpleNamespace(prompt_tokens=4))
    usage: list[EmbeddingUsage] = []
    e = LiteLLMEmbedder(
        "m", dim=3, embedding_fn=lambda **kw: resp, cost_fn=lambda r: None, on_usage=usage.append
    )
    assert e.embed_query("q").tolist() == [0.0, 1.0, 0.0]
    assert usage[0].prompt_tokens == 4 and usage[0].usd is None  # unknown cost stays unknown


def test_litellm_key_is_read_from_the_named_variable_and_never_shown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "sk-test-not-a-real-key-123"  # pragma: allowlist secret
    monkeypatch.setenv("EMBED_KEY_FOR_TEST", secret)
    api = FakeEmbeddingAPI()
    e, _ = _litellm(api, api_key_env="EMBED_KEY_FOR_TEST", api_base="https://gw.example/v1")
    e.embed_query("q")
    assert api.calls[0]["api_key"] == secret
    assert api.calls[0]["api_base"] == "https://gw.example/v1"
    assert secret not in e.identity() and secret not in repr(e)
    ident = json.loads(e.identity())
    assert ident == {
        "backend": "litellm",
        "model": "openai/text-embedding-x",
        "dim": 3,
        "norm": "l2",
        "query_prefix": "",
        "document_prefix": "",
    }


def test_litellm_sends_no_key_or_base_when_none_is_configured() -> None:
    api = FakeEmbeddingAPI()
    e, _ = _litellm(api)
    e.embed_query("q")
    assert "api_key" not in api.calls[0] and "api_base" not in api.calls[0]


@pytest.mark.parametrize(
    "kw", [{"dim": 0}, {"batch_size": 0}, {"max_attempts": 0}, {"timeout_s": 0.0}]
)
def test_litellm_refuses_nonsense_settings(kw: dict) -> None:
    args: dict[str, Any] = {"dim": 3} | kw
    with pytest.raises(ValueError):
        LiteLLMEmbedder("m", **args)


# --------------------------------------------------------------------------- the protocol


def test_every_backend_satisfies_the_protocol(fake_fastembed: types.ModuleType) -> None:
    backends = [
        HashingEmbedder(),
        FastEmbedEmbedder(),
        LiteLLMEmbedder("m", dim=3, embedding_fn=FakeEmbeddingAPI(), cost_fn=lambda r: None),
    ]
    for b in backends:
        assert isinstance(b, emb.Embedder)
        json.loads(b.identity())  # canonical JSON: parseable, one spelling
        assert b.identity() == json.dumps(
            json.loads(b.identity()), sort_keys=True, separators=(",", ":")
        )


# --------------------------------------------------------------------------- specs and identities


def test_a_spec_names_a_backend_and_its_model(fake_fastembed: types.ModuleType) -> None:
    default = emb.embedder_from_spec("fastembed", cache_dir="/models")
    assert isinstance(default, FastEmbedEmbedder) and default.model == emb.DEFAULT_FASTEMBED_MODEL
    assert FakeTextEmbedding.instances[-1].cache_dir == "/models"
    named = emb.embedder_from_spec(f"fastembed:{emb.DEFAULT_FASTEMBED_MODEL}")
    assert named.identity() == default.identity()
    lite = emb.embedder_from_spec(
        "litellm:openai/text-embedding-3-small@1536", api_base="https://p", api_key_env="K"
    )
    assert isinstance(lite, LiteLLMEmbedder) and (lite.model, lite.dim) == (
        "openai/text-embedding-3-small",
        1536,
    )
    assert emb.embedder_from_spec("hashing:32").identity() == HashingEmbedder(32).identity()


@pytest.mark.parametrize(
    "spec", ["", "bm25", "fastembed:", "litellm:m", "litellm:m@0", "litellm:@8", "hashing:x"]
)
def test_a_spec_that_names_no_embedder_is_refused(spec: str) -> None:
    with pytest.raises(ValueError, match="embedder spec"):
        emb.embedder_from_spec(spec)


def test_an_identity_rebuilds_the_embedder_that_made_it(fake_fastembed: types.ModuleType) -> None:
    made = [
        FastEmbedEmbedder(),
        LiteLLMEmbedder("m", dim=3, query_prefix="q: ", document_prefix="d: "),
        HashingEmbedder(16, seed="s"),
    ]
    for e in made:
        again = emb.embedder_for_identity(e.identity(), cache_dir="/models")
        assert type(again) is type(e) and again.identity() == e.identity()


def test_an_identity_this_service_cannot_reproduce_is_refused(
    fake_fastembed: types.ModuleType,
) -> None:
    other = json.loads(FastEmbedEmbedder().identity()) | {"onnxruntime": "0.0.other"}
    with pytest.raises(EmbeddingError, match="was embedded by"):
        emb.embedder_for_identity(emb.canonical_identity(other))
    for bad in ("not json", '{"backend": "sentence-transformers"}', "[]"):
        with pytest.raises(EmbeddingError):
            emb.embedder_for_identity(bad)


def test_the_pool_builds_one_embedder_per_identity_across_threads() -> None:
    built: list[str] = []

    def build(identity: str, **kw: Any) -> HashingEmbedder:
        built.append(identity)
        return HashingEmbedder(json.loads(identity)["dim"])

    pool = emb.EmbedderPool(build=build)
    ident = HashingEmbedder(8).identity()
    got: list[Any] = []
    threads = [threading.Thread(target=lambda: got.append(pool(ident))) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert built == [ident] and all(g is got[0] for g in got)


@pytest.mark.parametrize(("operator_set", "expected"), [(None, "1"), ("0", "0")])
def test_fastembed_is_imported_with_onnxruntime_telemetry_off(
    monkeypatch: pytest.MonkeyPatch, operator_set: str | None, expected: str
) -> None:
    """onnxruntime 1.32 sends usage events to Microsoft and writes a device id unless
    ORT_DISABLE_TELEMETRY is set when it is loaded (measured in the service image), while a local
    embedder is documented as sending nothing. An operator's own value stands."""
    seen: list[str | None] = []

    class Model:
        embedding_size = 3

        def __init__(self, **kw: object) -> None:
            seen.append(os.environ.get("ORT_DISABLE_TELEMETRY"))

    fake = types.ModuleType("fastembed")
    fake.TextEmbedding = Model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", operator_set or "")
    if operator_set is None:
        monkeypatch.delenv("ORT_DISABLE_TELEMETRY")
    FastEmbedEmbedder()
    assert seen == [expected]
