"""Text embedders for dense retrieval: one protocol, three backends.

An `Embedder` turns documents and queries into L2-normalised float32 vectors of one fixed
dimension, so a dot product is the cosine. `identity()` is canonical JSON naming everything that
decides the vectors (backend, model, its files or version, dimension, normalisation, the
query and document prefixes): it is part of a dense index's file header and, for hosted
collections, of the cache key and the manifest, so vectors made by one embedder are never
searched with another's queries.

Backends:
- `FastEmbedEmbedder`: a local ONNX model through `fastembed` (the optional `hybrid` extra,
  imported when one is constructed, never at module import). Default `BAAI/bge-small-en-v1.5`
  with its model card's retrieval prefixes. Its identity carries a digest of the model files
  and the fastembed and onnxruntime versions.
- `LiteLLMEmbedder`: any provider `litellm.embedding` reaches. Batches, retries transport
  failures (tenacity, the classes the repo's MeteredClient retries), a per-call timeout, and a
  usage callback carrying the call's cost when litellm knows it. The tests use a stand-in
  for the provider (docs/SEEK_HYBRID.md, "Not verified").
- `HashingEmbedder`: a deterministic bag of hashed tokens, for tests. It is not a model.

Specs and identities. `embedder_from_spec` builds an embedder from the short name an operator
types (`pinq-seek index --embed`): `fastembed` (the default model), `fastembed:<model>`,
`litellm:<model>@<dimension>`, `hashing[:<dimension>]`. `embedder_for_identity` rebuilds the
embedder an identity names (what a hosted collection's manifest records) and refuses unless the
rebuilt one has exactly that identity: a service whose model files or library versions differ
from the ones that embedded a collection cannot search it. `EmbedderPool` holds one embedder per
identity for a process, so collections embedded by one model share it.

What this module does not do: cache vectors, choose a model, or fall back from one backend to
another. A failed or malformed embedding raises.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from pinq_adapters.retrieval.bm25 import tokenize
from pinq_service.cores import allowed_cores

# BAAI/bge-*-en-v1.5 model card: for retrieval, the query carries this instruction and the
# passages carry none.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"
# (query prefix, document prefix) per model, from each model card. A model not listed needs
# both prefixes passed explicitly: guessing them would silently change the ranking.
MODEL_PREFIXES: Mapping[str, tuple[str, str]] = {
    "BAAI/bge-small-en-v1.5": (BGE_QUERY_PREFIX, ""),
    "BAAI/bge-base-en-v1.5": (BGE_QUERY_PREFIX, ""),
    "BAAI/bge-large-en-v1.5": (BGE_QUERY_PREFIX, ""),
}
# The extra is one package. `pip install ".[hybrid]"` would also put the project in again, with the
# research packages that deploy/install.sh removes.
HYBRID_EXTRA_HINT = 'install the optional "hybrid" extra: python -m pip install fastembed'


class EmbeddingError(RuntimeError):
    """An embedder returned no usable vectors (wrong count, wrong dimension, not finite)."""


@runtime_checkable
class Embedder(Protocol):
    def identity(self) -> str: ...

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def canonical_identity(fields: Mapping[str, Any]) -> str:
    """The one JSON spelling of an identity: sorted keys, no spaces."""
    return json.dumps(dict(fields), sort_keys=True, separators=(",", ":"))


def l2_normalize(m: Any) -> np.ndarray:
    """Rows scaled to unit L2 norm, as float32 (computed in float64). A zero row stays zero.

    Raises EmbeddingError for a non-finite value: a NaN would rank arbitrarily.
    """
    a = np.asarray(m, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise EmbeddingError("an embedding is not finite (NaN or infinity)")
    norms = np.linalg.norm(a, axis=-1, keepdims=True)
    out = np.divide(a, norms, out=np.zeros_like(a), where=norms > 0.0)
    return out.astype(np.float32)


def _checked(rows: Sequence[Any] | np.ndarray, n: int, dim: int) -> np.ndarray:
    """`n` vectors of `dim` components, normalised; EmbeddingError otherwise."""
    if len(rows) != n:
        raise EmbeddingError(f"the embedder returned {len(rows)} vectors for {n} texts")
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32)
    try:
        a = np.asarray(rows, dtype=np.float64)
    except (TypeError, ValueError):
        raise EmbeddingError("the embedder returned vectors of unequal dimension") from None
    if a.ndim != 2 or a.shape[1] != dim:
        raise EmbeddingError(f"the embedder returned dimension {a.shape[1:]} where {dim} is due")
    return l2_normalize(a)


# --------------------------------------------------------------------------- the fake


class HashingEmbedder:
    """A deterministic fake: each `[a-z0-9]+` token (BM25's tokenizer) adds +/-1 to one of `dim`
    buckets chosen by sha256(seed, token); the sum is normalised. Texts that share tokens get a
    positive cosine. Queries and documents are treated alike. For tests, never for ranking."""

    def __init__(self, dim: int = 256, *, seed: str = "") -> None:
        if dim < 1:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.seed = seed

    def identity(self) -> str:
        return canonical_identity(
            {"backend": "hashing", "version": 1, "dim": self.dim, "seed": self.seed, "norm": "l2"}
        )

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float64)
        for token in tokenize(text):
            d = hashlib.sha256(f"{self.seed}\x00{token}".encode()).digest()
            v[int.from_bytes(d[:8], "little") % self.dim] += 1.0 if d[8] & 1 else -1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return _checked([self._one(t) for t in texts], len(texts), self.dim)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


# --------------------------------------------------------------------------- fastembed


def _dist_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _files_sha256(model_dir: Path | None) -> str:
    """sha256 over (relative path, sha256 of contents) of every file under `model_dir`, sorted;
    "unknown" when the directory cannot be found."""
    if model_dir is None or not Path(model_dir).is_dir():
        return "unknown"
    root = Path(model_dir)
    outer = hashlib.sha256()
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        inner = hashlib.sha256()
        with f.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                inner.update(block)
        outer.update(f"{f.relative_to(root).as_posix()}\x00{inner.hexdigest()}\n".encode())
    return outer.hexdigest()


def to_download(model: str, cache_dir: str | None = None) -> str:
    """What constructing a `FastEmbedEmbedder` fetches first, in words; "" when the model's files
    are there, or fastembed is not installed (the constructor says that)."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")  # onnxruntime (1.32) connects to Microsoft
    try:
        import fastembed
    except ImportError:
        return ""
    default = Path(tempfile.gettempdir()) / "fastembed_cache"  # fastembed's own
    root = Path(cache_dir or os.environ.get("FASTEMBED_CACHE_PATH") or default)
    size = ""
    for m in fastembed.TextEmbedding.list_supported_models():
        if m["model"] == model:
            size = f" ({m['size_in_GB'] * 1000:.0f} MB)"
            repository = str(m["sources"].get("hf")).replace("/", "--")
            if any(root.glob(f"models--{repository}/snapshots/*/{m['model_file']}")):
                return ""
    return f"downloading the embedding model {model}{size} from Hugging Face into {root}"


class FastEmbedEmbedder:
    """A local ONNX embedding model through fastembed (module doc). Constructing one loads the
    model (and downloads it into `cache_dir` the first time); the vectors depend on the model
    files and on the fastembed and onnxruntime versions, all three in `identity()`."""

    def __init__(
        self,
        model: str = DEFAULT_FASTEMBED_MODEL,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
        batch_size: int = 64,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if query_prefix is None and document_prefix is None:
            if model not in MODEL_PREFIXES:
                raise ValueError(
                    f"the query and document prefixes of {model!r} are not known here: pass "
                    "query_prefix and document_prefix as its model card states them"
                )
            query_prefix, document_prefix = MODEL_PREFIXES[model]
        elif query_prefix is None or document_prefix is None:
            raise ValueError("pass both query_prefix and document_prefix, or neither")
        # onnxruntime (1.32) otherwise sends usage events to Microsoft and writes a device id
        os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
        try:
            import fastembed
        except ImportError as e:
            raise ImportError(f"FastEmbedEmbedder needs fastembed: {HYBRID_EXTRA_HINT}") from e
        self._model = fastembed.TextEmbedding(
            model_name=model, cache_dir=cache_dir, threads=threads
        )
        self.model = model
        self.dim = int(self._model.embedding_size)
        self._batch_size = batch_size
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        model_dir = getattr(getattr(self._model, "model", None), "_model_dir", None)
        self._identity = canonical_identity(
            {
                "backend": "fastembed",
                "model": model,
                "model_files_sha256": _files_sha256(model_dir),
                "dim": self.dim,
                "norm": "l2",
                "query_prefix": query_prefix,
                "document_prefix": document_prefix,
                "fastembed": str(getattr(fastembed, "__version__", _dist_version("fastembed"))),
                "onnxruntime": _dist_version("onnxruntime"),
            }
        )

    def identity(self) -> str:
        return self._identity

    def _embed(self, texts: list[str], batch_size: int) -> np.ndarray:
        rows = list(self._model.embed(texts, batch_size=batch_size))
        return _checked(rows, len(texts), self.dim)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed([self._document_prefix + t for t in texts], self._batch_size)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._query_prefix + text], 1)[0]


# --------------------------------------------------------------------------- litellm


@dataclass(frozen=True, slots=True)
class EmbeddingUsage:
    """One successful provider call: what a deployer accounts for. `usd` is None when litellm
    does not know the model's price; `wall_ms` includes the retries' waits."""

    model: str
    n_inputs: int
    prompt_tokens: int | None
    usd: float | None
    attempts: int
    wall_ms: int


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, Mapping) else getattr(obj, name, None)


def _default_cost(resp: Any) -> float | None:
    try:
        import litellm

        cost = litellm.completion_cost(completion_response=resp)
    except Exception:  # an unpriced model or a custom route: unknown, never zero
        return None
    return float(cost) if cost is not None else None


class LiteLLMEmbedder:
    """Embeddings from any provider `litellm.embedding` reaches (module doc).

    The key is read from the environment variable `api_key_env` names, at each call; it is
    never stored, shown in `repr`, or part of the identity. The identity names the model, not
    the route: one model id served by two bases is taken to be one model.
    """

    def __init__(
        self,
        model: str,
        *,
        dim: int,
        api_base: str | None = None,
        api_key_env: str | None = None,
        batch_size: int = 64,
        timeout_s: float = 30.0,
        max_attempts: int = 4,
        retry_initial_wait_s: float = 1.0,
        query_prefix: str = "",
        document_prefix: str = "",
        on_usage: Callable[[EmbeddingUsage], None] | None = None,
        embedding_fn: Callable[..., Any] | None = None,
        cost_fn: Callable[[Any], float | None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if dim < 1 or batch_size < 1 or max_attempts < 1:
            raise ValueError("dim, batch_size and max_attempts must be positive")
        if not timeout_s > 0:
            raise ValueError("timeout_s must be positive")
        self.model = model
        self.dim = dim
        self._api_base = api_base
        self._api_key_env = api_key_env
        self._batch_size = batch_size
        self._timeout_s = timeout_s
        self._max_attempts = max_attempts
        self._retry_initial_wait_s = retry_initial_wait_s
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._on_usage = on_usage
        self._embedding_fn = embedding_fn
        self._cost_fn = cost_fn or _default_cost
        self._sleep = sleep

    def __repr__(self) -> str:
        return f"LiteLLMEmbedder(model={self.model!r}, dim={self.dim})"

    def identity(self) -> str:
        return canonical_identity(
            {
                "backend": "litellm",
                "model": self.model,
                "dim": self.dim,
                "norm": "l2",
                "query_prefix": self._query_prefix,
                "document_prefix": self._document_prefix,
            }
        )

    def _call(self, batch: list[str]) -> np.ndarray:
        from tenacity import (
            Retrying,
            retry_if_exception_type,
            stop_after_attempt,
            wait_exponential_jitter,
        )

        from pinq_adapters.llm.litellm_client import _retryable

        fn = self._embedding_fn
        if fn is None:
            import litellm

            fn = litellm.embedding
        kwargs: dict[str, Any] = {
            "model": self.model,
            "input": batch,
            "timeout": self._timeout_s,
            "num_retries": 0,  # tenacity owns retries; two layers would hide the count
        }
        if self._api_base:
            kwargs["api_base"] = self._api_base
        if self._api_key_env:
            kwargs["api_key"] = os.environ.get(self._api_key_env)
        retryer = Retrying(
            stop=stop_after_attempt(self._max_attempts),
            wait=wait_exponential_jitter(initial=self._retry_initial_wait_s, max=30.0),
            retry=retry_if_exception_type(_retryable()),
            sleep=self._sleep,
            reraise=True,
        )
        t0 = time.monotonic()
        attempts = 0
        resp: Any = None
        for attempt in retryer:
            with attempt:
                attempts += 1
                resp = fn(**kwargs)
        data = _field(resp, "data") or []
        by_index: dict[int, Any] = {}
        for item in data:
            i = _field(item, "index")
            if not isinstance(i, int) or not 0 <= i < len(batch) or i in by_index:
                raise EmbeddingError(f"the provider returned a bad vector index {i!r}")
            by_index[i] = _field(item, "embedding")
        out = _checked([by_index[i] for i in sorted(by_index)], len(batch), self.dim)
        if self._on_usage is not None:
            usage = _field(resp, "usage")
            tokens = _field(usage, "prompt_tokens") if usage is not None else None
            self._on_usage(
                EmbeddingUsage(
                    model=self.model,
                    n_inputs=len(batch),
                    prompt_tokens=int(tokens) if isinstance(tokens, int) else None,
                    usd=self._cost_fn(resp),
                    attempts=attempts,
                    wall_ms=int((time.monotonic() - t0) * 1000),
                )
            )
        return out

    def _embed(self, texts: Iterable[str]) -> np.ndarray:
        texts = list(texts)
        parts = [
            self._call(texts[i : i + self._batch_size])
            for i in range(0, len(texts), self._batch_size)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, self.dim), dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(self._document_prefix + t for t in texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([self._query_prefix + text])[0]


# --------------------------------------------------------------------------- specs and identities


def local_threads(setting: int | None) -> int | None:
    """The threads of a local model: `setting`, else the cores this process may use, else None, for
    onnxruntime's own number (one for each core of the machine). They change the time and not the
    vectors (docs/SEEK_HYBRID.md, "Threads"): they are not in an identity."""
    return setting if setting is not None else allowed_cores()[0]


def embedder_from_spec(
    spec: str,
    *,
    cache_dir: str | None = None,
    threads: int | None = None,
    api_base: str | None = None,
    api_key_env: str | None = None,
) -> Embedder:
    """The embedder an operator's spec names (module doc); `threads`: see `local_threads`.
    ValueError for a spec that names none; ImportError (naming the `hybrid` extra) when fastembed is
    not installed."""
    backend, sep, rest = spec.partition(":")
    if backend == "fastembed" and (rest or not sep):
        return FastEmbedEmbedder(
            rest or DEFAULT_FASTEMBED_MODEL, cache_dir=cache_dir, threads=local_threads(threads)
        )
    if backend == "litellm":
        model, at, dim = rest.rpartition("@")
        if model and at and dim.isdigit() and int(dim) > 0:
            return LiteLLMEmbedder(model, dim=int(dim), api_base=api_base, api_key_env=api_key_env)
    if backend == "hashing" and (not sep or (rest.isdigit() and int(rest) > 0)):
        return HashingEmbedder(int(rest) if rest else 256)
    raise ValueError(
        f"embedder spec {spec!r} names no embedder: fastembed, fastembed:<model>, "
        "litellm:<model>@<dimension> or hashing[:<dimension>]"
    )


def embedder_for_identity(
    identity: str,
    *,
    cache_dir: str | None = None,
    threads: int | None = None,
    api_base: str | None = None,
    api_key_env: str | None = None,
) -> Embedder:
    """The embedder `identity` names, rebuilt here; EmbeddingError when it cannot be, or when the
    one built here has another identity (other model files, versions or prefixes). `threads`: see
    `local_threads`."""
    try:
        f = json.loads(identity)
        backend = f["backend"]
        if backend == "fastembed":
            made: Embedder = FastEmbedEmbedder(
                f["model"],
                cache_dir=cache_dir,
                threads=local_threads(threads),
                query_prefix=f["query_prefix"],
                document_prefix=f["document_prefix"],
            )
        elif backend == "litellm":
            made = LiteLLMEmbedder(
                f["model"],
                dim=f["dim"],
                api_base=api_base,
                api_key_env=api_key_env,
                query_prefix=f["query_prefix"],
                document_prefix=f["document_prefix"],
            )
        elif backend == "hashing":
            made = HashingEmbedder(f["dim"], seed=f["seed"])
        else:
            raise EmbeddingError(f"unknown embedder backend {backend!r}")
    except (ValueError, KeyError, TypeError) as e:
        raise EmbeddingError(f"not an embedder identity this service can build: {e}") from None
    if made.identity() != identity:
        raise EmbeddingError(
            f"the embedder built here is {made.identity()}; the collection was embedded by "
            f"{identity}"
        )
    return made


class EmbedderPool:
    """identity -> the one embedder built for it in this process (`embedder_for_identity` with
    this pool's cache directory, threads and provider settings). Safe across threads: concurrent first
    requests for one identity build it once."""

    def __init__(
        self,
        *,
        cache_dir: str | None = None,
        threads: int | None = None,
        api_base: str | None = None,
        api_key_env: str | None = None,
        build: Callable[..., Embedder] = embedder_for_identity,
    ) -> None:
        self._kw: dict[str, Any] = {
            "cache_dir": cache_dir,
            "threads": threads,
            "api_base": api_base,
            "api_key_env": api_key_env,
        }
        self._build = build
        self._made: dict[str, Embedder] = {}
        self._lock = threading.Lock()

    def __call__(self, identity: str) -> Embedder:
        with self._lock:
            made = self._made.get(identity)
            if made is None:
                made = self._made[identity] = self._build(identity, **self._kw)
            return made
