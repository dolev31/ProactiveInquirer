"""`pinq-seek up` and search by meaning: when it is on, what is said before a model is downloaded or a
provider is called, and what stays as it was. fastembed is a fake; no model runs."""

from __future__ import annotations

import json
import os
import shutil
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.seek._fake_gateway import FakeGateway, fake_gateway
from tests.seek.test_doctor import seek_env

from pinq_service import cli, up
from pinq_service.retrieval.embedder import HashingEmbedder, LiteLLMEmbedder, to_download
from pinq_service.settings import Settings

__all__ = ["seek_env"]  # a fixture

GW_KEY = "gateway-key-" + "z" * 30
READ = Settings.model_fields["dossier_max_passages"].default  # what one request can sort
SMALL, LARGE = 3, READ + 1  # passages
MODEL = "BAAI/bge-small-en-v1.5"
Run = Callable[..., tuple[int, str]]


class FakeTextEmbedding:
    """fastembed.TextEmbedding, as far as it is used. Constructing it "downloads": it says so."""

    reachable = True
    embedded = 0

    def __init__(self, model_name: str, cache_dir: str | None = None, threads: Any = None) -> None:
        assert cache_dir is not None  # else a temporary directory: downloaded again another day
        files = Path(cache_dir) / "models--Q--bge-small" / "snapshots" / "abc"
        if not (files / "model.onnx").exists():
            print("<download>")
            if not self.reachable:
                raise ValueError("Could not load model from any source.")
            files.mkdir(parents=True)
            (files / "model.onnx").write_bytes(b"weights")
        self.embedding_size = 4
        self.model = types.SimpleNamespace(_model_dir=files)

    @staticmethod
    def list_supported_models() -> list[dict[str, Any]]:
        source = {"hf": "Q/bge-small", "url": None}
        return [
            {"model": MODEL, "size_in_GB": 0.067, "sources": source, "model_file": "model.onnx"}
        ]

    def embed(self, documents: Any, batch_size: int = 64) -> Any:
        for d in documents:
            type(self).embedded += 1
            yield np.array([len(d), 1.0, 0.0, 2.0], dtype=np.float32)


@pytest.fixture
def fastembed(monkeypatch: pytest.MonkeyPatch) -> type[FakeTextEmbedding]:
    fake = type("Fake", (FakeTextEmbedding,), {"embedded": 0})
    module = types.ModuleType("fastembed")
    module.TextEmbedding = fake  # type: ignore[attr-defined]
    module.__version__ = "0.0.test"  # type: ignore[attr-defined]
    module.__spec__ = types.SimpleNamespace(name="fastembed")  # type: ignore[assignment]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    return fake


@pytest.fixture
def no_fastembed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fastembed", None)


@pytest.fixture
def gw() -> Iterator[FakeGateway]:
    with fake_gateway(["my-model"], GW_KEY) as gateway:
        yield gateway


def write(root: Path, n: int) -> None:
    (root / "notes").mkdir(exist_ok=True)
    for i in range(n):
        (root / "notes" / f"{i:03}.md").write_text(f"# Rule {i}\n\nOtters keep {i} stones.\n")


@pytest.fixture
def run(
    seek_env: Path,
    gw: FakeGateway,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> Run:
    monkeypatch.chdir(seek_env)
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    monkeypatch.delenv("FASTEMBED_CACHE_PATH", raising=False)
    monkeypatch.setattr(up, "serve", lambda *a, **kw: 0)
    monkeypatch.setattr(up, "_announce", lambda *a: None)

    def go(*args: str, docs: str = "notes") -> tuple[int, str]:
        for name in ("EMBED_CACHE_DIR", "ANSWER_NONCE_SECRET", "MODEL_PRICES"):
            # `up` set them in the run before; monkeypatch.delenv would put them back after the test
            os.environ.pop(f"PINQ_SEEK_{name}", None)
        flags = ("--base-url", gw.url, "--model", "my-model", "--price", "free", "--port", "0")
        code = cli.main(["up", docs, *flags, *args])
        shown = capsys.readouterr()
        return code, shown.out + shown.err

    return go


def manifest(root: Path) -> dict[str, Any] | None:
    path = root / "collections" / "local" / "notes" / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else None


def embedder_of(root: Path) -> str | None:
    m = manifest(root)
    assert m is not None
    return m["retrieval"]["embedder"] if "retrieval" in m else None


# ----------------------------------------------------------------- what is chosen


def test_the_download_check_loads_fastembed_with_its_runtimes_telemetry_off(
    fastembed: type[FakeTextEmbedding], monkeypatch: pytest.MonkeyPatch
) -> None:
    """onnxruntime 1.32 connects to Microsoft when it is imported without this variable."""
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)
    seen: list[str | None] = []

    class Module(types.ModuleType):
        def __getattribute__(self, name: str) -> Any:
            if name == "__spec__":  # the import system's first look at a loaded module
                seen.append(os.environ.get("ORT_DISABLE_TELEMETRY"))
            return super().__getattribute__(name)

    module = Module("fastembed")
    module.TextEmbedding = fastembed  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    to_download(MODEL, "/nowhere")
    assert seen and seen[0] == "1"


def test_a_small_library_is_searched_by_words(
    seek_env: Path, run: Run, fastembed: type[FakeTextEmbedding]
) -> None:
    write(seek_env, SMALL)
    code, out = run()
    assert code == 0 and embedder_of(seek_env) is None
    assert "<download>" not in out
    (line,) = [x for x in out.splitlines() if x.startswith("search: ")]
    assert "3 passages" in line and "--embed fastembed" in line


def test_a_large_library_is_searched_by_meaning_too_and_the_download_is_said_first(
    seek_env: Path, run: Run, fastembed: type[FakeTextEmbedding]
) -> None:
    write(seek_env, LARGE)
    code, out = run()
    assert code == 0, out
    assert json.loads(embedder_of(seek_env) or "")["model"] == MODEL
    said, downloaded = out.index("downloading"), out.index("<download>")
    line = out[:downloaded].splitlines()[-1]
    assert said < downloaded and MODEL in line and "67 MB" in line and "Hugging Face" in line
    assert str(seek_env / "models") in line  # beside the tenants file, not a temporary directory
    assert f"{LARGE} passages" in out and "--embed none" in out
    # again: nothing is downloaded, embedded or published
    n, before = fastembed.embedded, manifest(seek_env)
    code, out = run()
    assert code == 0 and "no change" in out and "download" not in out
    assert fastembed.embedded == n and manifest(seek_env) == before


def test_without_the_extra_a_large_library_gets_one_line_that_says_what_it_would_gain(
    seek_env: Path, run: Run, no_fastembed: None
) -> None:
    write(seek_env, LARGE)
    code, out = run()
    assert code == 0 and embedder_of(seek_env) is None
    (line,) = [x for x in out.splitlines() if x.startswith("search: ")]
    assert (
        f"{LARGE} passages" in line and "-m pip install fastembed" in line and "other words" in line
    )


def test_auto_goes_on_by_words_when_the_model_cannot_be_had(
    seek_env: Path, run: Run, fastembed: type[FakeTextEmbedding]
) -> None:
    fastembed.reachable = False
    write(seek_env, LARGE)
    code, out = run()
    assert code == 0 and embedder_of(seek_env) is None
    (line,) = [x for x in out.splitlines() if x.startswith("search: ")]
    assert "by words" in line and "Could not load model" in line


def test_the_flag_and_the_setting_say_more_than_the_size(
    seek_env: Path,
    run: Run,
    fastembed: type[FakeTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write(seek_env, SMALL)
    assert run("--embed", "fastembed")[0] == 0 and embedder_of(seek_env) is not None
    code, out = run("--embed", "none")
    assert code == 0 and embedder_of(seek_env) is None and "search: " not in out
    monkeypatch.setenv("PINQ_SEEK_EMBEDDER", "hashing:16")  # what `index` uses too
    assert run()[0] == 0 and embedder_of(seek_env) == HashingEmbedder(16).identity()
    assert run("--embed", "auto")[0] == 0  # published so: kept
    assert embedder_of(seek_env) == HashingEmbedder(16).identity()


def test_an_embedder_that_was_asked_for_and_cannot_be_built_stops_up(
    seek_env: Path, run: Run, no_fastembed: None
) -> None:
    write(seek_env, SMALL)
    code, out = run("--embed", "fastembed")
    assert code == 2 and '"hybrid" extra' in out and manifest(seek_env) is None


# ----------------------------------------------------------------- what is said and paid


def test_a_providers_embedder_is_named_before_any_text_is_sent(
    seek_env: Path, run: Run, monkeypatch: pytest.MonkeyPatch
) -> None:
    def send(self: Any, texts: Any) -> np.ndarray:
        print("<sent>")
        return np.eye(len(texts), 8, dtype=np.float32)

    monkeypatch.setattr(LiteLLMEmbedder, "embed_documents", send)
    monkeypatch.setenv("PINQ_SEEK_EMBED_API_BASE", "https://embed.example/v1")
    write(seek_env, SMALL)
    code, out = run("--embed", "litellm:openai/e@8")
    assert code == 0, out
    line = out[: out.index("<sent>")].splitlines()[-1]
    assert "openai/e" in line and "embed.example" in line and "3 passages" in line
    assert "charge" in line
    # the choice was made once, for these documents: other ones are not sent without being asked
    write(seek_env, SMALL + 1)
    code, out = run()
    assert code == 0 and "<sent>" not in out and embedder_of(seek_env) is None
    assert "--embed litellm:openai/e@8" in out


def test_nothing_is_downloaded_or_published_for_a_provider_that_refuses(
    seek_env: Path, run: Run, fastembed: type[FakeTextEmbedding], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider is checked first: it is free, and what follows can take minutes."""
    monkeypatch.setenv("LITELLM_API_KEY", "another-key-0123456789")
    write(seek_env, LARGE)
    code, out = run()
    assert code == 2 and "key rejected" in out
    assert "<download>" not in out and manifest(seek_env) is None


# ----------------------------------------------------------------- what is kept


def test_a_collection_searched_by_meaning_stays_so_when_its_documents_change(
    seek_env: Path, run: Run, fastembed: type[FakeTextEmbedding]
) -> None:
    write(seek_env, SMALL)
    assert run("--embed", "fastembed")[0] == 0
    had = embedder_of(seek_env)
    write(seek_env, SMALL + 1)
    assert run()[0] == 0 and embedder_of(seek_env) == had


def test_a_collection_that_can_no_longer_be_searched_by_meaning_is_searched_by_words(
    seek_env: Path,
    run: Run,
    fastembed: type[FakeTextEmbedding],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The service refuses a collection whose embedder it cannot build: every search would fail."""
    write(seek_env, SMALL)
    assert run("--embed", "fastembed")[0] == 0
    monkeypatch.setitem(sys.modules, "fastembed", None)
    code, out = run()
    assert code == 0 and embedder_of(seek_env) is None and "-m pip install fastembed" in out


def test_the_applicability_index_stays_when_search_by_meaning_is_added(
    seek_env: Path, run: Run, fastembed: type[FakeTextEmbedding], gw: FakeGateway
) -> None:
    write(seek_env, SMALL)
    assert run("--format", "dossier")[0] == 0
    before, calls = manifest(seek_env), gw.completions
    assert before is not None and "applies" in before and calls > 0
    assert run("--embed", "fastembed")[0] == 0  # the citing snippets this time
    after = manifest(seek_env)
    assert after is not None and after["applies"]["identity"] == before["applies"]["identity"]
    assert after["applies"]["dense"]["embedder"] == after["retrieval"]["embedder"]
    assert gw.completions == calls  # and no model is asked about the passages again


def test_another_collection_that_is_missing_still_stops_up(seek_env: Path, run: Run) -> None:
    """Requests read every default source: one that is gone would fail in each of them."""
    write(seek_env, SMALL)
    assert run()[0] == 0
    shutil.rmtree(seek_env / "collections" / "local" / "notes")
    (seek_env / "other").mkdir()
    (seek_env / "other" / "a.md").write_text("# A\n\nHerons fish at dusk.\n")
    code, out = run(docs="other")
    assert code == 2 and "local/notes" in out and "pinq-seek index" in out, out
    assert run()[0] == 0  # the folder itself: published again


# ----------------------------------------------------------------- how far it is


def test_a_long_embedding_says_how_much_is_left(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    now = [0.0]
    inner = HashingEmbedder(8)

    class Slow(HashingEmbedder):
        def embed_documents(self, texts: Any) -> np.ndarray:
            now[0] += len(texts) / 8  # 8 passages a second
            return super().embed_documents(texts)

    texts = [f"text {i}" for i in range(3000)]
    paced = cli._Paced(Slow(8), clock=lambda: now[0])
    assert (paced.embed_documents(texts) == inner.embed_documents(texts)).all()
    assert paced.identity() == inner.identity()
    lines = capsys.readouterr().out.splitlines()
    assert "64 of 3,000" in lines[0] and "6 min" in lines[0]
    assert 4 <= len(lines) <= 8  # once a minute, not once a batch
    now[0] = 0.0
    cli._Paced(Slow(8), clock=lambda: now[0]).embed_documents(texts[:100])
    assert capsys.readouterr().out == ""  # a short one says nothing
