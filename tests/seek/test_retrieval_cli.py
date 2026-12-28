"""`pinq-seek index --embed <spec>`: a hybrid collection from local files, refused before anything
is written when the embedder cannot be built; without `--embed` (and no `PINQ_SEEK_EMBEDDER`)
the collection is BM25 as before. `--sync` counts a change of retrieval as a change."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pinq_service import cli
from pinq_service.retrieval.embedder import HashingEmbedder
from pinq_service.settings import Settings
from pinq_service.sources.base import ToolCall
from pinq_service.sources.hosted import CollectionRegistry, HostedSource

KEY = "embed-key-" + "k" * 40


@pytest.fixture(autouse=True)
def seek_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("PINQ_SEEK_TENANTS_FILE", str(tmp_path / "tenants.json"))
    monkeypatch.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", str(tmp_path / "runs"))
    key = tmp_path / "acme.key"
    key.write_text(KEY)
    assert cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key)]) == 0
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Otters hold hands while they sleep in kelp forests.")
    (docs / "b.md").write_text("# Bees\nBees dance to tell the hive where flowers are.\n")
    return tmp_path


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def manifest(root: Path) -> dict | None:
    return CollectionRegistry(root / "collections").manifest("acme", "notes")


def test_index_without_embed_publishes_bm25_as_before(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(
        capsys, "index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes"
    )
    assert code == 0, err
    m = manifest(seek_env)
    assert m is not None and "retrieval" not in m
    assert "hybrid" not in out


def test_index_embed_publishes_a_hybrid_collection(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes"]
    code, out, err = run(capsys, *argv, "--embed", "hashing:32")
    assert code == 0, err
    m = manifest(seek_env)
    assert m is not None and m["retrieval"]["embedder"] == HashingEmbedder(32).identity()
    assert (seek_env / "collections" / "acme" / "notes" / m["retrieval"]["artifact"]).is_file()
    assert f"hybrid: dense file {m['retrieval']['artifact']}" in out
    reg = CollectionRegistry(seek_env / "collections", embedders=lambda i: HashingEmbedder(32))
    src = HostedSource("hosted:notes", reg.get("acme", "notes"))
    res = src.call(ToolCall(src.name, "search", {"query": "otters sleeping", "k": 1}), timeout_s=5)
    assert [i.doc_id for i in res.items] == ["a.txt"]


@pytest.mark.parametrize("spec", ["nonsense", "litellm:m"])
def test_an_embedder_that_cannot_be_built_publishes_nothing(
    seek_env: Path, capsys: pytest.CaptureFixture[str], spec: str
) -> None:
    argv = ["index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes"]
    code, _, err = run(capsys, *argv, "--embed", spec)
    assert code == 2 and "embedder" in err
    assert manifest(seek_env) is None


def test_a_missing_hybrid_extra_is_named_and_publishes_nothing(
    seek_env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "fastembed", None)  # import fastembed -> ImportError
    argv = ["index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes"]
    code, _, err = run(capsys, *argv, "--embed", "fastembed")
    assert code == 2 and '"hybrid" extra' in err
    assert manifest(seek_env) is None


def test_the_settings_embedder_is_the_default_and_none_turns_it_off(
    seek_env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PINQ_SEEK_EMBEDDER", "hashing:16")
    argv = ["index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes"]
    assert run(capsys, *argv)[0] == 0
    m = manifest(seek_env)
    assert m is not None and m["retrieval"]["embedder"] == HashingEmbedder(16).identity()
    assert run(capsys, *argv, "--embed", "none")[0] == 0
    m = manifest(seek_env)
    assert m is not None and "retrieval" not in m


def test_sync_counts_a_change_of_retrieval_as_a_change(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes", "--sync"]
    assert run(capsys, *argv)[0] == 0
    code, out, _ = run(capsys, *argv)
    assert code == 0 and "no change" in out
    code, out, _ = run(capsys, *argv, "--embed", "hashing:32")
    assert code == 0 and "no change" not in out and "retrieval: bm25 -> hybrid" in out
    assert manifest(seek_env)["retrieval"]["embedder"] == HashingEmbedder(32).identity()
    code, out, _ = run(capsys, *argv, "--embed", "hashing:32")
    assert code == 0 and "no change" in out


def test_dry_run_with_embed_writes_nothing_and_builds_no_embedder(
    seek_env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no(*a: object, **k: object) -> None:
        raise AssertionError("a dry run built an embedder")

    monkeypatch.setattr(cli, "embedder_from_spec", no)
    argv = ["index", str(seek_env / "docs"), "--tenant", "acme", "--name", "notes", "--dry-run"]
    code, out, _ = run(capsys, *argv, "--embed", "fastembed")
    assert code == 0 and "would embed with fastembed" in out
    assert manifest(seek_env) is None


def test_settings_paths_for_embedding_are_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_EMBED_CACHE_DIR", "rel/models")
    s = Settings()
    assert s.embed_cache_dir is not None and s.embed_cache_dir.is_absolute()
    assert s.embedder is None and s.embed_api_base is None and s.embed_api_key_env is None
    assert json.loads(Settings(embedder="fastembed").model_dump_json())["embedder"] == "fastembed"
