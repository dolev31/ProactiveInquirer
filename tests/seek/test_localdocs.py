"""`pinq-seek index`: local files (txt, md, jsonl) into a hosted collection, deterministically."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pinq_service import cli
from pinq_service.localdocs import LocalDocsError, collection_name_for, rows_from_path, split_md
from pinq_service.sources.hosted import CollectionRegistry
from pinq_service.tenants import TenantRegistry

KEY = "index-key-" + "k" * 40


@pytest.fixture(autouse=True)
def seek_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("PINQ_SEEK_TENANTS_FILE", str(tmp_path / "tenants.json"))
    monkeypatch.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", str(tmp_path / "runs"))
    return tmp_path


def add_tenant(tmp_path: Path, tenant: str = "acme") -> None:
    key = tmp_path / f"{tenant}.key"
    key.write_text(KEY + tenant)
    assert cli.main(["tenants", "add", "--id", tenant, "--key-file", str(key)]) == 0


def docs_dir(tmp_path: Path) -> Path:
    d = tmp_path / "My Notes"
    (d / "guide").mkdir(parents=True)
    (d / "guide" / "setup.md").write_text(
        "Intro before any heading.\n\n# Setup\nInstall it.\r\n\n"
        "```bash\n# not a heading: inside a fence\npip install x\n```\n"
        "## Configure\nSet PINQ_SEEK_PROFILE.\n\n## Empty\n\n"
    )
    (d / "a.txt").write_text("Alpha paragraph one.\n\nAlpha paragraph two.\n")
    (d / "rows.jsonl").write_text(json.dumps({"id": "faq-1", "text": "A question."}) + "\n")
    (d / "image.png").write_bytes(b"\x89PNG")
    (d / ".hidden.md").write_text("# secret\nnot indexed\n")
    (d / ".git").mkdir()
    (d / ".git" / "HEAD.txt").write_text("ref")
    return d


# ----------------------------------------------------------------- chunking


def test_markdown_splits_at_headings_outside_code_fences() -> None:
    text = "pre\n# A\na1\n```\n# fenced\n```\n## B\nb1\n### \n#nospace\n"
    assert split_md(text) == [
        ("", "pre"),
        ("A", "a1\n```\n# fenced\n```"),
        ("B", "b1\n### \n#nospace"),
    ]


def test_a_directory_becomes_rows_in_path_order(tmp_path: Path) -> None:
    plan = rows_from_path(docs_dir(tmp_path))
    assert [r["id"] for r in plan.rows] == [
        "a.txt",
        "guide/setup.md#1",
        "guide/setup.md#2",
        "guide/setup.md#3",
        "faq-1",
    ]
    by = {r["id"]: r for r in plan.rows}
    assert by["a.txt"] == {
        "id": "a.txt",
        "title": "a.txt",
        "text": "Alpha paragraph one.\n\nAlpha paragraph two.",
    }
    assert by["guide/setup.md#1"]["title"] == "guide/setup.md"
    assert by["guide/setup.md#2"]["title"] == "guide/setup.md: Setup"
    assert "\r" not in by["guide/setup.md#2"]["text"]
    assert "# not a heading" in by["guide/setup.md#2"]["text"]
    assert by["guide/setup.md#3"]["title"] == "guide/setup.md: Configure"
    assert plan.files == 3
    assert plan.skipped == ["image.png"]  # hidden files and directories are not listed


def test_a_symlink_is_never_followed(tmp_path: Path) -> None:
    d = tmp_path / "d"
    d.mkdir()
    (d / "ok.txt").write_text("fine")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside the directory")
    (d / "link.txt").symlink_to(outside)
    plan = rows_from_path(d)
    assert [r["id"] for r in plan.rows] == ["ok.txt"] and plan.skipped == ["link.txt"]


def test_bad_inputs_name_the_file(tmp_path: Path) -> None:
    d = tmp_path / "d"
    d.mkdir()
    (d / "bad.txt").write_bytes(b"\xff\xfe not utf-8")
    with pytest.raises(LocalDocsError, match="bad.txt.*UTF-8"):
        rows_from_path(d)
    (d / "bad.txt").unlink()
    with pytest.raises(LocalDocsError, match=r"no documents with text in \.txt, \.md, .*\.pdf"):
        rows_from_path(d)
    (d / "x.jsonl").write_text('{"id": "a", "text": "t"}\n{broken\n')
    with pytest.raises(LocalDocsError, match="x.jsonl: line 2"):
        rows_from_path(d)
    (d / "x.jsonl").write_text('{"id": "a.txt", "text": "t"}\n')
    (d / "a.txt").write_text("clash")
    with pytest.raises(LocalDocsError, match="'a.txt'.*twice"):
        rows_from_path(d)
    with pytest.raises(LocalDocsError, match="not found"):
        rows_from_path(tmp_path / "missing")


def test_the_collection_name_is_derived_from_the_path() -> None:
    assert collection_name_for(Path("/x/My Notes")) == "my-notes"
    assert collection_name_for(Path("/x/wiki.jsonl")) == "wiki"
    assert collection_name_for(Path("/x/___")) is None


# ----------------------------------------------------------------- the command


def test_index_publishes_a_searchable_content_addressed_collection(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_tenant(seek_env)
    d = docs_dir(seek_env)
    capsys.readouterr()
    assert cli.main(["index", str(d), "--tenant", "acme"]) == 0
    out = capsys.readouterr().out
    assert "acme/my-notes" in out and "5 docs from 3 files" in out and "image.png" in out
    registry = CollectionRegistry(seek_env / "collections")
    coll = registry.get("acme", "my-notes")
    first = coll.manifest["sha256"]
    hits = coll.retriever.search("PINQ_SEEK_PROFILE configure", 1)
    assert hits[0].doc_id == "guide/setup.md#3"
    t = TenantRegistry(seek_env / "tenants.json").authenticate(KEY + "acme")
    assert t is not None and t.collections == ("my-notes",)
    # the same files publish the same docs bytes (content-addressed); a change moves it
    assert cli.main(["index", str(d), "--tenant", "acme"]) == 0
    assert (
        CollectionRegistry(seek_env / "collections").get("acme", "my-notes").manifest["sha256"]
        == first
    )
    (d / "a.txt").write_text("Changed.\n")
    assert cli.main(["index", str(d), "--tenant", "acme", "--name", "my-notes"]) == 0
    assert (
        CollectionRegistry(seek_env / "collections").get("acme", "my-notes").manifest["sha256"]
        != first
    )


def test_index_of_a_jsonl_file_equals_collections_register(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    add_tenant(seek_env)
    f = seek_env / "wiki.jsonl"
    f.write_text(
        "\n".join(json.dumps({"id": f"d{i}", "text": f"document {i}"}) for i in range(3)) + "\n"
    )
    assert cli.main(["index", str(f), "--tenant", "acme"]) == 0
    assert (
        cli.main(["collections", "register", "--tenant", "acme", "--name", "w2", "--file", str(f)])
        == 0
    )
    registry = CollectionRegistry(seek_env / "collections")
    assert (
        registry.get("acme", "wiki").manifest["sha256"]
        == registry.get("acme", "w2").manifest["sha256"]
    )


def test_index_refusals_are_operator_messages(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = docs_dir(seek_env)
    assert cli.main(["index", str(d), "--tenant", "acme"]) == 2
    assert "tenants file not found" in capsys.readouterr().err
    add_tenant(seek_env, "other")
    capsys.readouterr()
    assert cli.main(["index", str(d), "--tenant", "acme"]) == 2
    assert "unknown tenant" in capsys.readouterr().err
    assert not (seek_env / "collections" / "acme").exists()
    add_tenant(seek_env)
    capsys.readouterr()
    under = seek_env / "___"
    under.mkdir()
    (under / "a.txt").write_text("x")
    assert cli.main(["index", str(under), "--tenant", "acme"]) == 2
    assert "--name" in capsys.readouterr().err
    assert not (seek_env / "collections" / "acme").exists()
