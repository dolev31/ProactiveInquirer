"""`pinq-seek index` over HTML and PDF, with provenance: `--sync`, `--dry-run`, `--keep-going`.

A sync compares the files found with the published version's `sources`, reports every path
as added, changed, removed or unchanged, and publishes only when the docs sha256 differs.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pypdf
import pytest
from tests.seek.test_ingest_pdf import THREE, make_pdf
from tests.seek.test_localdocs import docs_dir

from pinq_service import cli
from pinq_service.ingest import pdftext
from pinq_service.sources.hosted import CollectionRegistry
from pinq_service.tenants import TenantRegistry

KEY = "sync-key-" + "k" * 40
# The docs sha of test_localdocs.docs_dir, recorded before sources existed:
# txt, md and jsonl files publish the same documents they did.
DOCS_DIR_SHA = (
    "4fa27c6ce636e8a659441be0f1f2c7d83f634d4b54a4639cf27c3f19d9339d2e"  # pragma: allowlist secret
)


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
    return tmp_path


def corpus(root: Path) -> Path:
    d = root / "kb"
    (d / "web").mkdir(parents=True)
    (d / "a.txt").write_text("Alpha is the first letter.\n")
    (d / "old.txt").write_text("An old note about zeppelins.\n")
    (d / "notes.md").write_text("# Setup\nInstall the widget.\n")
    (d / "web" / "page.html").write_text(
        "<html><head><title>Page T</title><script>nope()</script></head><body>"
        "<nav>Home</nav><p>Intro about gardens.</p><h2>Care</h2><p>Water the ferns.</p>"
    )
    (d / "report.pdf").write_bytes(THREE)
    return d


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def published(root: Path, name: str = "kb") -> dict | None:
    return CollectionRegistry(root / "collections").manifest("acme", name)


def search(root: Path, query: str, name: str = "kb") -> list[str]:
    coll = CollectionRegistry(root / "collections").get("acme", name)
    return [u.doc_id for u in coll.retriever.search(query, 3)]


# ----------------------------------------------------------------- new types, provenance


def test_index_publishes_html_and_pdf_with_a_source_per_file(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = corpus(seek_env)
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme")
    assert code == 0
    assert "indexed acme/kb: 7 docs from 5 files" in out
    assert "note: report.pdf: 1 of 3 pages without text: 2" in out
    m = published(seek_env)
    assert m is not None
    assert [(s["path"], s["kind"], s["n_docs"]) for s in m["sources"]] == [
        ("a.txt", "txt", 1),
        ("notes.md", "md", 1),
        ("old.txt", "txt", 1),
        ("report.pdf", "pdf", 2),
        ("web/page.html", "html", 2),
    ]
    by = {s["path"]: s for s in m["sources"]}
    assert by["web/page.html"]["extractor"] == "pinq_service.ingest.htmltext"
    assert by["report.pdf"]["extractor_version"] == f"1+pypdf-{pypdf.__version__}"
    assert by["a.txt"]["extractor"] == "pinq_service.localdocs.txt"
    assert by["a.txt"]["bytes"] == len("Alpha is the first letter.\n")
    assert search(seek_env, "ferns")[0] == "web/page.html#2"
    assert search(seek_env, "Page three")[0] == "report.pdf#p3"
    coll = CollectionRegistry(seek_env / "collections").get("acme", "kb")
    titles = {u.doc_id: u.title for u in coll.retriever.search("gardens ferns", 5)}
    assert titles["web/page.html#1"] == "web/page.html: Page T"
    assert titles["web/page.html#2"] == "web/page.html: Care"


def test_txt_md_jsonl_publish_the_documents_they_did(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = docs_dir(seek_env)
    assert run(capsys, "index", str(d), "--tenant", "acme")[0] == 0
    m = published(seek_env, "my-notes")
    assert m is not None and m["sha256"] == DOCS_DIR_SHA and m["n_docs"] == 5
    assert [s["path"] for s in m["sources"]] == ["a.txt", "guide/setup.md", "rows.jsonl"]


def test_the_same_files_publish_the_same_sha_in_any_listing_order(
    seek_env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    d = corpus(seek_env)
    assert run(capsys, "index", str(d), "--tenant", "acme")[0] == 0
    first = published(seek_env)
    real = Path.rglob

    def shuffled(self: Path, pattern: str):  # noqa: ANN202
        found = list(real(self, pattern))
        random.Random(7).shuffle(found)
        return iter(found)

    monkeypatch.setattr(Path, "rglob", shuffled)
    assert run(capsys, "index", str(d), "--tenant", "acme")[0] == 0
    again = published(seek_env)
    assert first is not None and again is not None
    assert again["sha256"] == first["sha256"] and again["sources"] == first["sources"]


# ----------------------------------------------------------------- failures


def failing(root: Path) -> Path:
    d = corpus(root)
    (d / "bad.htm").write_bytes(b"<p>caf\xe9")
    (d / "scan.pdf").write_bytes(make_pdf([None, None]))
    return d


def test_a_file_that_fails_fails_the_index_by_name_and_publishes_nothing(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys, "index", str(failing(seek_env)), "--tenant", "acme")
    assert code == 2
    assert "2 files cannot be indexed; nothing was published" in err and "--keep-going" in err
    assert "  bad.htm: not UTF-8 and declares no charset" in err
    assert "  scan.pdf: no extractable text on any of its 2 pages" in err and "OCR" in err
    assert published(seek_env) is None
    t = TenantRegistry(seek_env / "tenants.json").authenticate(KEY)
    assert t is not None and t.collections == ()


def test_keep_going_publishes_the_others_and_names_the_failed(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "index", str(failing(seek_env)), "--tenant", "acme", "--keep-going")
    assert code == 0
    assert "FAILED, left out: bad.htm: not UTF-8 and declares no charset" in out
    assert "FAILED, left out: scan.pdf: no extractable text" in out
    m = published(seek_env)
    assert m is not None and m["n_docs"] == 7
    assert {s["path"] for s in m["sources"]} == {
        "a.txt",
        "notes.md",
        "old.txt",
        "report.pdf",
        "web/page.html",
    }


def test_files_without_text_hidden_and_skipped_files_are_listed(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = corpus(seek_env)
    (d / "empty.txt").write_text("  \n")
    (d / "image.png").write_bytes(b"\x89PNG")
    (d / ".git").mkdir()
    (d / ".git" / "HEAD").write_text("ref")
    (d / ".env").write_text("SECRET=1")
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme")
    assert code == 0
    assert "note: empty.txt: no text" in out
    assert "skipped 1 (unsupported type, or a symlink): image.png" in out
    assert "not read (hidden): .env, .git/" in out
    m = published(seek_env)
    assert m is not None
    assert {s["path"]: s["n_docs"] for s in m["sources"]}["empty.txt"] == 0


# ----------------------------------------------------------------- dry run and sync


def test_dry_run_writes_nothing(seek_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = corpus(seek_env)
    tenants = (seek_env / "tenants.json").read_bytes()
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--dry-run")
    assert code == 0
    assert "dry run: would publish acme/kb: 7 docs from 5 files, sha256 " in out
    assert "(acme/kb is not registered); nothing written" in out
    assert "  report.pdf  pdf  2 docs" in out
    assert not (seek_env / "collections").exists()
    assert (seek_env / "tenants.json").read_bytes() == tenants


def test_sync_reports_each_file_and_publishes_only_a_change(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = corpus(seek_env)
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--sync")
    assert code == 0
    assert "sync acme/kb: 5 added, 0 changed, 0 removed, 0 unchanged" in out
    assert "acme/kb is not registered: every file is added" in out
    first = published(seek_env)
    assert first is not None
    manifest = seek_env / "collections" / "acme" / "kb" / "manifest.json"
    before = (manifest.read_bytes(), manifest.stat().st_ino)

    # nothing changed: nothing written
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--sync")
    assert code == 0
    assert "sync acme/kb: 0 added, 0 changed, 0 removed, 5 unchanged" in out
    assert f"no change: acme/kb is already sha256 {first['sha256']} (nothing written)" in out
    assert (manifest.read_bytes(), manifest.stat().st_ino) == before

    # a change, an addition and a deletion; the dry run reports them and writes nothing
    (d / "a.txt").write_text("Alpha, revised.\n")
    (d / "new.md").write_text("# Kites\nKites fly in wind.\n")
    (d / "old.txt").unlink()
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--sync", "--dry-run")
    assert code == 0
    assert "sync acme/kb: 1 added, 1 changed, 1 removed, 3 unchanged" in out
    for line in (
        "  added      new.md (1 docs)",
        "  changed    a.txt (bytes; 1 docs)",
        "  removed    old.txt (1 docs)",
        "  unchanged  notes.md",
        "  unchanged  report.pdf",
        "  unchanged  web/page.html",
    ):
        assert line in out
    assert "dry run: would publish acme/kb: 7 docs from 5 files" in out
    assert (manifest.read_bytes(), manifest.stat().st_ino) == before
    assert search(seek_env, "zeppelins") == ["old.txt"]

    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--sync")
    assert code == 0
    assert f"(was sha256 {first['sha256']})" in out
    m = published(seek_env)
    assert m is not None and m["sha256"] != first["sha256"]
    assert [s["path"] for s in m["sources"]] == [
        "a.txt",
        "new.md",
        "notes.md",
        "report.pdf",
        "web/page.html",
    ]
    # deleting a file and syncing removes its documents
    assert "old.txt" not in search(seek_env, "zeppelins")
    assert search(seek_env, "kites wind")[0] == "new.md#1"


def test_sync_names_an_extractor_change_and_still_publishes_only_a_docs_change(
    seek_env: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    d = corpus(seek_env)
    assert run(capsys, "index", str(d), "--tenant", "acme")[0] == 0
    monkeypatch.setattr(pdftext, "VERSION", "2")
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--sync")
    assert code == 0
    v = pypdf.__version__
    assert f"  changed    report.pdf (extractor 1+pypdf-{v} -> 2+pypdf-{v}; 2 docs)" in out
    assert "no change: acme/kb is already sha256" in out  # same documents: not republished


def test_sync_against_a_version_without_sources(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = seek_env / "rows.jsonl"
    rows.write_text(json.dumps({"id": "r1", "text": "registered row"}) + "\n")
    code = run(
        capsys, "collections", "register", "--tenant", "acme", "--name", "kb", "--file", str(rows)
    )[0]
    assert code == 0
    code, out, _ = run(capsys, "index", str(corpus(seek_env)), "--tenant", "acme", "--sync")
    assert code == 0
    assert "acme/kb has no source manifest: every file counts as added" in out
    m = published(seek_env)
    assert m is not None and len(m["sources"]) == 5


def test_sync_with_keep_going_says_a_failed_file_s_documents_go(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = corpus(seek_env)
    assert run(capsys, "index", str(d), "--tenant", "acme")[0] == 0
    (d / "web" / "page.html").write_bytes(b"<p>caf\xe9")
    code, out, err = run(capsys, "index", str(d), "--tenant", "acme", "--sync")
    assert code == 2 and "web/page.html: not UTF-8" in err
    code, out, _ = run(capsys, "index", str(d), "--tenant", "acme", "--sync", "--keep-going")
    assert code == 0
    assert (
        "  removed    web/page.html (2 docs; FAILED: not UTF-8 and declares no charset "
        "(<meta charset>); its documents are left out)" in out
    )
    m = published(seek_env)
    assert m is not None and "web/page.html" not in {s["path"] for s in m["sources"]}


def test_index_exit_codes(seek_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    d = corpus(seek_env)
    assert run(capsys, "index", str(d), "--tenant", "nobody")[0] == 2
    assert run(capsys, "index", str(seek_env / "missing"), "--tenant", "acme")[0] == 2
    (seek_env / "doc.docx").write_bytes(b"PK")
    code, _, err = run(capsys, "index", str(seek_env / "doc.docx"), "--tenant", "acme")
    assert code == 2 and "not a .txt, .md, .markdown, .jsonl, .html, .htm or .pdf file" in err
