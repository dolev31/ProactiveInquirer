"""The PDF extractor (`pinq_service.ingest.pdftext`): one document per page with text, and
every way a PDF can fail, by name.

The fixtures are built here: `make_pdf` writes a minimal valid PDF (one Helvetica text line
per line of each page; `None` for a page with no text), and pypdf's own writer encrypts it
(RC4, which needs no optional dependency).
"""

from __future__ import annotations

import io
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import pypdf
import pytest

from pinq_service.ingest import ExtractError
from pinq_service.ingest.pdftext import EXTRACTOR, extract_pdf, extractor_version
from pinq_service.localdocs import LocalDocsError, rows_from_path

REPO = Path(__file__).resolve().parents[2]


def _escape(text: str) -> bytes:
    return (
        text.encode("latin-1").replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")
    )


def make_pdf(pages: list[str | None]) -> bytes:
    """A minimal PDF: page i shows the lines of pages[i] (no content stream text if None)."""
    n = len(pages)
    kids = b" ".join(b"%d 0 R" % (4 + 2 * i) for i in range(n))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + kids + b"] /Count %d >>" % n,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        lines = [] if text is None else text.split("\n")
        shown = b" ".join(b"(" + _escape(line) + b") Tj 0 -14 Td" for line in lines)
        content = b"BT /F1 12 Tf 72 720 Td " + shown + b" ET" if lines else b""
        objs.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (5 + 2 * i)
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def encrypted(data: bytes, user_password: str) -> bytes:
    writer = pypdf.PdfWriter(clone_from=pypdf.PdfReader(io.BytesIO(data)))
    writer.encrypt(user_password, "owner-password", algorithm="RC4-128")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


THREE = make_pdf(["Page one text\nsecond line (here)", None, "Page three"])


def test_one_document_per_page_with_text_and_the_empty_pages_counted() -> None:
    got = extract_pdf(THREE)
    assert got.n_pages == 3
    assert got.pages == [(1, "Page one text\nsecond line (here)"), (3, "Page three")]
    assert got.empty == [2]


def test_index_rows_are_pages_and_empty_pages_are_reported(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "report.pdf").write_bytes(THREE)
    plan = rows_from_path(tmp_path / "docs")
    assert plan.rows == [
        {
            "id": "report.pdf#p1",
            "title": "report.pdf: page 1",
            "text": "Page one text\nsecond line (here)",
        },
        {"id": "report.pdf#p3", "title": "report.pdf: page 3", "text": "Page three"},
    ]
    assert plan.notes == [("report.pdf", "1 of 3 pages without text: 2")]
    (src,) = plan.sources
    assert src["kind"] == "pdf" and src["n_docs"] == 2
    assert src["extractor"] == EXTRACTOR == "pinq_service.ingest.pdftext"
    assert src["extractor_version"] == extractor_version() == f"1+pypdf-{pypdf.__version__}"


def test_the_same_bytes_give_the_same_pages() -> None:
    assert extract_pdf(THREE) == extract_pdf(bytes(THREE))


@pytest.mark.parametrize("user_password", ["secret", ""])
def test_an_encrypted_pdf_fails_by_name(user_password: str) -> None:
    """No password support, and none for an empty user password either (a permissions-only
    PDF): decrypting AES needs an optional dependency, so whether it worked would depend on
    the environment."""
    with pytest.raises(ExtractError, match="encrypted"):
        extract_pdf(encrypted(THREE, user_password))


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            b"not a pdf at all",
            r"^unreadable PDF \(PdfStreamError\); "
            r"pypdf: invalid pdf header: b'not a'; EOF marker not found$",
        ),
        (
            b"%PDF-1.4\ngarbage\n",
            r"^unreadable PDF \(PdfStreamError\); pypdf: EOF marker not found$",
        ),
        (
            THREE[: len(THREE) // 2],
            r"^unreadable PDF \(PdfStreamError\); pypdf: EOF marker not found$",
        ),
        (b"", r"^unreadable PDF \(EmptyFileError\)$"),
    ],
    ids=["not-a-pdf", "header-only", "truncated", "empty"],
)
def test_an_unreadable_pdf_fails_by_name_with_what_pypdf_logged(data: bytes, message: str) -> None:
    with pytest.raises(ExtractError, match=message):
        extract_pdf(data)


def wrong_startxref(data: bytes) -> bytes:
    """The PDF with its startxref 7 bytes off: pypdf recovers, and logs that it did."""
    return re.sub(rb"startxref\n(\d+)", lambda m: b"startxref\n%d" % (int(m.group(1)) + 7), data)


def test_what_pypdf_logs_while_reading_a_file_is_noted_under_that_file(tmp_path: Path) -> None:
    clean, damaged = extract_pdf(THREE), extract_pdf(wrong_startxref(THREE))
    assert clean.warnings == ()
    assert damaged.pages == clean.pages
    assert damaged.warnings[0] == "incorrect startxref pointer(3)"
    (tmp_path / "damaged.pdf").write_bytes(wrong_startxref(THREE))
    (tmp_path / "one.pdf").write_bytes(wrong_startxref(make_pdf(["One page"])))
    plan = rows_from_path(tmp_path)
    said = "pypdf: " + "; ".join(damaged.warnings)
    assert plan.notes == [
        ("damaged.pdf", f"1 of 3 pages without text: 2; {said}"),
        ("one.pdf", "pypdf: " + "; ".join(extract_pdf(wrong_startxref(make_pdf(["x"]))).warnings)),
    ]


def test_pypdf_warnings_are_this_thread_s_distinct_and_capped_in_the_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    real = pypdf.PageObject.extract_text

    def noisy(self: pypdf.PageObject, *a: object, **k: object) -> str:
        for i in range(8):  # seven distinct messages, one of them twice
            logging.getLogger("pypdf._page").warning("odd glyph %d", i % 7)
        other = threading.Thread(target=logging.getLogger("pypdf").warning, args=("elsewhere",))
        other.start()
        other.join()
        return real(self, *a, **k)

    monkeypatch.setattr(pypdf.PageObject, "extract_text", noisy)
    assert extract_pdf(make_pdf(["x"])).warnings == tuple(f"odd glyph {i}" for i in range(7))
    (tmp_path / "a.pdf").write_bytes(make_pdf(["x"]))
    assert rows_from_path(tmp_path).notes == [
        ("a.pdf", "pypdf: odd glyph 0; odd glyph 1; odd glyph 2; odd glyph 3; odd glyph 4; 2 more")
    ]


def test_the_cli_prints_no_line_from_pypdf_that_names_no_file(tmp_path: Path) -> None:
    """Without a handler of its own, a pypdf warning reaches stderr through logging's last
    resort as a bare line ("EOF marker not found"), naming no file. Run in a fresh process:
    under pytest the root logger has handlers, so that line could never appear here."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "damaged.pdf").write_bytes(wrong_startxref(THREE))
    (docs / "broken.pdf").write_bytes(THREE[: len(THREE) // 2])
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["PINQ_SEEK_TENANTS_FILE"] = str(tmp_path / "tenants.json")
    env["PINQ_SEEK_COLLECTIONS_DIR"] = str(tmp_path / "collections")
    env["PINQ_SEEK_RUNSTORE_DIR"] = str(tmp_path / "runs")
    env["PYTHONPATH"] = str(REPO / "src")
    (tmp_path / "acme.key").write_text("pdf-cli-key-" + "k" * 40)
    pinq = [sys.executable, "-m", "pinq_service.cli"]
    add = ["tenants", "add", "--id", "acme", "--key-file", str(tmp_path / "acme.key")]
    subprocess.run(pinq + add, env=env, check=True, capture_output=True)
    index = ["index", str(docs), "--tenant", "acme", "--name", "d", "--keep-going", "--dry-run"]
    out = subprocess.run(pinq + index, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stderr == ""
    lines = out.stdout.splitlines()
    assert (
        "FAILED, left out: broken.pdf: unreadable PDF (PdfStreamError); pypdf: EOF marker not found"
        in lines
    )
    said = [line for line in lines if "startxref" in line or "EOF marker" in line]
    assert len(said) == 2
    assert said[1].startswith(
        "note: damaged.pdf: 1 of 3 pages without text: 2; pypdf: incorrect startxref pointer(3)"
    )


def test_a_pdf_without_any_text_is_a_scan_and_fails() -> None:
    with pytest.raises(ExtractError, match=r"no extractable text on any of its 2 pages.*OCR"):
        extract_pdf(make_pdf([None, None]))


def test_a_page_that_cannot_be_extracted_fails_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    real = pypdf.PageObject.extract_text

    def flaky(self: pypdf.PageObject, *a: object, **k: object) -> str:
        if self.page_number == 1:
            raise KeyError("/Font")
        return real(self, *a, **k)

    monkeypatch.setattr(pypdf.PageObject, "extract_text", flaky)
    with pytest.raises(ExtractError, match=r"unreadable PDF: page 2 \(KeyError\)"):
        extract_pdf(THREE)


def test_page_text_is_normalised(monkeypatch: pytest.MonkeyPatch) -> None:
    """Line ends become \\n, trailing spaces go, a lone surrogate (a broken ToUnicode map)
    becomes U+FFFD: the store refuses text that is not valid UTF-8."""
    monkeypatch.setattr(pypdf.PageObject, "extract_text", lambda self, *a, **k: " a  \r\nb\ud800\r")
    assert extract_pdf(make_pdf(["x"])).pages == [(1, "a\nb\ufffd")]


def test_without_pypdf_a_pdf_fails_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "pypdf", None)  # import pypdf -> ImportError
    with pytest.raises(ExtractError, match=r"pypdf is not installed.*service"):
        extract_pdf(THREE)
    (tmp_path / "a.pdf").write_bytes(THREE)
    (tmp_path / "b.txt").write_text("text")
    with pytest.raises(LocalDocsError, match=r"a\.pdf: pypdf is not installed"):
        rows_from_path(tmp_path)
    assert [r["id"] for r in rows_from_path(tmp_path, keep_going=True).rows] == ["b.txt"]
