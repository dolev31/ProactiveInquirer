"""Local files as hosted-collection rows: what `pinq-seek index <dir|file>` publishes.

The rows are exactly those `collections register` takes (`{"id", "text", "title"?}`), handed
to the same `CollectionRegistry.register`, so a local index is an ordinary hosted collection:
one store format, content-addressed by the sha256 of its canonical docs bytes. The same files
therefore always publish the same collection version, and any change to a file moves it.
Every extractor is a pure function of the file's bytes and its recorded version.

**What is read.** A directory is walked recursively; files are taken in the order of their
POSIX path relative to it (code-point order), so the result does not depend on the file
system's listing order. Not read: anything whose relative path has a component starting with
"." (hidden files, `.git/`; listed in `IndexPlan.hidden` by that component), symlinks (never
followed, so nothing outside the directory is read) and files with other extensions (both in
`IndexPlan.skipped`). A single file may be given instead of a directory.

**How files become documents** (one row per document; the store then windows each document
into evidence units of at most `unit_chars` characters, cut at whitespace, exactly as it
does for registered collections):

- `.txt`: one document per file. id and title: the relative path (`notes/a.txt`). UTF-8;
  `\\r\\n` and `\\r` become `\\n` (also for `.md` and `.jsonl`).
- `.md` / `.markdown`: one document per section. A section starts at an ATX heading line
  (`#` to `######`, a space, then text) outside a fenced code block (``` or ~~~); text before
  the first heading is a section of its own. Sections with no text are dropped; the rest are
  numbered from 1 in file order: id `<path>#<n>`, title `<path>: <heading>` (`<path>` for
  the text before the first heading). The heading line is not part of the text.
- `.jsonl`: one document per non-blank line, an object `{"id", "text", "title"?, "uri"?}`,
  taken as given (the ids are the caller's).
- `.html` / `.htm`: one document per section, numbered as for markdown (`<path>#<n>`, title
  `<path>: <heading>`); the text before the first heading is titled `<path>: <title>` when
  the page has a `<title>`, else `<path>`. Decoding, what is dropped (scripts, styles,
  navigation, forms, page header/footer/sidebar, comments, ...) and how lists, tables and
  `pre` become lines: `pinq_service.ingest.htmltext`.
- `.pdf`: one document per page with text: id `<path>#p<n>`, title `<path>: page <n>` (n
  from 1, the page's position in the file). `pinq_service.ingest.pdftext`; pages without
  text, and what pypdf logged while reading the file, are in its `IndexPlan.notes` entry.

Text is stripped of surrounding whitespace; a document with no text is dropped. Ids must be
unique across the whole collection.

**Provenance.** Each file read gives a source record (`IndexPlan.sources`; fields in
`pinq_service.ingest.manifest`) with its sha256, size, kind, extractor and extractor version
and document count; a file without text is recorded with `n_docs` 0 and noted.

**Failures are per file and never silent.** A file that cannot be read or decoded (not UTF-8,
an undecodable HTML charset, a bad JSONL line, an encrypted, damaged or text-less PDF) is a
failure with its reason. `rows_from_path` raises `LocalDocsError` listing every failure
(`.failures`), unless `keep_going`: then the failed files are in `IndexPlan.failed`, absent
from the rows and the sources.

Not supported: OCR (a scanned PDF fails), password-protected PDFs, DOCX and other formats
(skipped and listed).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pinq_service.ingest import ExtractError, htmltext, pdftext
from pinq_service.ingest.manifest import source_record
from pinq_service.models import COLLECTION_PATTERN

TEXT_SUFFIXES = (".txt",)
MD_SUFFIXES = (".md", ".markdown")
JSONL_SUFFIXES = (".jsonl",)
HTML_SUFFIXES = (".html", ".htm")
PDF_SUFFIXES = (".pdf",)
SUFFIXES = TEXT_SUFFIXES + MD_SUFFIXES + JSONL_SUFFIXES + HTML_SUFFIXES + PDF_SUFFIXES
KINDS = {
    **dict.fromkeys(TEXT_SUFFIXES, "txt"),
    **dict.fromkeys(MD_SUFFIXES, "md"),
    **dict.fromkeys(JSONL_SUFFIXES, "jsonl"),
    **dict.fromkeys(HTML_SUFFIXES, "html"),
    **dict.fromkeys(PDF_SUFFIXES, "pdf"),
}
SUPPORTED = ".txt, .md, .markdown, .jsonl, .html, .htm or .pdf"
EXTRACTOR = "pinq_service.localdocs"  # txt, md, jsonl: f"{EXTRACTOR}.{kind}"
VERSION = "1"  # bump whenever some input's txt/md/jsonl output changes
PAGES_SHOWN = 20  # page numbers listed in a note about pages without text

_HEADING = re.compile(r"^ {0,3}#{1,6}[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_NAME = re.compile(COLLECTION_PATTERN)


class LocalDocsError(ValueError):
    """The input cannot be indexed; the message names the file(s). `failures`: (path,
    reason) of each file that failed, when that is why."""

    def __init__(self, message: str, failures: list[tuple[str, str]] | None = None) -> None:
        super().__init__(message)
        self.failures = list(failures or [])


@dataclass
class IndexPlan:
    rows: list[dict[str, Any]] = field(default_factory=list)
    files: int = 0  # files that contributed documents
    skipped: list[str] = field(default_factory=list)  # other extensions and symlinks
    sources: list[dict[str, Any]] = field(default_factory=list)  # one per file read, path order
    failed: list[tuple[str, str]] = field(default_factory=list)  # (path, reason), keep_going
    notes: list[tuple[str, str]] = field(default_factory=list)  # (path, note): no text, pages
    hidden: list[str] = field(default_factory=list)  # hidden entries not read (".git/")


def split_md(text: str) -> list[tuple[str, str]]:
    """(heading, text) per non-empty section; heading "" for text before the first one."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    fence = ""
    for line in text.split("\n"):
        m = _FENCE.match(line)
        if m and (not fence or m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence)):
            fence = "" if fence else m.group(1)
        heading = None if fence or m else _HEADING.match(line)
        if heading and heading.group(1).strip():
            sections.append((heading.group(1).strip(), []))
        else:
            sections[-1][1].append(line)
    out = [(h, "\n".join(lines).strip()) for h, lines in sections]
    return [(h, body) for h, body in out if body]


def _utf8(data: bytes) -> str:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ExtractError("not UTF-8 text") from None
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _sections(rel: str, sections: list[tuple[str, str]], untitled: str) -> list[dict[str, Any]]:
    return [
        {"id": f"{rel}#{i}", "title": f"{rel}: {h}" if h else untitled, "text": body}
        for i, (h, body) in enumerate(sections, start=1)
    ]


def _pdf_note(pdf: pdftext.PdfText) -> str | None:
    parts = []
    if pdf.empty:
        shown = ", ".join(map(str, pdf.empty[:PAGES_SHOWN]))
        more = ", ..." if len(pdf.empty) > PAGES_SHOWN else ""
        parts.append(f"{len(pdf.empty)} of {pdf.n_pages} pages without text: {shown}{more}")
    if pdf.warnings:
        parts.append(pdftext.said(pdf.warnings))
    return "; ".join(parts) or None


def extract(kind: str, data: bytes, rel: str) -> tuple[list[dict[str, Any]], str | None, str, str]:
    """(rows, note, extractor, extractor_version) of one file's bytes; ExtractError."""
    note = None
    if kind == "jsonl":
        rows = []
        for n, line in enumerate(_utf8(data).split("\n"), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ExtractError(f"line {n} is not JSON") from None
            if not isinstance(row, dict):
                raise ExtractError(f"line {n} is not a JSON object")
            rows.append(row)
    elif kind == "txt":
        body = _utf8(data).strip()
        rows = [{"id": rel, "title": rel, "text": body}] if body else []
    elif kind == "md":
        rows = _sections(rel, split_md(_utf8(data)), rel)
    elif kind == "html":
        page = htmltext.extract_html(htmltext.decode_html(data))
        rows = _sections(rel, page.sections, f"{rel}: {page.title}" if page.title else rel)
        return rows, note, htmltext.EXTRACTOR, htmltext.VERSION
    else:
        pdf = pdftext.extract_pdf(data)
        rows = [{"id": f"{rel}#p{n}", "title": f"{rel}: page {n}", "text": t} for n, t in pdf.pages]
        return rows, _pdf_note(pdf), pdftext.EXTRACTOR, pdftext.extractor_version()
    return rows, note, f"{EXTRACTOR}.{kind}", VERSION


def _walk(root: Path) -> tuple[list[tuple[str, Path]], list[str], list[str]]:
    """(relative path, file) to read, in path order; the relative paths skipped; the hidden
    entries (first hidden component) not read."""
    take: list[tuple[str, Path]] = []
    skipped: list[str] = []
    hidden: set[str] = set()
    for p in root.rglob("*"):
        parts = p.relative_to(root).parts
        rel = "/".join(parts)
        at = next((i for i, part in enumerate(parts) if part.startswith(".")), None)
        if at is not None:
            is_dir = at < len(parts) - 1 or (p.is_dir() and not p.is_symlink())
            hidden.add("/".join(parts[: at + 1]) + ("/" if is_dir else ""))
            continue
        if p.is_symlink():
            skipped.append(rel)
        elif p.is_file():
            if p.suffix.lower() in SUFFIXES:
                take.append((rel, p))
            else:
                skipped.append(rel)
    # rglob does not descend into symlinked directories; a symlinked directory is listed
    return sorted(take), sorted(skipped), sorted(hidden)


def _failure_message(failures: list[tuple[str, str]]) -> str:
    if len(failures) == 1:
        return f"{failures[0][0]}: {failures[0][1]}"
    listed = "; ".join(f"{rel}: {why}" for rel, why in failures)
    return f"{len(failures)} files cannot be indexed: {listed}"


def rows_from_path(path: Path, *, keep_going: bool = False) -> IndexPlan:
    """The rows `pinq-seek index` publishes for `path` (a directory or one file), with a
    source record per file read. A file that fails raises LocalDocsError (every failure
    listed) unless `keep_going`, which leaves it out and lists it in `failed`."""
    if not path.exists():
        raise LocalDocsError(f"{path}: not found")
    if path.is_dir():
        files, skipped, hidden = _walk(path)
    elif path.suffix.lower() in SUFFIXES:
        files, skipped, hidden = [(path.name, path)], [], []
    else:
        raise LocalDocsError(f"{path.name}: not a {SUPPORTED} file")
    plan = IndexPlan(skipped=skipped, hidden=hidden)
    seen: dict[str, str] = {}
    for rel, p in files:
        kind = KINDS[p.suffix.lower()]
        try:
            data = p.read_bytes()
            rows, note, extractor, version = extract(kind, data, rel)
        except ExtractError as e:
            plan.failed.append((rel, str(e)))
            continue
        except OSError as e:
            plan.failed.append((rel, f"cannot be read ({type(e).__name__})"))
            continue
        for row in rows:
            doc_id = row.get("id")
            if isinstance(doc_id, str) and doc_id in seen:
                raise LocalDocsError(
                    f"document id {doc_id!r} appears twice ({seen[doc_id]} and {rel})"
                )
            if isinstance(doc_id, str):
                seen[doc_id] = rel
        plan.rows.extend(rows)
        plan.files += bool(rows)
        plan.sources.append(source_record(rel, data, kind, extractor, version, len(rows)))
        if note or not rows:
            plan.notes.append((rel, note or "no text"))
    if plan.failed and not keep_going:
        raise LocalDocsError(_failure_message(plan.failed), plan.failed)
    if not plan.rows:
        failed = f"; {_failure_message(plan.failed)}" if plan.failed else ""
        raise LocalDocsError(
            f"{path}: no documents with text in {SUPPORTED} files{failed}. Put at least one such "
            "file there (Word, PowerPoint and images are not read: convert them first)",
            plan.failed,
        )
    return plan


def collection_name_for(path: Path) -> str | None:
    """A collection name from a directory's name or a file's stem, or None when none fits."""
    stem = path.name if path.is_dir() or not path.suffix else path.stem
    name = re.sub(r"[^a-z0-9_-]+", "-", stem.lower())
    name = re.sub(r"^[^a-z0-9]+", "", name)[:64].rstrip("-_")
    return name if _NAME.fullmatch(name) else None
