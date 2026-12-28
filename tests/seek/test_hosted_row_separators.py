"""Hosted rows are separated by "\\n" and by nothing else.

`register` writes one canonical-JSON row per line with "\\n" terminators. `json.dumps(...,
ensure_ascii=False)` escapes every control character below U+0020 (so "\\n", "\\r", U+000B,
U+000C and U+001C..U+001E never appear raw inside a row) but leaves U+0085, U+2028 and U+2029
raw. `str.splitlines()` splits on all of them, so a collection with ONE document holding one of
those three could not be loaded: the row was cut in two and the whole collection failed with
`malformed row: JSONDecodeError`. These tests pin the loader to "\\n" only, and pin the rest of
the loader's behaviour (what is and is not a malformed row, the sha256 of what `register`
writes) so the fix changes nothing else.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from pinq_service.canon import canonical
from pinq_service.evidence import split_windows
from pinq_service.sources.base import SourceError, ToolCall
from pinq_service.sources.hosted import CollectionRegistry, HostedSource

# Every character `str.splitlines()` splits on that a document can hold, plus "\n" itself and
# the "\r\n" pair. `RAW` are the ones JSON leaves unescaped in the docs file.
RAW = ("\x85", "\u2028", "\u2029")
SEPARATORS = [
    pytest.param("\x85", id="U+0085"),
    pytest.param("\u2028", id="U+2028"),
    pytest.param("\u2029", id="U+2029"),
    pytest.param("\x0b", id="U+000B"),
    pytest.param("\x0c", id="U+000C"),
    pytest.param("\x1c", id="U+001C"),
    pytest.param("\x1d", id="U+001D"),
    pytest.param("\x1e", id="U+001E"),
    pytest.param("\r", id="CR"),
    pytest.param("\r\n", id="CRLF"),
    pytest.param("\n", id="LF"),
]


def _rows_with(c: str) -> list[dict[str, str]]:
    """Documents with `c` in the text, the title, the id and the uri, between two plain ones.
    Each carries a token (`needleN`) that is unique to it, placed AFTER the character."""
    return [
        {"id": "plain-before", "title": "Before", "text": "plain needle0 first"},
        {"id": "in-text", "title": "T1", "text": f"head{c}needle1{c}tail"},
        {"id": "in-title", "title": f"Ti{c}word2", "text": "body needle2"},
        {"id": f"in{c}id", "title": "T3", "text": "body needle3"},
        {"id": "in-uri", "title": "T4", "text": "body needle4", "uri": f"https://x/{c}4"},
        {"id": c, "title": "T5", "text": "body needle5"},  # the id IS the character
        {"id": "many", "text": c.join(["w", "x", "needle6", "y"]) + c},  # text ends with it
        {"id": "plain-after", "title": "After", "text": "plain needle7 last"},
    ]


def _search(coll: Any, query: str, k: int = 3) -> list:
    src = HostedSource("hosted:c", coll)
    return list(src.call(ToolCall(src.name, "search", {"query": query, "k": k}), timeout_s=5).items)


def _expected_units(rows: list[dict[str, str]], unit_chars: int) -> set[tuple[str, str, str, str]]:
    out = set()
    for r in rows:
        title, text = canonical(r.get("title") or ""), canonical(r["text"])
        for a, b in split_windows(text, unit_chars):
            out.add((r["id"], f"{a}:{b}", title, text[a:b]))
    return out


def _loaded_units(coll: Any) -> list[tuple[str, str, str, str]]:
    return [(u.doc_id, u.span, u.title, u.text) for u in coll.retriever._units]


def _publish_raw(root: Path, tenant: str, name: str, data: bytes) -> None:
    """A collection whose docs file is exactly `data`, with a manifest that matches it (so the
    sha256 check passes and only the loader's reading of the rows is tested)."""
    sha = hashlib.sha256(data).hexdigest()
    d = root / tenant / name
    d.mkdir(parents=True)
    (d / f"docs-{sha}.jsonl").write_bytes(data)
    manifest = {
        "name": name,
        "n_docs": data.count(b"\n"),
        "sha256": sha,
        "created_at": "2026-12-05T00:00:00+00:00",
        "docs": f"docs-{sha}.jsonl",
    }
    (d / "manifest.json").write_text(json.dumps(manifest, sort_keys=True))


def _line(row: dict[str, str]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


GOOD = [{"id": "a", "text": "alpha needle1"}, {"id": "b", "title": "B", "text": "beta needle2"}]


# ------------------------------------------------------------- a separator in a document


@pytest.mark.parametrize("c", SEPARATORS)
def test_every_document_loads_and_round_trips_whatever_separator_it_holds(
    c: str, tmp_path: Path
) -> None:
    rows = _rows_with(c)
    reg = CollectionRegistry(tmp_path, unit_chars=1200)
    manifest = reg.register("acme", "c", rows)
    assert manifest["n_docs"] == len(rows)
    coll = reg.get("acme", "c")  # before the fix: SourceError "malformed row: JSONDecodeError"
    assert _loaded_units(coll)
    assert set(_loaded_units(coll)) == _expected_units(rows, 1200)
    assert len(_loaded_units(coll)) == len(rows)  # one window each: none lost, none doubled
    assert {u[0] for u in _loaded_units(coll)} == {r["id"] for r in rows}  # ids exact, raw
    assert coll.uris == {"in-uri": f"https://x/{c}4"}  # the uri is not canonicalized


@pytest.mark.parametrize("c", SEPARATORS)
def test_search_finds_the_token_after_the_separator_in_every_document(
    c: str, tmp_path: Path
) -> None:
    rows = _rows_with(c)
    reg = CollectionRegistry(tmp_path, unit_chars=1200)
    reg.register("acme", "c", rows)
    coll = reg.get("acme", "c")
    by_token = {f"needle{n}": r for n, r in enumerate(rows) if f"needle{n}" in r["text"]}
    assert len(by_token) == len(rows)
    for token, row in by_token.items():
        top = _search(coll, token)[0]
        assert top.doc_id == row["id"]
        assert top.text == canonical(row["text"]) and top.title == canonical(row.get("title") or "")
        assert top.uri == row.get("uri")
    # the token after the character in a TITLE is indexed too (the index reads "{title} {text}")
    assert _search(coll, "word2")[0].doc_id == "in-title"


@pytest.mark.parametrize("c", SEPARATORS)
def test_the_docs_file_has_one_newline_per_row_and_the_raw_ones_are_raw(
    c: str, tmp_path: Path
) -> None:
    """The writer's half of the contract: a row never holds a raw "\\n" (JSON escapes it), and
    U+0085/U+2028/U+2029 stay raw in the file, so a loader that splits on them cuts a row."""
    rows = _rows_with(c)
    manifest = CollectionRegistry(tmp_path).register("acme", "c", rows)
    data = (tmp_path / "acme" / "c" / manifest["docs"]).read_bytes()
    assert data.count(b"\n") == len(rows) and data.endswith(b"\n")
    row_text = "".join(data.decode("utf-8").split("\n"))  # the rows without their terminators
    assert (c in row_text) == (c in RAW)  # raw in the file for exactly the three; escaped otherwise


def test_a_collection_with_every_separator_in_every_field_loads(tmp_path: Path) -> None:
    allsep = "".join(p.values[0] for p in SEPARATORS)
    rows = [
        {
            "id": f"d{n}{allsep}",
            "title": f"t{n}{allsep}x{n}",
            "text": f"a{n}{allsep}needle{n}{allsep}z",
        }
        for n in range(5)
    ]
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "c", rows)
    coll = reg.get("acme", "c")
    assert set(_loaded_units(coll)) == _expected_units(rows, 1200)
    for n, row in enumerate(rows):
        assert _search(coll, f"needle{n}")[0].doc_id == row["id"]


@pytest.mark.parametrize("c", SEPARATORS)
def test_windowing_is_unaffected_by_a_separator(c: str, tmp_path: Path) -> None:
    """A long document with the character between its words windows exactly as the same
    document with a space there: the same spans, the same texts, the same uids."""
    words = [f"word{i}" for i in range(30)]
    with_c = [{"id": "big", "title": "Big", "text": c.join(words)}]
    with_space = [{"id": "big", "title": "Big", "text": " ".join(words)}]
    a = CollectionRegistry(tmp_path / "a", unit_chars=40)
    b = CollectionRegistry(tmp_path / "b", unit_chars=40)
    a.register("acme", "c", with_c)
    b.register("acme", "c", with_space)
    units_a, units_b = a.get("acme", "c").retriever._units, b.get("acme", "c").retriever._units
    assert len(units_a) > 3 and all(len(u.text) <= 40 for u in units_a)
    assert [(u.uid, u.span, u.text) for u in units_a] == [(u.uid, u.span, u.text) for u in units_b]
    assert set(_loaded_units(a.get("acme", "c"))) == _expected_units(with_c, 40)


@pytest.mark.parametrize("c", SEPARATORS)
def test_a_text_of_only_separators_is_still_refused_as_empty(c: str, tmp_path: Path) -> None:
    """`_clean_row` refuses an empty id and a text that is empty after `strip`, and forbids
    nothing else about the characters (see the next test for the id)."""
    with pytest.raises(ValueError, match="'text' is empty"):
        CollectionRegistry(tmp_path).register("acme", "c", [{"id": "d", "text": c * 3}])


@pytest.mark.parametrize("c", SEPARATORS)
def test_a_bare_separator_is_a_valid_id_and_loads(c: str, tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    reg.register("acme", "c", [{"id": c, "text": "ok needle"}])
    assert [u[0] for u in _loaded_units(reg.get("acme", "c"))] == [c]


# ------------------------------------------------- what is, and is not, a malformed row


def test_a_docs_file_without_a_final_newline_still_loads(tmp_path: Path) -> None:
    data = "\n".join(_line(r) for r in GOOD).encode()  # no terminator after the last row
    _publish_raw(tmp_path, "acme", "c", data)
    coll = CollectionRegistry(tmp_path).get("acme", "c")
    assert {u[0] for u in _loaded_units(coll)} == {"a", "b"}


def test_a_docs_file_with_crlf_terminators_still_loads(tmp_path: Path) -> None:
    """JSON allows a trailing "\\r": the file loaded before the fix and still does."""
    data = "".join(_line(r) + "\r\n" for r in GOOD).encode()
    _publish_raw(tmp_path, "acme", "c", data)
    coll = CollectionRegistry(tmp_path).get("acme", "c")
    assert {u[0] for u in _loaded_units(coll)} == {"a", "b"}


@pytest.mark.parametrize("blank", ["", " ", "\t"], ids=["empty", "space", "tab"])
def test_a_blank_line_in_the_middle_is_a_malformed_row(blank: str, tmp_path: Path) -> None:
    a, b = _line(GOOD[0]), _line(GOOD[1])
    _publish_raw(tmp_path, "acme", "c", f"{a}\n{blank}\n{b}\n".encode())
    with pytest.raises(SourceError, match="malformed row"):
        CollectionRegistry(tmp_path).get("acme", "c")


def test_a_trailing_blank_line_is_a_malformed_row(tmp_path: Path) -> None:
    """Exactly ONE final empty piece is the terminator; a second one is an empty row."""
    data = "".join(_line(r) + "\n" for r in GOOD) + "\n"
    _publish_raw(tmp_path, "acme", "c", data.encode())
    with pytest.raises(SourceError, match="malformed row"):
        CollectionRegistry(tmp_path).get("acme", "c")


@pytest.mark.parametrize("c", ["\x85", "\u2028", "\u2029", "\x0b", "\x0c", "\x1c"])
def test_a_separator_outside_a_json_string_is_not_json_whitespace(c: str, tmp_path: Path) -> None:
    """The loader does not strip rows: `{...}<c>` is not JSON (JSON whitespace is space, tab,
    "\\n" and "\\r"), and neither is `<c>` between two rows' fields."""
    for n, data in enumerate((f"{_line(GOOD[0])}{c}\n", f'{{"id":"a",{c}"text":"alpha"}}\n')):
        _publish_raw(tmp_path, "acme", f"c{n}", data.encode())
        with pytest.raises(SourceError, match="malformed row"):
            CollectionRegistry(tmp_path).get("acme", f"c{n}")


def test_a_tampered_docs_file_is_still_refused_before_it_is_split(tmp_path: Path) -> None:
    reg = CollectionRegistry(tmp_path)
    manifest = reg.register("acme", "c", _rows_with("\u2028"))
    with open(tmp_path / "acme" / "c" / manifest["docs"], "ab") as f:
        f.write(b"\n")
    with pytest.raises(SourceError, match="sha256"):
        reg.get("acme", "c")


# ------------------------------------------------------- the bytes `register` writes


# Recorded from the UNMODIFIED code (before the loader was changed): `register` is untouched,
# so a fixed fixture must keep its sha256. The first is plain text; the second holds U+0085,
# U+2028, U+2029, U+000B, U+000C, CR, LF and U+001C..U+001E.
PLAIN_ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France.", "uri": "https://x/1"},
    {"id": "d2", "title": "Berlin", "text": "Berlin is the capital of Germany."},
    {"id": "d3", "title": "Rome", "text": "Rome is the capital of Italy."},
]
SEPARATOR_ROWS = [
    {"id": "d1", "title": "Paris", "text": "Paris is the capital of France.", "uri": "https://x/1"},
    {"id": "d2", "text": "line\u2028sep\x85nel\u2029para"},
    {"id": "d3", "title": "t\x0bu\x0c", "text": "cr\rlf\nend\x1c\x1d\x1e", "uri": "https://x/ "},
]
PLAIN_SHA256 = (
    "a86226444565f6b25efac3ff005210072fe7ef3c0bde03fe64cfa6fe1bd6e7c3"  # pragma: allowlist secret
)
SEPARATOR_SHA256 = (
    "172e1239c622929bbd1931c253e67db781161196824e980ba6d186fb307a0a5d"  # pragma: allowlist secret
)


@pytest.mark.parametrize(
    ("rows", "sha"),
    [(PLAIN_ROWS, PLAIN_SHA256), (SEPARATOR_ROWS, SEPARATOR_SHA256)],
    ids=["plain", "separators"],
)
def test_register_writes_the_same_bytes_as_before_the_loader_changed(
    rows: list[dict[str, str]], sha: str, tmp_path: Path
) -> None:
    a = CollectionRegistry(tmp_path / "a").register("t", "c", rows)
    b = CollectionRegistry(tmp_path / "b").register("t", "c", [dict(r) for r in rows])
    assert a["sha256"] == b["sha256"] == sha
    assert a["docs"] == f"docs-{sha}.jsonl"
    data = (tmp_path / "a" / "t" / "c" / a["docs"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == sha
