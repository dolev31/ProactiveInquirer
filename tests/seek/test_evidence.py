"""Tool results become EvidenceUnits whose uids are deterministic and never model-derived."""

from __future__ import annotations

import hashlib
import json

import pytest

from pinq_service.evidence import canonical, render_structured, split_windows, units_from
from pinq_service.sources.base import ResultItem, ToolCall, ToolResult

WORDS = " ".join(f"word{i:04d}" for i in range(600))  # 5,399 chars of 8-char words


def _result(*items: ResultItem, args: dict | None = None, tool: str = "search") -> ToolResult:
    call = ToolCall(source="mcp:docs", tool=tool, arguments=args or {"query": "q"})
    return ToolResult(call=call, items=items)


def test_identical_results_give_identical_uids() -> None:
    a = units_from(_result(ResultItem(text=WORDS, title="T")), unit_chars=1200)
    b = units_from(_result(ResultItem(text=WORDS, title="T")), unit_chars=1200)
    assert [u.uid for u in a] == [u.uid for u in b]
    assert len(a) > 1


def test_uid_never_depends_on_the_arguments() -> None:
    # The arguments may be model-written (router); they must not enter the identity.
    item = ResultItem(text="Paris is the capital of France.")
    a = units_from(_result(item, args={"query": "capital of France?"}), unit_chars=1200)
    b = units_from(_result(item, args={"query": "what is Paris", "k": 3}), unit_chars=1200)
    assert [u.uid for u in a] == [u.uid for u in b]


def test_corpus_id_is_source_slash_tool() -> None:
    (u,) = units_from(_result(ResultItem(text="x"), tool="lookup"), unit_chars=1200)
    assert u.corpus_id == "mcp:docs/lookup"


def test_source_doc_id_is_preferred_then_uri_then_content_hash() -> None:
    text = "Ada  Lovelace\nwrote it."
    (by_id,) = units_from(_result(ResultItem(text=text, doc_id="d7", uri="u")), unit_chars=1200)
    (by_uri,) = units_from(_result(ResultItem(text=text, uri="https://x/y")), unit_chars=1200)
    (by_hash,) = units_from(_result(ResultItem(text=text)), unit_chars=1200)
    assert by_id.doc_id == "d7"
    assert by_uri.doc_id == "https://x/y"
    digest = hashlib.sha256(b"Ada Lovelace wrote it.").hexdigest()[:16]
    assert by_hash.doc_id == f"sha:{digest}"


def test_content_hash_is_over_canonical_text() -> None:
    a = units_from(_result(ResultItem(text="Café  au\tlait")), unit_chars=1200)
    b = units_from(_result(ResultItem(text="Café au lait\n")), unit_chars=1200)
    assert [u.uid for u in a] == [u.uid for u in b]


def test_different_texts_under_one_doc_id_never_collide() -> None:
    # Two windows of one hosted doc, or two query-dependent snippets of one search hit, share
    # a doc_id and have the same length. A location-only span would give them one uid, and
    # dedup would silently drop the second.
    first = ResultItem(text="alpha " * 10, doc_id="doc-7")
    second = ResultItem(text="omega " * 10, doc_id="doc-7")
    units = units_from(_result(first, second), unit_chars=1200)
    assert len(units) == 2
    assert units[0].uid != units[1].uid
    assert {u.doc_id for u in units} == {"doc-7"}


def test_windows_fit_the_unit_and_cover_the_text() -> None:
    units = units_from(_result(ResultItem(text=WORDS)), unit_chars=1200)
    assert all(0 < len(u.text) <= 1200 for u in units)
    assert " ".join(u.text for u in units) == WORDS  # whitespace-boundary cuts, nothing lost
    assert all(not u.text.startswith(" ") and not u.text.endswith(" ") for u in units)


def test_spans_locate_the_window_in_the_canonical_text() -> None:
    for u in units_from(_result(ResultItem(text=WORDS)), unit_chars=500):
        start, end = map(int, u.span.split("@")[0].split(":"))
        assert WORDS[start:end] == u.text


def test_a_word_longer_than_the_window_is_cut_hard() -> None:
    text = "short " + "x" * 25 + " tail"
    units = units_from(_result(ResultItem(text=text)), unit_chars=10)
    assert all(len(u.text) <= 10 for u in units)
    # Greedy: the tail of the long word and the next word share a window when they fit.
    assert [u.text for u in units] == ["short", "xxxxxxxxxx", "xxxxxxxxxx", "xxxxx tail"]


def test_duplicates_are_removed_preserving_order() -> None:
    a, b = ResultItem(text="first", doc_id="1"), ResultItem(text="second", doc_id="2")
    units = units_from(_result(a, b, a), unit_chars=1200)
    assert [u.text for u in units] == ["first", "second"]


def test_error_results_and_empty_items_add_no_evidence() -> None:
    call = ToolCall(source="s", tool="t", arguments={})
    err = ToolResult(call=call, items=(ResultItem(text="partial"),), is_error=True, error="boom")
    assert units_from(err, unit_chars=1200) == ()
    assert units_from(_result(ResultItem(text=" \n\t ")), unit_chars=1200) == ()


def test_title_is_carried() -> None:
    (u,) = units_from(_result(ResultItem(text="x", title="  The   Title ")), unit_chars=1200)
    assert u.title == "The Title"


@pytest.mark.parametrize("unit_chars", [0, -1])
def test_window_must_be_positive(unit_chars: int) -> None:
    with pytest.raises(ValueError):
        split_windows("abc", unit_chars)


def test_split_windows_exact_fit() -> None:
    assert split_windows("abcd efgh", 4) == [(0, 4), (5, 9)]
    assert split_windows("abcd", 4) == [(0, 4)]
    assert split_windows("", 4) == []


def test_canonical() -> None:
    assert canonical("  a  b\n\nc ") == "a b c"
    assert canonical("é") == "é"


def test_render_structured_is_canonical_json() -> None:
    a = render_structured({"b": 1, "a": ["é", None]})
    assert a == '{"a":["é",null],"b":1}'
    assert json.loads(a) == {"a": ["é", None], "b": 1}
    assert render_structured({"a": ["é", None], "b": 1}) == a


# --------------------------------------------------------------------------- hostile text

LONE = json.loads('"bad \\ud800 text"')  # legal JSON, not encodable as UTF-8


def test_lone_surrogates_in_text_title_doc_id_and_uri_never_raise() -> None:
    items = (
        ResultItem(text=LONE, title=LONE),
        ResultItem(text="ok", doc_id=LONE),
        ResultItem(text="ok too", uri=LONE),
    )
    units = units_from(_result(*items), unit_chars=1200)
    assert [u.text for u in units] == ["bad ? text", "ok", "ok too"]
    assert units[1].doc_id == "bad ? text" and units[2].doc_id == "bad ? text"
    for u in units:
        u.uid.encode("utf-8")
        (u.text + u.title + u.doc_id).encode("utf-8")


def test_render_structured_refuses_nan_and_non_json() -> None:
    with pytest.raises(ValueError):
        render_structured({"x": float("nan")})
    with pytest.raises(ValueError):
        render_structured([float("inf")])
    with pytest.raises(TypeError):
        render_structured({"x": {1, 2}})


def test_render_structured_accepts_frozen_values() -> None:
    from pinq_service.canon import freeze

    assert render_structured(freeze({"b": [1, {"c": 2}], "a": 0})) == '{"a":0,"b":[1,{"c":2}]}'


# --------------------------------------------------------------------------- multibyte windows

ZWJ = "‍"
FAMILY = "\U0001f468" + ZWJ + "\U0001f469" + ZWJ + "\U0001f467"  # 5 code points, 1 grapheme
FLAG = "\U0001f1eb\U0001f1f7"  # regional-indicator pair
THUMB = "\U0001f44d\U0001f3fd"  # emoji + skin-tone modifier
Q_ACUTE = "q́"  # no precomposed form, so NFC keeps the combining mark


def _texts(text: str, unit_chars: int) -> list[str]:
    return [text[s:e] for s, e in split_windows(text, unit_chars)]


def test_cjk_without_spaces_is_cut_hard_and_kept_whole() -> None:
    text = "情報を集める" * 50  # 300 chars, no whitespace
    parts = _texts(text, 64)
    assert all(len(p) <= 64 for p in parts)
    assert "".join(parts) == text


@pytest.mark.parametrize(
    "cluster,unit_chars",
    [(FAMILY, 7), (FAMILY, 12), (FLAG, 3), (FLAG, 5), (THUMB, 3), (Q_ACUTE, 5), (Q_ACUTE, 7)],
)
def test_hard_cuts_do_not_split_a_grapheme_cluster(cluster: str, unit_chars: int) -> None:
    text = cluster * 20
    parts = _texts(text, unit_chars)
    assert "".join(parts) == text
    assert all(0 < len(p) <= unit_chars for p in parts)
    # Every window is a whole number of clusters.
    assert all(p == cluster * (len(p) // len(cluster)) for p in parts), parts


def test_a_cluster_longer_than_the_window_is_still_cut() -> None:
    # No safe boundary inside the window: progress beats purity.
    parts = _texts(FAMILY * 3, 3)
    assert "".join(parts) == FAMILY * 3
    assert all(len(p) <= 3 for p in parts)


def test_whitespace_cuts_are_still_preferred_over_cluster_cuts() -> None:
    assert _texts("ab " + FAMILY, 6) == ["ab", FAMILY]


# --------------------------------------------------------------------------- properties

hyp = pytest.importorskip("hypothesis")
st = pytest.importorskip("hypothesis.strategies")

# Hypothesis almost never draws surrogates or joiners on its own (measured: 1 string in 500
# held a surrogate), so the hostile code points are mixed in explicitly.
HOSTILE = [
    "\ud800",
    "\udfff",
    ZWJ,
    "\u0301",
    "\ufe0f",
    "\U0001f1eb",
    "\U0001f3fd",
    "\xa0",
    "\u2028",
    "\t",
]
ANY_TEXT = st.text(
    alphabet=st.one_of(st.characters(exclude_categories=()), st.sampled_from(HOSTILE)),
    max_size=400,
)


@pytest.mark.property
@hyp.settings(max_examples=300, deadline=None)
@hyp.given(text=ANY_TEXT, unit_chars=st.integers(min_value=1, max_value=60))
def test_windows_are_bounded_and_lose_nothing(text: str, unit_chars: int) -> None:
    clean = canonical(text)
    spans = split_windows(clean, unit_chars)
    assert all(0 < e - s <= unit_chars for s, e in spans)
    assert all(e1 <= s2 for (_, e1), (s2, _) in zip(spans, spans[1:]))
    assert "".join(clean[s:e] for s, e in spans).replace(" ", "") == clean.replace(" ", "")


@pytest.mark.property
@hyp.settings(max_examples=200, deadline=None)
@hyp.given(
    text=ANY_TEXT,
    doc_id=st.one_of(st.none(), ANY_TEXT),
    title=ANY_TEXT,
    unit_chars=st.integers(min_value=1, max_value=60),
)
def test_units_from_never_raises_and_is_deterministic(
    text: str, doc_id: str | None, title: str, unit_chars: int
) -> None:
    item = ResultItem(text=text, doc_id=doc_id, title=title)
    a = units_from(_result(item), unit_chars=unit_chars)
    b = units_from(_result(item), unit_chars=unit_chars)
    assert a == b
    assert len({u.uid for u in a}) == len(a)
    assert all(len(u.text) <= unit_chars for u in a)
