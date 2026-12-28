"""The HTML extractor (`pinq_service.ingest.htmltext`): what an `.html` file becomes.

Every rule of the module docstring is pinned here, with fixtures built in the test. The
golden at the end pins the exact output of a tricky document, so the result cannot move with
the interpreter (the extractor tokenises markup itself; `html.parser` is only the reference
of the differential test on well-formed markup).
"""

from __future__ import annotations

import html
from html.parser import HTMLParser
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from pinq_service.ingest import ExtractError
from pinq_service.ingest.htmltext import decode_html, extract_html, tokens
from pinq_service.localdocs import LocalDocsError, rows_from_path

CANARY = "zqxjcanary"


def sections(markup: str) -> list[tuple[str, str]]:
    return extract_html(markup).sections


def everything(markup: str) -> str:
    got = extract_html(markup)
    return "\n".join([got.title, *(f"{h}\n{t}" for h, t in got.sections)])


# ----------------------------------------------------------------- what is dropped


@pytest.mark.parametrize(
    "markup",
    [
        f"<script>var a = '{CANARY}';</script>",
        f"<script type=module>if (a < b) {{ x('</p>{CANARY}') }}</script>",
        f"<style>p::after {{ content: '{CANARY}' }}</style>",
        f"<noscript><p>{CANARY}</p></noscript>",
        f"<template><p>{CANARY}</p></template>",
        f"<svg viewBox='0 0 1 1'><title>{CANARY}</title><text>{CANARY}</text></svg>",
        f"<nav><ul><li><a href='/'>{CANARY}</a></li></ul></nav>",
        f"<form action=/s><label>{CANARY}</label><input name=q></form>",
        f"<button>{CANARY}</button><select><option>{CANARY}</option></select>",
        f"<textarea>{CANARY}</textarea>",
        f"<iframe src=x><p>{CANARY}</p></iframe>",
        f"<!-- {CANARY} -->",
        f"<!DOCTYPE {CANARY}><?xml {CANARY}?>",
        f"<header><a href='/'>{CANARY}</a></header>",
        f"<footer>{CANARY}</footer>",
        f"<aside>{CANARY}</aside>",
        f"<head><meta name=description content='{CANARY}'><style>{CANARY}</style></head>",
    ],
)
def test_dropped_elements_never_reach_the_text(markup: str) -> None:
    doc = f"<body><p>before</p>{markup}<p>after</p></body>"
    got = extract_html(doc)
    assert CANARY not in everything(doc)
    assert got.sections == [("", "before\nafter")]


def test_header_footer_aside_are_dropped_only_as_page_landmarks() -> None:
    """Outside article/main/section they are the page's banner, footer and sidebar (the
    HTML-AAM landmark rule); inside one they are content: an article's header holds its
    heading and byline, an aside in it is a callout."""
    doc = (
        "<body><header>Site</header>"
        "<main><header><h1>Main T</h1></header><p>m</p><aside>note</aside>"
        "<footer>mf</footer></main>"
        "<aside>side</aside><footer>pf</footer>"
        "<article><header><h2>A</h2></header><p>a</p></article>"
        "<section><footer>sf</footer></section></body>"
    )
    assert sections(doc) == [("Main T", "m\nnote\nmf"), ("A", "a\nsf")]


def test_head_ends_where_html5_ends_it_so_no_body_text_is_lost() -> None:
    """Head content is dropped (except the title), but a body element or body text implies
    `</head>`, as in a browser: a page that forgets `</head>` keeps its text."""
    assert sections("<head><title>T</title><p>body text") == [("", "body text")]
    assert sections("<head><style>x</style>loose text<meta charset=utf-8>") == [("", "loose text")]
    assert extract_html("<head><title>T</title></head><p>b").title == "T"


# ----------------------------------------------------------------- sections


def test_headings_split_sections_like_markdown(tmp_path: Path) -> None:
    (tmp_path / "x.html").write_text(
        "<title>Doc T</title><p>pre text</p><h1>One</h1><p>a</p><h2> </h2>"
        "<h2>Two</h2><h3>Empty</h3><h3>Th<em>ree</em></h3><p>c</p>"
    )
    (tmp_path / "plain.htm").write_text("<p>no title, no heading</p>")
    assert rows_from_path(tmp_path).rows == [
        {"id": "plain.htm#1", "title": "plain.htm", "text": "no title, no heading"},
        {"id": "x.html#1", "title": "x.html: Doc T", "text": "pre text"},
        {"id": "x.html#2", "title": "x.html: One", "text": "a"},
        {"id": "x.html#3", "title": "x.html: Three", "text": "c"},
    ]


def test_blocks_lists_tables_and_pre_become_lines() -> None:
    doc = (
        "<div>a<br>b</div><p>c  d\n e</p><ul><li>one<li>two <b>x</b></ul>"
        "<table><tr><th>k</th><th>v</th></tr><tr><td>a <p>para</p></td><td>1</td></tr></table>"
        "<pre>\n  x = 1\n\n  y = 2\n</pre><p>end"
    )
    assert sections(doc) == [
        ("", "a\nb\nc d e\n- one\n- two x\nk | v\na para | 1\n  x = 1\n\n  y = 2\nend")
    ]


def test_character_references_are_decoded_and_whitespace_normalised() -> None:
    doc = "<p>&lt;a&gt; &amp;amp; &#65;&#x42; caf&eacute; &copy 2026 &nbsp;x\t\t y</p>"
    assert sections(doc) == [("", "<a> &amp; AB café © 2026 \xa0x y")]


def test_the_title_is_the_first_title_and_names_the_heading_less_section() -> None:
    got = extract_html("<title> A  &amp; B </title><title>second</title><p>x")
    assert got.title == "A & B" and got.sections == [("", "x")]


# ----------------------------------------------------------------- malformed markup


@pytest.mark.parametrize(
    ("markup", "expected"),
    [
        # unclosed p/li/td, stray and misnested end tags: nothing lost, nothing crashes
        (
            "<div><p>one<p>two<li>three<td>four</div></span></b><b><i>five</b>six</i>",
            [("", "one\ntwo\n- three\nfour\nfivesix")],
        ),
        # an unclosed heading ends at the first block once it has text; its end tag still
        # closes what is open
        ("<h2>Head<p>body</h2>after", [("Head", "body\nafter")]),
        ("<h2><div>Title</div></h2><p>t", [("Title", "t")]),
        # a heading start closes an open heading (HTML5)
        ("<h1>A<h2>B</h2><p>t", [("B", "t")]),
        # EOF inside a tag drops the tag; inside a comment, the comment
        ("<p>a<div class='x", [("", "a")]),
        ("<p>a<!-- open comment", [("", "a")]),
        # `</ div>` is a bogus comment; `</>` is nothing
        ("<p>a</ div>b</>c", [("", "abc")]),
        # an unclosed <script> runs to the end (as in a browser); an unclosed <title> is
        # empty, so the document's text is kept
        ("<p>x<script>alert(1)", [("", "x")]),
        ("<title>Never closed<p>Body text", [("", "Never closed\nBody text")]),
        # quotes in attribute values may hold '>'
        ("<p title=\"a>b\" data-x='c>d'>text", [("", "text")]),
        # table rows without end tags
        ("<table><tr><td>a<td>b<tr><td>c<td>d</table>", [("", "a | b\nc | d")]),
        ("", []),
        ("<p> \n </p>", []),
    ],
)
def test_malformed_markup_keeps_its_text(markup: str, expected: list) -> None:
    assert sections(markup) == expected


# ----------------------------------------------------------------- encoding


def test_utf8_with_or_without_bom() -> None:
    assert decode_html("\ufeff<p>café</p>".encode()) == "<p>café</p>"
    assert decode_html("<p>café\r\nx\ry</p>".encode()) == "<p>café\nx\ny</p>"


@pytest.mark.parametrize(
    ("data", "text"),
    [
        (b"<meta charset='iso-8859-1'><p>caf\xe9</p>", "café"),
        (
            b'<meta http-equiv="Content-Type" content="text/html; charset=windows-1252">'
            b"<p>\x93quoted\x94</p>",
            "“quoted”",
        ),
        (b"<META CHARSET=KOI8-R><p>\xd0\xd2\xc9\xd7\xc5\xd4</p>", "привет"),
    ],
)
def test_a_declared_charset_is_honoured_when_the_bytes_are_not_utf8(data: bytes, text: str) -> None:
    assert extract_html(decode_html(data)).sections == [("", text)]


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"<p>caf\xe9</p>", "not UTF-8 and declares no charset"),
        (b"<meta charset='klingon'><p>caf\xe9", "unknown charset 'klingon'"),
        (b"<meta charset='utf-16'><p>caf\xe9", "'utf-16' is not ASCII-compatible"),
        (b"<meta charset='rot13'><p>caf\xe9", "unknown charset 'rot13'"),
        (b"<meta charset='utf-8'><p>caf\xe9", "not valid utf-8"),
        (b"<meta charset='ascii'><p>caf\xe9", "not valid ascii"),
        (b"<script>'<meta charset=latin-1>'</script><p>caf\xe9", "declares no charset"),
    ],
)
def test_undecodable_html_fails_with_the_reason(data: bytes, reason: str) -> None:
    with pytest.raises(ExtractError, match=reason):
        decode_html(data)


def test_a_failure_names_the_file(tmp_path: Path) -> None:
    (tmp_path / "ok.html").write_text("<p>fine")
    (tmp_path / "bad.htm").write_bytes(b"<p>caf\xe9")
    with pytest.raises(LocalDocsError, match=r"bad\.htm: not UTF-8 and declares no charset"):
        rows_from_path(tmp_path)


# ----------------------------------------------------------------- determinism

TRICKY = (
    "<!DOCTYPE html>\n<html><head><meta charset='utf-8'><title>The  &amp; Title</title>"
    "<style>p{color:red}</style><script>var x='</p>';</script></head>\n<body>\n"
    "<header>Site</header><nav><ul><li>Home</ul></nav>\n"
    "<p>Intro &lt;text&gt;.<br>Second line.\n<h1>First   heading</h1>\n"
    "<p>Para one\n spans lines.<p>Para two\n<ul><li>alpha<li>beta <b>bold</b></ul>\n"
    "<table><tr><th>k<th>v<tr><td>a<td>1</table>\n<pre>\n  code 1\n    code 2</pre>\n"
    "<h2></h2><h2>Second</h2><!-- c --!><form>F<input></form><p>after</p></ div>"
    "<article><header><h3>Article</h3></header><p>Body.</p><aside>callout</aside></article>"
    "<svg><title>s</title></svg><p>unclosed <b>bold <i>both</b> italic</i> end"
    "<title>late title<p>tail<!-- open"
)
TRICKY_SECTIONS = [
    ("", "Intro <text>.\nSecond line."),
    (
        "First heading",
        "Para one spans lines.\nPara two\n- alpha\n- beta bold\nk | v\na | 1\n  code 1\n    code 2",
    ),
    ("Second", "after"),
    ("Article", "Body.\ncallout\nunclosed bold both italic end\nlate title\ntail"),
]


def test_the_same_bytes_give_the_same_sections_on_every_python() -> None:
    """A golden: this exact output on every supported interpreter (the tokenizer is this
    module's, not html.parser's, whose handling of `--!>`, `</ div>`, a late `<title>` and
    an open comment differs between CPython 3.12.9 and 3.12.12)."""
    got = extract_html(decode_html(TRICKY.encode()))
    assert got.title == "The & Title"
    assert got.sections == TRICKY_SECTIONS
    assert extract_html(decode_html(TRICKY.encode())) == got


# ----------------------------------------------------------------- properties

_SETTINGS = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@_SETTINGS
@given(st.text())
def test_any_text_extracts_without_raising(text: str) -> None:
    got = extract_html(text)
    for heading, body in got.sections:
        assert body and body == body.strip()
        assert heading == heading.strip() and "  " not in heading
        assert not set(heading) & set("\t\n\f\r")


@_SETTINGS
@given(st.binary(max_size=2000))
def test_any_bytes_decode_or_fail_with_an_extract_error(data: bytes) -> None:
    try:
        text = decode_html(data)
    except ExtractError:
        return
    extract_html(text)


_KEPT = [
    "p",
    "div",
    "span",
    "b",
    "i",
    "a",
    "ul",
    "li",
    "table",
    "tr",
    "td",
    "pre",
    "h2",
    "h3",
    "article",
    "main",
    "section",
    "blockquote",
    "em",
    "code",
]
# Inside a dropped subtree only elements without implied end tags: a nested <td> or <h2>
# closes an open cell or heading (HTML5), after which that element's own end tag closes
# whatever matches further out, and the generator's idea of "inside" is no longer the parse's.
_FLOW = [
    "p",
    "div",
    "span",
    "b",
    "i",
    "a",
    "ul",
    "li",
    "pre",
    "blockquote",
    "em",
    "code",
    "article",
    "section",
]
_DROPPED_MARKUP = ["template", "svg", "nav", "form", "button", "select"]
_DROPPED_RAW = ["script", "style", "noscript", "iframe", "textarea"]
_LANDMARKS = ["header", "footer", "aside"]
_WORDS = st.text(st.characters(codec="utf-8", exclude_characters="\x00"), max_size=12)


def _text() -> st.SearchStrategy[str]:
    return _WORDS.map(lambda t: html.escape(t, quote=False))


def _attrs() -> st.SearchStrategy[str]:
    pair = st.tuples(st.sampled_from(["class", "id", "title", "href"]), _WORDS)
    return st.lists(pair, max_size=2, unique_by=lambda p: p[0]).map(
        lambda ps: "".join(f' {k}="{html.escape(v)}"' for k, v in ps)
    )


@st.composite
def _node(draw: st.DrawFn, depth: int, *, canary: bool, close: bool, landmark_ok: bool) -> str:
    """One node of a generated document. `canary`: this subtree is dropped, so the canary may
    appear anywhere in it. `landmark_ok`: header/footer/aside here are page landmarks."""
    kinds = ["text", "kept"] + (["dropped", "raw"] if depth < 3 else [])
    if landmark_ok and depth < 3:
        kinds.append("landmark")
    kind = draw(st.sampled_from(kinds)) if depth < 4 else "text"
    if kind == "text":
        if canary and draw(st.booleans()):
            return CANARY
        return draw(_text())
    if kind == "raw":
        tag = draw(st.sampled_from(_DROPPED_RAW))
        body = draw(_WORDS).replace("<", " ")
        return f"<{tag}{draw(_attrs())}>{body} {CANARY} {body}</{tag}>"
    if kind == "kept":
        tag = draw(st.sampled_from(_FLOW if canary else _KEPT))
        inside = landmark_ok and tag not in ("article", "main", "section")
    else:
        tag = draw(st.sampled_from(_DROPPED_MARKUP if kind == "dropped" else _LANDMARKS))
        canary, inside = True, False
    children = draw(
        st.lists(_node(depth + 1, canary=canary, close=close, landmark_ok=inside), max_size=3)
    )
    if kind != "kept":
        children.insert(draw(st.integers(0, len(children))), CANARY)
    # article/main/section always close: one left open would make the header/footer/aside
    # of a later sibling content, not a page landmark
    closed = close or kind != "kept" or tag in ("article", "main", "section")
    end = f"</{tag}>" if closed or draw(st.booleans()) else ""
    return f"<{tag}{draw(_attrs())}>{''.join(children)}{end}"


@_SETTINGS
@given(st.lists(_node(0, canary=False, close=False, landmark_ok=True), max_size=5))
def test_text_inside_a_dropped_element_never_reaches_the_output(nodes: list[str]) -> None:
    assert CANARY not in everything("".join(nodes))


@_SETTINGS
@given(
    st.lists(_node(0, canary=False, close=True, landmark_ok=True), max_size=4),
    st.lists(_node(0, canary=False, close=True, landmark_ok=True), max_size=4),
    st.sampled_from(["p", "div", "li", "td", "pre", "h2", "b", "article"]),
)
def test_the_canary_check_would_see_a_leak(before: list[str], after: list[str], tag: str) -> None:
    """The positive control: the same canary in a kept element is in the output, so the
    property above is not passing because the canary can never appear."""
    doc = "".join(before) + f"<{tag}>{CANARY}</{tag}><p>tail</p>" + "".join(after)
    assert CANARY in everything(doc)


class _Reference(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[tuple] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        self.out.append(("start", tag, tuple(attrs)))

    def handle_endtag(self, tag: str) -> None:
        self.out.append(("end", tag))

    def handle_data(self, data: str) -> None:
        if self.out and self.out[-1][0] == "text":
            self.out[-1] = ("text", self.out[-1][1] + data)
        else:
            self.out.append(("text", data))


@st.composite
def _wellformed(draw: st.DrawFn, depth: int = 0) -> str:
    if depth >= 3 or draw(st.booleans()):
        return draw(_text())
    tag = draw(st.sampled_from(_KEPT + ["img", "br"]))
    if tag in ("img", "br"):
        return f"<{tag}{draw(_attrs())}>"
    kids = draw(st.lists(_wellformed(depth + 1), max_size=3))
    return f"<{tag}{draw(_attrs())}>{''.join(kids)}</{tag}>"


def _ours(markup: str) -> list[tuple]:
    out: list[tuple] = []
    for t in tokens(markup):
        if t.kind == "text":
            data = t.data if t.raw else html.unescape(t.data)
            if out and out[-1][0] == "text":
                out[-1] = ("text", out[-1][1] + data)
            elif data:
                out.append(("text", data))
        elif t.kind == "start":
            out.append(("start", t.name, tuple(t.attrs.items())))
        else:
            out.append(("end", t.name))
    return out


@_SETTINGS
@given(st.lists(_wellformed(), max_size=4))
def test_on_well_formed_markup_the_tokens_are_html_parser_s(parts: list[str]) -> None:
    """A differential check: where html.parser is stable (well-formed markup) the tokenizer
    agrees with it exactly, tags, attributes and decoded text."""
    markup = "".join(parts)
    ref = _Reference()
    ref.feed(markup)
    ref.close()
    assert _ours(markup) == ref.out
