"""HTML as sections of text: what `pinq-seek index` reads from `.html` and `.htm` files.

**Pure.** The same bytes give the same title and sections on every Python this project
supports, because a collection built from HTML is content-addressed. That is why the markup
is tokenised here (`tokens`: an HTML5-style tokenizer over `re`; character references are
decoded with `html.unescape`) and not by `html.parser`, whose tokenisation of malformed
markup changed within CPython 3.12 security releases: 3.12.7, 3.12.9 and 3.13.3 against
3.12.12 differ on an unclosed comment, `</ div>`, a `--!>` comment end, markup inside
`<title>` or `<textarea>`, an unclosed `<script>` and a tag cut by the end of the file
(measured 2026-12-07). On well-formed markup the tokens equal `html.parser`'s (a
differential test). Tag and attribute names are lowered in ASCII only, and end-tag searches
are ASCII case-insensitive, so nothing depends on the interpreter's Unicode tables.

**Decoding** (`decode_html`). UTF-8 (a leading BOM is dropped). Bytes that are not UTF-8 are
decoded with the codec the first `<meta charset>` or `<meta http-equiv="content-type"
content="...; charset=...">` names, if Python knows it and it is ASCII-compatible; otherwise
`ExtractError`. `\\r\\n` and `\\r` become `\\n`.

**What is dropped** (content and all): `script`, `style`, `noscript`, `template`, `svg`, `nav`,
`form` and the form controls `button`, `select`, `textarea`, `datalist`; `iframe`, `noembed`,
`noframes` (their content is fallback markup, not text); comments, doctypes and processing
instructions; `<head>` except its `<title>`. `header`, `footer` and `aside` are dropped as page
landmarks only: outside any `article`, `main` or `section` they are the page's banner, footer
and sidebar (the HTML-AAM rule for the banner, contentinfo and complementary roles); inside
one they are content (an article's header holds its heading and byline, an aside in it is a
callout). `img` alt text and attribute values are not text.

**Sections.** An `h1`..`h6` with text starts a new section, as a markdown heading does; the text
before the first heading is a section of its own; a heading without text starts nothing.
The heading's text (whitespace normalised) is the section's heading, not part of its text.
The first non-empty `<title>` (outside `svg`) is the document's title.

**Text.** Text is decoded (character references) and its runs of ASCII whitespace become one
space. Blocks (`p`, `div`, lists, headings, `blockquote`, `section`, ...) and `br` break lines;
an `li` line starts with `- `; a table row is one line, its cells joined by ` | ` (line breaks
inside a cell become spaces); `pre`, `listing` and `xmp` keep their spaces and line breaks
(the one line break right after `<pre>` is dropped, as in HTML). Lines are stripped of
trailing spaces, empty lines (outside `pre`) dropped, and each section's text stripped.

**Malformed markup** follows HTML5 where that keeps text: an end tag closes the nearest open
element of its name and everything inside it, and is ignored when none is open; a new cell,
row or table section closes the open one in its table; a heading start closes a heading that
is the current element; `<body>` content or text implies `</head>`. Where a browser would hide
the rest of a document, this keeps it: a heading that has text ends at the first block inside
it (its end tag still closes what is open); an unclosed `<title>` or `<textarea>` is empty;
`<script/>`, `<style/>`, `<title/>` (XHTML, SVG) are empty. An unclosed `<script>` or `<style>`
runs to the end of the file, as in a browser; so does an unclosed comment, and a tag cut by
the end of the file is dropped. Implied end tags never close a dropped element (only its own
end tag, or an end tag of an element around it, does). The scan for an open cell or row
looks at most `SCAN_LIMIT` elements deep.
"""

from __future__ import annotations

import codecs
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from html import unescape

from pinq_service.ingest import ExtractError

EXTRACTOR = "pinq_service.ingest.htmltext"
VERSION = "1"  # bump whenever some input's output changes (the golden test fails first)

SCAN_LIMIT = 256

RAWTEXT = frozenset({"script", "style", "xmp", "iframe", "noembed", "noframes", "noscript"})
RCDATA = frozenset({"title", "textarea"})
DROP = frozenset(
    {
        "script", "style", "noscript", "template", "svg", "nav", "form", "button", "select",
        "textarea", "datalist", "iframe", "noembed", "noframes",
    }
)  # fmt: skip
LANDMARKS = frozenset({"header", "footer", "aside"})
SECTIONING = frozenset({"article", "main", "section"})
HEAD_CONTENT = frozenset(
    {"title", "meta", "link", "style", "script", "noscript", "base", "template", "basefont",
     "bgsound"}
)  # fmt: skip
VOID = frozenset(
    {"area", "base", "basefont", "bgsound", "br", "col", "embed", "frame", "hr", "img", "input",
     "keygen", "link", "meta", "param", "source", "track", "wbr"}
)  # fmt: skip
SELF_CLOSING = RAWTEXT | RCDATA | {"svg", "math"}  # `<x/>` is an empty element
HEADINGS = frozenset({"h1", "h2", "h3", "h4", "h5", "h6"})
PRE = frozenset({"pre", "listing", "xmp", "plaintext"})
CELLS = frozenset({"td", "th"})
TABLE_SECTIONS = frozenset({"tbody", "thead", "tfoot"})
TABLE_SCOPE = frozenset({"table", "template", "html"})
BLOCK = frozenset(
    {
        "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "details",
        "dialog", "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form",
        "h1", "h2", "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "html", "legend", "li",
        "listing", "main", "menu", "nav", "ol", "p", "plaintext", "pre", "search", "section",
        "summary", "table", "tbody", "tfoot", "thead", "title", "tr", "ul", "xmp",
    }
)  # fmt: skip

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_ALPHA = re.compile(r"[A-Za-z]")
_TAG_NAME = re.compile(r"[^\t\n\f\r />]*")
_SEP = re.compile(r"[\t\n\f\r /]*")
_ATTR_NAME = re.compile(r"[^\t\n\f\r />][^\t\n\f\r /=>]*")
_EQ = re.compile(r"[\t\n\f\r ]*=[\t\n\f\r ]*")
_UNQUOTED = re.compile(r"[^\t\n\f\r >]*")
_COMMENT_END = re.compile(r"--!?>")
_RAW_END = {
    name: re.compile(rf"</{name}[\t\n\f\r />]", re.IGNORECASE | re.ASCII)
    for name in RAWTEXT | RCDATA
}
_WS_RUN = re.compile(r"[\t\n\f\r ]+")
_HTML_WS = " \t\n\f\r"


# --------------------------------------------------------------------------- tokens


@dataclass(frozen=True, slots=True)
class Token:
    """`kind` "start" (`name`, `attrs` with decoded values, first of a name wins,
    `selfclosing`), "end" (`name`) or "text" (`data` as written: `raw` text is the content
    of a raw-text element and is not decoded; other text is decoded by the reader)."""

    kind: str
    name: str = ""
    attrs: dict[str, str] = field(default_factory=dict)
    selfclosing: bool = False
    data: str = ""
    raw: bool = False


def _bogus(s: str, i: int) -> int:
    j = s.find(">", i)
    return len(s) if j < 0 else j + 1


def _tag(s: str, i: int, no_quote_after: dict[str, int]) -> tuple | None:
    """(name, attrs, selfclosing, end) of the tag whose name starts at `i`; None when the
    file ends inside it. `no_quote_after[q]`: no `q` occurs past that index (keeps a file
    full of unclosed quotes linear)."""
    n = len(s)
    m = _TAG_NAME.match(s, i)
    name = m.group().translate(_ASCII_LOWER)
    p = m.end()
    attrs: dict[str, str] = {}
    while True:
        sep = _SEP.match(s, p)
        p = sep.end()
        if p >= n:
            return None
        if s[p] == ">":
            return name, attrs, sep.group().endswith("/"), p + 1
        a = _ATTR_NAME.match(s, p)  # matches: s[p] is neither a separator nor ">"
        key = a.group().translate(_ASCII_LOWER)
        p = a.end()
        value = ""
        eq = _EQ.match(s, p)
        if eq:
            p = eq.end()
            q = s[p : p + 1]
            close = -1
            if q in ('"', "'") and no_quote_after.get(q, n + 1) > p:
                close = s.find(q, p + 1)
                if close < 0:
                    no_quote_after[q] = p
            if close >= 0:
                value, p = s[p + 1 : close], close + 1
            else:  # unquoted, or a quote never closed: up to whitespace or ">"
                u = _UNQUOTED.match(s, p)
                value, p = u.group(), u.end()
        attrs.setdefault(key, unescape(value))


def tokens(s: str) -> Iterator[Token]:
    """The tokens of `s` (see the module docstring for the malformed cases)."""
    n = len(s)
    pos = 0
    no_quote_after: dict[str, int] = {}
    no_end_after: dict[str, int] = {}
    while pos < n:
        lt = s.find("<", pos)
        if lt < 0:
            yield Token("text", data=s[pos:])
            return
        if lt > pos:
            yield Token("text", data=s[pos:lt])
        c = s[lt + 1 : lt + 2]
        if c == "!":
            if s.startswith("<!-->", lt):
                pos = lt + 5
            elif s.startswith("<!--->", lt):
                pos = lt + 6
            elif s.startswith("<!--", lt):
                m = _COMMENT_END.search(s, lt + 4)
                pos = m.end() if m else n
            else:
                pos = _bogus(s, lt + 2)
            continue
        if c == "?":
            pos = _bogus(s, lt + 2)
            continue
        if c == "/":
            c2 = s[lt + 2 : lt + 3]
            if _ALPHA.match(c2):
                tag = _tag(s, lt + 2, no_quote_after)
                if tag is None:
                    return
                pos = tag[3]
                yield Token("end", tag[0])
            elif c2 == ">":
                pos = lt + 3
            elif not c2:
                yield Token("text", data="</")
                return
            else:
                pos = _bogus(s, lt + 2)
            continue
        if not _ALPHA.match(c):
            yield Token("text", data="<")
            pos = lt + 1
            continue
        tag = _tag(s, lt + 1, no_quote_after)
        if tag is None:
            return
        name, attrs, selfclosing, pos = tag
        if name == "plaintext":
            yield Token("start", name, attrs)
            if pos < n:
                yield Token("text", data=s[pos:], raw=True)
            return
        if name in _RAW_END and not selfclosing:
            end = -1
            if no_end_after.get(name, n + 1) > pos:
                m = _RAW_END[name].search(s, pos)
                end = m.start() if m else -1
                if end < 0:
                    no_end_after[name] = pos
            if end < 0 and name in RCDATA:
                yield Token("start", name, attrs, selfclosing=True)  # unclosed: empty
                continue
            yield Token("start", name, attrs)
            stop = n if end < 0 else end
            if stop > pos:
                yield Token("text", data=s[pos:stop], raw=name in RAWTEXT)
            pos = stop
            continue
        yield Token("start", name, attrs, selfclosing)


# --------------------------------------------------------------------------- text


class _Writer:
    """One section's text: lines, with the whitespace rules of the module docstring."""

    __slots__ = ("cur", "lines", "prefix")

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.cur: list[str] = []
        self.prefix = ""

    def _put(self, s: str) -> None:
        if s:
            if not self.cur and self.prefix:
                self.cur.append(self.prefix)
                self.prefix = ""
            self.cur.append(s)

    def _flush(self, *, blank: bool) -> None:
        line = "".join(self.cur).rstrip(" \t\f")
        self.cur = []
        if line or blank:
            self.lines.append(line)

    def text(self, data: str, *, pre: bool) -> None:
        if pre:
            first, *rest = data.split("\n")
            self._put(first)
            for line in rest:
                self._flush(blank=True)
                self._put(line)
            return
        data = _WS_RUN.sub(" ", data)
        if data.startswith(" ") and (not self.cur or self.cur[-1].endswith(" ")):
            data = data[1:]
        self._put(data)

    def newline(self) -> None:
        self._flush(blank=False)

    def result(self) -> str:
        self._flush(blank=False)
        return "\n".join(self.lines).strip()


@dataclass(slots=True)
class _Open:
    name: str
    drops: bool  # its content is dropped
    effects: bool  # opened outside dropped content: its start and end shape the text
    cell: bool = False  # opened a cell of the innermost table


@dataclass(slots=True)
class _Table:
    cells: int = 0  # cells in the current row
    cell_open: bool = False


@dataclass(frozen=True, slots=True)
class HtmlText:
    """`title`: the document's title ("" when none). `sections`: (heading, text) in file
    order, each with text; heading "" for the text before the first heading."""

    title: str
    sections: list[tuple[str, str]]


def _norm(s: str) -> str:
    return _WS_RUN.sub(" ", s).strip()


class _Builder:
    def __init__(self) -> None:
        self.stack: list[_Open] = []
        self.counts: dict[str, int] = {}
        self.drop = 0  # open dropping elements
        self.head = 0  # open <head> elements
        self.pre = 0
        self.sectioning = 0
        self.tables: list[_Table] = []
        self.cells_open = 0
        self.capture: list[str] | None = None  # the text of the heading being read
        self.title = ""
        self.skip_lf = False
        self.sections: list[tuple[str, _Writer]] = [("", _Writer())]

    # ------------------------------------------------------------- stack

    @property
    def writer(self) -> _Writer:
        return self.sections[-1][1]

    def _push(self, e: _Open) -> None:
        self.stack.append(e)
        self.counts[e.name] = self.counts.get(e.name, 0) + 1
        self.drop += e.drops
        self.head += e.name == "head"
        if e.effects:
            self.sectioning += e.name in SECTIONING
            self.pre += e.name in PRE

    def _pop_to(self, i: int) -> None:
        while len(self.stack) > i:
            e = self.stack.pop()
            self.counts[e.name] -= 1
            self.drop -= e.drops
            self.head -= e.name == "head"
            if e.effects:
                self.sectioning -= e.name in SECTIONING
                self.pre -= e.name in PRE
                self._closed(e)

    def _close_in_table(self, names: frozenset[str]) -> None:
        """Pop to the outermost open element in `names` inside the innermost table."""
        if not self.counts.get("table"):
            return
        found = None
        for i in range(len(self.stack) - 1, max(-1, len(self.stack) - 1 - SCAN_LIMIT), -1):
            e = self.stack[i]
            if e.name in TABLE_SCOPE or e.drops:
                break
            if e.name in names:
                found = i
        if found is not None:
            self._pop_to(found)

    # ------------------------------------------------------------- output

    def _newline(self) -> None:
        if self.capture is not None:
            self.capture.append(" ")
        elif self.cells_open:
            self.writer.text(" ", pre=False)
        else:
            self.writer.newline()

    def _end_capture(self) -> None:
        if self.capture is not None:
            heading = _norm("".join(self.capture))
            self.capture = None
            if heading:
                self.sections.append((heading, _Writer()))

    def _opened(self, e: _Open) -> None:
        name = e.name
        if name in HEADINGS:
            self._end_capture()
            self._newline()
            self.capture = []
            return
        if self.capture is not None and name in BLOCK and _norm("".join(self.capture)):
            self._end_capture()  # an unclosed heading does not swallow the document
        if name in CELLS and self.tables:
            t = self.tables[-1]
            if t.cells:
                self.writer.text(" | ", pre=False)
            t.cells += 1
            if not t.cell_open:
                t.cell_open = True
                self.cells_open += 1
            e.cell = True
            return
        if name == "tr" and self.tables:
            t = self.tables[-1]
            if t.cell_open:
                t.cell_open = False
                self.cells_open -= 1
            t.cells = 0
        if name in BLOCK or name in CELLS or name == "br":
            self._newline()
        if name == "table":
            self.tables.append(_Table())
        elif name == "li" and not self.cells_open:
            self.writer.prefix = "- "
        elif name in ("pre", "listing"):
            self.skip_lf = True

    def _closed(self, e: _Open) -> None:
        name = e.name
        if name in HEADINGS and self.capture is not None:
            self._end_capture()
        if e.cell and self.tables:
            t = self.tables[-1]
            if t.cell_open:
                t.cell_open = False
                self.cells_open -= 1
            return
        if name == "table" and self.tables:
            t = self.tables.pop()
            if t.cell_open:
                self.cells_open -= 1
        if name in BLOCK or name in CELLS:
            self._newline()
        if name == "li":
            self.writer.prefix = ""

    # ------------------------------------------------------------- tokens

    def start(self, t: Token) -> None:
        name = t.name
        if self.stack and self.stack[-1].name == "head" and name not in HEAD_CONTENT:
            self._pop_to(len(self.stack) - 1)  # implied </head>
        if name in HEADINGS:
            if self.stack and self.stack[-1].name in HEADINGS:
                self._pop_to(len(self.stack) - 1)
        elif name in CELLS:
            self._close_in_table(CELLS)
        elif name == "tr":
            self._close_in_table(CELLS | {"tr"})
        elif name in TABLE_SECTIONS:
            self._close_in_table(CELLS | {"tr"} | TABLE_SECTIONS)
        void = name in VOID or (t.selfclosing and name in SELF_CLOSING)
        drops = not void and (name in DROP or (name in LANDMARKS and self.sectioning == 0))
        # Inside dropped content (or <head>) an element shapes nothing, except that a
        # <title> in <head> is the document's title.
        shapes = (self.drop == 0 and self.head == 0) or (name == "title" and self.drop == 0)
        e = _Open(name, drops=drops, effects=shapes)
        if shapes:
            self._opened(e)
        if not void:
            self._push(e)

    def end(self, name: str) -> None:
        if name == "br":  # </br> is <br> (HTML5)
            self.start(Token("start", "br"))
            return
        if not self.counts.get(name):
            return
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i].name == name:
                self._pop_to(i)
                return

    def text(self, t: Token) -> None:
        data = t.data if t.raw else unescape(t.data)
        if self.skip_lf:
            self.skip_lf = False
            if data.startswith("\n"):
                data = data[1:]
        if self.stack and self.stack[-1].name == "title":
            if self.stack[-1].effects and not self.title:
                self.title = _norm(data)
            return
        if self.stack and self.stack[-1].name == "head":
            if not data.strip(_HTML_WS):
                return
            self._pop_to(len(self.stack) - 1)  # body text implies </head>
        if self.drop or self.head:
            return
        if self.capture is not None:
            self.capture.append(data)
            return
        self.writer.text(data, pre=self.pre > 0 and not self.cells_open)

    def feed(self, t: Token) -> None:
        if t.kind == "text":
            self.text(t)
            return
        self.skip_lf = False
        if t.kind == "start":
            self.start(t)
        else:
            self.end(t.name)

    def finish(self) -> HtmlText:
        self._pop_to(0)
        self._end_capture()
        out = [(h, body) for h, w in self.sections if (body := w.result())]
        return HtmlText(self.title, out)


def extract_html(text: str) -> HtmlText:
    """The title and sections of an HTML document (see the module docstring)."""
    b = _Builder()
    for t in tokens(text.replace("\r\n", "\n").replace("\r", "\n")):
        b.feed(t)
    return b.finish()


# --------------------------------------------------------------------------- decoding

# Printable ASCII (no backslash), whitespace, and an escape the *_escape codecs would decode.
_ASCII_PROBE = bytes(range(0x20, 0x7F)).replace(b"\\", b"") + b"\t\n\r\\u0041"
_CHARSET_IN_CONTENT = re.compile(
    r"charset[\t\n\f\r ]*=[\t\n\f\r ]*[\"']?([^\t\n\f\r \"';]+)", re.IGNORECASE | re.ASCII
)


def declared_charset(data: bytes) -> str | None:
    """The charset the first `<meta>` declaring one names, read as Latin-1 (ASCII is what
    matters), or None."""
    for t in tokens(data.decode("latin-1")):
        if t.kind != "start" or t.name != "meta":
            continue
        label = t.attrs.get("charset", "").strip(_HTML_WS)
        if (
            not label
            and t.attrs.get("http-equiv", "").strip(_HTML_WS).translate(_ASCII_LOWER)
            == "content-type"
        ):
            m = _CHARSET_IN_CONTENT.search(t.attrs.get("content", ""))
            label = m.group(1) if m else ""
        if label:
            return label
    return None


def decode_html(data: bytes) -> str:
    """The text of an HTML file (see the module docstring); ExtractError when undecodable."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        label = declared_charset(data)
        if label is None:
            raise ExtractError("not UTF-8 and declares no charset (<meta charset>)") from None
        shown = repr(label[:40])
        try:
            codecs.lookup(label)
            probe = _ASCII_PROBE.decode(label)
        except UnicodeError:  # a text codec that cannot read ASCII bytes (utf-16, ...)
            probe = ""
        except (LookupError, ValueError):  # unknown, or not a text codec (rot13, hex)
            raise ExtractError(f"unknown charset {shown}") from None
        if probe != _ASCII_PROBE.decode("ascii"):
            raise ExtractError(f"charset {shown} is not ASCII-compatible")
        try:
            text = data.decode(label)
        except (UnicodeError, ValueError):
            raise ExtractError(f"declares charset {shown} but is not valid {label[:40]}") from None
    return text.replace("\r\n", "\n").replace("\r", "\n")
