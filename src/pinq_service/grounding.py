"""Context grounding: the ONE service-issued ask, derived from the caller context without a model.

WHY. In gate 2 on 2Wiki, with a
hop handed over in the context, the trained Questioner skips retrieving it (a question naming
the context's entity in 70.5% -> 27.0% of runs), and the citing answerer, bound to the
numbered evidence, then refuses to state the fact only the context holds ("does not give
Anna Margarete Stegmann's birth date"): -0.223 answer_correct on comparison questions. A
deterministic retrieval of the context's own subject, issued by the service and not by the
policy, puts the corroborating (or contradicting) paragraph into the
numbered evidence on every unit, at no LLM call and without making `Inquirer.act` any more
budget-aware.

THE RULE (`GROUNDING_VERSION`), a pure function of the context text:
- paragraphs: the context split on blank lines (lines holding only whitespace); each
  stripped, empty ones dropped;
- a paragraph's KEY: its TITLE LINE when it has one (at least two lines, the first at most
  `TITLE_MAX_CHARS` characters and not ending with sentence punctuation `. ! ? : ; ,`),
  else its FIRST SENTENCE (the paragraph with its whitespace collapsed, up to the first
  `.`, `!` or `?` (closing quotes and brackets kept) that ends the text or is followed by
  whitespace and an upper-case letter or digit, so "U.S. state" is not a sentence end);
  cut to `MAX_KEY_CHARS` at a word boundary;
- keys are folded and stripped of fence markers (`prompt_safety.defang`: the ask reaches
  the Questioner's history and the Drafter's prompt, like any question), whitespace
  collapsed, and de-duplicated by `guards.normalize_question`; a key with no letter or digit
  is dropped;
- the asks: with `max_asks = 1` (the default) ONE ask, the first two keys joined by "; "
  (a two-paragraph context names both subjects in one BM25 query); with `max_asks = m >= 2`,
  one ask per key, the first m keys.

The context is read as the compiler renders it (stripped, cut at
`compiler.MAX_CONTEXT_CHARS`), so the ask never draws on text the prompts do not hold. No
context, or no key: no ask.

The asks are issued by `guards.GuardedInquirer` before the policy's first act and marked
with `GROUNDING_RATIONALE` (not rendered in any prompt: `render_history` shows question
text only). docs/SEEK.md, "Context grounding".
"""

from __future__ import annotations

import re

from pinq_service.prompt_safety import defang

GROUNDING_VERSION = "seek-grounding-v1"
GROUNDING_RATIONALE = "seek: grounding ask issued by the service from the caller context"
MAX_KEY_CHARS = 200
TITLE_MAX_CHARS = 120
MAX_CONTEXT_CHARS = 16000  # compiler.MAX_CONTEXT_CHARS (a test pins the two equal)
_BLANK_LINE = re.compile(r"\n[ \t\r\f\v]*\n")
_NOT_TITLE_END = tuple(".!?:;,")
_SENTENCE_END = re.compile(r"[.!?][\"'”’)\]]*(?=\s+[A-Z0-9]|\s*$)")
_WORDLIKE = re.compile(r"[^\W_]")


def paragraphs(context: str) -> list[str]:
    """The context's paragraphs: split on blank lines, stripped, empty ones dropped."""
    text = context.replace("\r\n", "\n")
    return [p.strip() for p in _BLANK_LINE.split(text) if p.strip()]


def _cut(text: str, limit: int = MAX_KEY_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    space = head.rfind(" ")
    return (head[:space] if space > 0 else text[:limit]).rstrip()


def paragraph_key(paragraph: str) -> str:
    """The paragraph's title line, else its first sentence (module docstring), cut."""
    lines = [ln.strip() for ln in paragraph.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    first = lines[0]
    if len(lines) >= 2 and len(first) <= TITLE_MAX_CHARS and not first.endswith(_NOT_TITLE_END):
        return _cut(" ".join(first.split()))
    flat = " ".join(" ".join(lines).split())
    m = _SENTENCE_END.search(flat)
    return _cut(flat[: m.end()] if m else flat)


def _clean(key: str) -> str:
    return " ".join(defang(key).split())


def grounding_asks(context: str, max_asks: int) -> tuple[str, ...]:
    """The grounding asks for `context` (module docstring); () without context or keys."""
    if max_asks < 1:
        raise ValueError(f"max_asks must be >= 1, not {max_asks}")
    from pinq_service.guards import normalize_question  # guards imports this module

    context = context.strip()[:MAX_CONTEXT_CHARS]
    keys: list[str] = []
    seen: set[str] = set()
    for p in paragraphs(context):
        key = _clean(paragraph_key(p))
        norm = normalize_question(key)
        if not _WORDLIKE.search(key) or not norm or norm in seen:
            continue
        seen.add(norm)
        keys.append(key)
    if not keys:
        return ()
    if max_asks == 1:
        return ("; ".join(keys[:2]),)
    return tuple(keys[:max_asks])
