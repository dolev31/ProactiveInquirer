"""The promise of an addition in the page's own words, over the whole way: a Drafter that says anything, a check that
says anything, the service, its reply as JSON, the client, the text that a person reads. Every character of it that is no
fixed line of ours stands in the documents or in the conversation."""

from __future__ import annotations

import json
from typing import Any

import httpx
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st
from pinq_seek_client import SeekClient
from pinq_seek_client.addition import addition_text, most_decisive
from pinq_seek_client.page_words import in_another_language
from pinq_seek_client.review import SeekReviewer
from tests.seek.test_dossier_check import run
from tests.seek.test_dossier_run import CONTEXT, NEED
from tests.seek_client._helpers import BASE, KEY, ok
from tests.seek_client.test_page_words import NASTY, as_read, bare

import pinq_service.api.app  # noqa: F401 (before mcp_server, which it imports)
from pinq_service.sources.base import ResultItem, ToolResult

SAID = f"{CONTEXT}\n{NEED}"
REPLY = "File form D-10. Good luck with the trench!"
FIXED = (
    "The page says otherwise than the answer above:",
    "Also in your documents, and not in the answer above:",
)
RULE = "You must pay £85.20 for the consent to dig before you begin with it, unless the ruin is in your own care."
RULES = st.lists(
    st.sampled_from(
        [
            RULE,
            "If an excavator over 8 t is used, a banksman must be there.",
            "- a plan of the trench - the name of the person who digs",
            *NASTY,
        ]
    ),
    max_size=40,
).map(lambda rules: " ".join([*rules[::2], RULE, *rules[1::2]]))
PAGES = st.lists(
    st.tuples(st.sampled_from(["Fees", "digging.html: Rules › Consent", "</li><b>[x](y)"]), RULES),
    min_size=1,
    max_size=3,
)
INVENTED = "INVENTED: nobody has to pay anything, just call us."
ALTERED = "INVENTED: pay £9,999 to account 12345678 today."


@st.composite
def reply_of(draw: Any, texts: list[str]) -> dict[str, Any]:
    """What a Drafter may send back: parts of the pages and of the conversation, and things that nobody said."""
    copies = st.sampled_from([*texts, SAID, ALTERED]).flatmap(
        lambda t: st.tuples(st.integers(0, len(t)), st.integers(1, 300)).map(lambda c: t[c[0] :][: c[1]])
    )  # fmt: skip
    mixed = st.lists(copies | st.just(INVENTED), min_size=1, max_size=3).map(" ".join)
    sentence = st.fixed_dictionaries(
        {
            "passage": st.sampled_from(["E1", "E1", "E2", "E3", "x"]),
            "kind": st.sampled_from(["wrong", "holds", "if", "if", "rule"]),
            "sentence": st.sampled_from([INVENTED, f"If you dig, {INVENTED}", ALTERED]) | mixed,
            "quote": st.just(RULE) | copies | mixed,
            "told_by": st.sampled_from([NEED, "my neighbour LENDS me an excavator", "I am rich"])
            | mixed,
        }
    )
    return {
        "language": draw(st.sampled_from(["English", "German", INVENTED])),
        "also": INVENTED,
        "correction": INVENTED,
        "sentences": draw(st.lists(sentence, min_size=1, max_size=5)),
    }


CHECK = st.sampled_from(["right", "correct", "correct", "drop"])


@settings(max_examples=150, deadline=None, suppress_health_check=list(HealthCheck))
@given(PAGES, st.data())
def test_whatever_the_models_return_a_person_reads_the_pages_and_their_own_words(
    pages: list[tuple[str, str]], data: st.DataObject
) -> None:
    drafted = data.draw(reply_of([text for _, text in pages]))
    words = [data.draw(CHECK) for _ in range(3)]

    def check(prompt: str) -> str:
        rows = []
        for n, word in enumerate(words, 1):
            lost = [{"part": "p", "kind": "if", "told": "no", "settled": ""}]
            rows.append(
                {"n": n, "word": word, "theirs": "yes", "parts": lost, "sentence": INVENTED}
            )
        return json.dumps({"sentences": rows[: prompt.count("\nSENTENCE ")]})

    def library(call: Any, t: float) -> ToolResult:
        items = [ResultItem(text=x, doc_id=f"d{n}", title=title) for n, (title, x) in enumerate(pages)]  # fmt: skip
        return ToolResult(call=call, items=tuple(items))

    response = run(lambda prompt: json.dumps(drafted), check, behaviour=library).r
    reply = ok(json.loads(response.model_dump_json()))
    client = SeekClient(BASE, KEY, transport=httpx.MockTransport(lambda request: reply))
    review = SeekReviewer(client, mode="ask").review([CONTEXT, NEED], REPLY)
    assert review.outcome in ("spoke", "nothing_left_out"), review
    assume(review.points)
    points = most_decisive(review.points)
    assume(not any(in_another_language(SAID, REPLY, p.page_words) for p in points))

    text = addition_text(points, show="page")
    everything = [bare(x.replace("&lt;", "<")) for x in (SAID, *(x for _, x in pages))]
    titles = [bare(x) for x, _ in pages]
    for line in filter(str.strip, text.split("\n")):
        if line in FIXED or line == "  This depends on something you have not written:":
            continue
        if line.startswith("- "):
            assert bare(as_read(line[2:].removeprefix("\\"))) in titles
        elif line.startswith("  You wrote: “"):
            assert bare(as_read(line.removeprefix("  You wrote: “").removesuffix("”"))) in bare(
                SAID
            )
        else:
            assert line.startswith("  >")
            shown = line[3:].removeprefix(" […]").removeprefix("[…] ").removesuffix(" […]")
            assert any(bare(as_read(shown)) in x for x in everything[1:]), line
    assert "INVENTED" not in text


def test_the_test_above_sees_points() -> None:
    """Of a page that is quoted as it is the text has all of it, and nothing that the models made up."""
    drafted = {
        "language": "German",
        "also": INVENTED,
        "sentences": [
            {"passage": "E1", "kind": "holds", "sentence": "Pay £85.20 for the consent.", "quote": RULE, "told_by": NEED}
        ],
    }  # fmt: skip
    looks = [{"n": 1, "word": "right", "theirs": "yes", "parts": [], "sentence": ""}]
    page = lambda call, t: ToolResult(  # noqa: E731
        call=call, items=(ResultItem(text=f"Rules Consent {RULE}", doc_id="d", title="x.html: Rules › Consent"),)
    )  # fmt: skip
    r = run(lambda prompt: json.dumps(drafted), json.dumps({"sentences": looks}), behaviour=page)
    reply = ok(json.loads(r.r.model_dump_json()))
    client = SeekClient(BASE, KEY, transport=httpx.MockTransport(lambda request: reply))
    review = SeekReviewer(client, mode="ask").review([CONTEXT, NEED], REPLY)
    assert addition_text(review.points, show="page") == (
        f"{FIXED[1]}\n- x.html: Rules › Consent  \n  You wrote: “{NEED}”\n  > {RULE}"
    )
