"""`draft.mode` "ask" (pinq_service/ask.py): the Questioner always asks what else could decide the case, the documents
answer, and the Drafter reads the best passages with the reply and writes what is missing, or nothing. Two model calls."""

from __future__ import annotations

import json
from typing import Any

import pytest
from tests.seek.test_dossier_run import CONTEXT, NEED, Clock, Run, boom, library

import pinq_service.api.app  # noqa: F401 (before mcp_server, which it imports)
from pinq_adapters.llm.litellm_client import DEFAULT_REASONING_HEADROOM
from pinq_service import ask
from pinq_service import dossier as d
from pinq_service.models import LeftOutOut
from pinq_service.settings import Settings
from pinq_service.sources.base import ToolCall, ToolResult, error_result

DRAFT = "File form D-10. Good luck with the trench!"
FEE = "The fee for consent to dig is £85.20."
CREW = "If an excavator over 8 t is used, a banksman must be present."
DRAFTER = ask.role(Settings())


def asks(*queries: str) -> str:
    return json.dumps({"situation": [{"detail": "a detail", "query": q} for q in queries]})


def label(prompt: str, words: str) -> str:
    """The label of the passage that has `words`."""
    block = next(b for b in prompt.split("<<<E")[1:] if words in b)
    return f"E{block.split(' ', 1)[0]}"


def says(*rows: tuple[str, str, str], quote: str = "", **more: Any) -> Any:
    """A Drafter that has a sentence about each passage: (words in it, kind, sentence)."""

    def reply(prompt: str) -> str:
        out = [
            {"passage": label(prompt, w), "kind": k, "sentence": s, "quote": quote or w}
            for w, k, s in rows
        ]
        return json.dumps({"language": "English", "sentences": out} | more)

    return reply


def run(drafter: Any, asker: Any = None, *, text: str = DRAFT, searched: bool = True, **kw: Any):
    script = {
        d.PLANNER_ROLE: asker or (lambda prompt: asks("Fees Schedule", "excavator")),
        DRAFTER: drafter if callable(drafter) else (lambda prompt: drafter),
    }
    script |= {d.PLANNER_BACKUP_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: boom}
    draft = {"text": text, "mode": "ask", "searched": searched}
    # the Drafter's sentences as they are before the check, which has tests of its own (test_dossier_check.py)
    settings = kw.pop("settings", None) or Settings()
    settings = settings.model_copy(update={"dossier_check_points": False})
    return Run(script, draft=draft, settings=settings, **kw)


def left_out(r: Run) -> LeftOutOut:
    assert r.r.dossier is not None and r.r.dossier.left_out is not None
    return r.r.dossier.left_out


PAY = (FEE, "holds", "Pay £85.20 for the consent.")
HAVE = (CREW, "if", "If the excavator is over 8 t, a banksman must be present.")


def test_two_calls_and_the_sentences_with_the_words_they_rest_on() -> None:
    r = run(says(PAY, HAVE))
    out = left_out(r)
    assert (out.status, out.why, out.questions) == ("ok", "", ("Fees Schedule", "excavator"))
    assert [(p.reason, p.text, p.quote, p.doc_id, p.title) for p in out.points] == [
        ("holds", PAY[2], FEE, "fees", "Fees Schedule"),
        ("if", HAVE[2], CREW, "machine", "Plant"),
    ]
    assert r.roles == [d.PLANNER_ROLE, DRAFTER]
    shown = {e.id: e for e in r.r.evidence}
    assert [shown[p.evidence_id].doc_id for p in out.points] == ["fees", "machine"]
    assert all(p.heading is None for p in out.points)
    block = r.out.persistence_record()["seek_dossier"]
    assert (block["passages_cited"], block["passages_shown"], len(block["read"])) == (2, 2, 4)


def test_the_questioner_reads_the_person_the_reply_and_what_their_own_words_find() -> None:
    """That look costs no model call, and shows it whose documents these are and what they are called."""
    r = run(says())
    (prompt,) = r.llms.llm.prompts[d.PLANNER_ROLE]
    assert all(words in prompt for words in (NEED, CONTEXT, DRAFT, "See the Fees Schedule."))
    assert FEE not in prompt and CREW not in prompt


def test_a_document_that_those_pages_name_is_looked_up_whatever_the_questioner_asks() -> None:
    r = run(says(PAY), lambda prompt: asks("nothing has this"))
    assert [p.doc_id for p in left_out(r).points] == ["fees"]
    assert left_out(r).questions == ("nothing has this",)


def test_the_drafter_reads_the_person_the_reply_and_the_first_passages() -> None:
    r = run(says())
    (prompt,) = r.llms.llm.prompts[DRAFTER]
    assert all(words in prompt for words in (NEED, CONTEXT, DRAFT, FEE, CREW))
    few = run(says(), settings=Settings(dossier_ask_passages=2))
    (prompt,) = few.llms.llm.prompts[DRAFTER]
    assert prompt.count("<<<E") == 1 + 2  # the rules name the fence once


def test_nothing_to_add_is_an_answer() -> None:
    out = left_out(run(says()))
    assert (out.status, out.points, len(out.questions)) == ("ok", (), 2)


def test_a_reply_without_a_question_that_is_not_in_the_form_is_asked_for_again() -> None:
    replies = iter([asks(), asks("excavator")])
    r = run(says(HAVE), lambda prompt: next(replies))
    assert len(left_out(r).points) == 1 and r.roles == [d.PLANNER_ROLE] * 2 + [DRAFTER]
    out = left_out(run(says(), lambda prompt: asks()))
    assert out.status == "failed" and "questioner" in out.why


# as DeepSeek 4.1 Flash and gpt-oss-120b wrote it, about "How many prime numbers are there from 1 to 50?":
# the request ended as failed
NOTHING = (
    '{"organisation": "", "situation": [], "searches": []}',
    '{\n  "organisation": "",\n  "situation": [],\n  "searches": []\n}',
)


@pytest.mark.parametrize("reply", NOTHING)
def test_a_questioner_that_leaves_both_lists_empty_has_nothing_to_ask(reply: str) -> None:
    r = run(boom, lambda prompt: reply)
    out = left_out(r)
    assert (out.status, out.points, out.questions) == ("ok", (), ())
    assert out.why == "the questioner has nothing to ask"
    assert r.roles == [d.PLANNER_ROLE]  # neither it nor its backup is asked again, and no Drafter
    assert {c.arguments["query"] for c in r.calls} == {NEED}  # and nothing is searched after it
    assert r.r.dossier is not None and r.r.dossier.complete


@pytest.mark.parametrize(
    "reply",
    [
        "There are 15 prime numbers from 1 to 50.",
        '{"answer": "15"}',
        '{"organisation": "", "situation": []}',
        '{"organisation": "", "situation": [], "searches": null}',
        '{"organisation": "", "situation": [{"detail": "a number"}], "searches": []}',
        '{"organisation": "", "situation": [], "searches": [""]}',
        '{"organisation": "", "situation": [], "searches": []',
        "",
    ],
)
def test_no_other_reply_is_taken_for_nothing_to_ask(reply: str) -> None:
    out = left_out(run(says(), lambda prompt: reply))
    assert out.status == "failed" and out.why.startswith("the questioner failed")


def test_nothing_to_ask_says_nothing_when_the_first_look_up_had_no_reply() -> None:
    lost = lambda call, t: error_result(call, "timeout")  # noqa: E731
    out = left_out(run(says(), lambda prompt: NOTHING[0], behaviour=lost))
    assert out.status == "failed"


TWO = Settings(dossier_ask_askers=2)


def by_asker(own: str, other: str) -> Any:
    """The planner's model is asked twice: once with the reply before it, once without."""
    return lambda prompt: own if DRAFT in prompt else other


def test_two_askers_put_the_case_in_different_words_and_all_of_them_are_searched() -> None:
    words = by_asker(asks("nothing has this", "Fees Schedule"), asks("excavator", "fees schedule"))
    r = run(says(HAVE), words, settings=TWO)
    assert r.roles == [d.PLANNER_ROLE] * 2 + [DRAFTER]
    assert left_out(r).questions == ("nothing has this", "excavator", "Fees Schedule")
    assert [p.doc_id for p in left_out(r).points] == ["machine"]
    names = {t.name for t in d.templates_of(TWO, r.request.draft)}
    assert d.FOLLOW_UP_TEMPLATE.name in names
    assert d.FOLLOW_UP_TEMPLATE.name not in {
        t.name for t in d.templates_of(Settings(), r.request.draft)
    }


@pytest.mark.parametrize("silent", ["own", "other"])
def test_one_asker_that_fails_or_has_nothing_to_ask_leaves_the_others_questions(
    silent: str,
) -> None:
    for nothing in ("no list", asks()):
        pair = (nothing, asks("excavator")) if silent == "own" else (asks("excavator"), nothing)
        out = left_out(run(says(HAVE), by_asker(*pair), settings=TWO))
        assert (out.status, out.questions, len(out.points)) == ("ok", ("excavator",), 1)


def test_of_two_askers_the_one_that_sees_the_reply_says_whether_there_is_nothing_to_ask() -> None:
    out = left_out(run(says(HAVE), by_asker(NOTHING[0], asks("excavator")), settings=TWO))
    assert (out.status, out.questions, len(out.points)) == ("ok", ("excavator",), 1)
    for other in (NOTHING[0], "no list"):
        r = run(boom, by_asker(NOTHING[0], other), settings=TWO)
        assert (left_out(r).status, left_out(r).why) == ("ok", "the questioner has nothing to ask")
    out = left_out(run(says(), by_asker("no list", NOTHING[0]), settings=TWO))
    assert out.status == "failed"


def test_when_neither_asker_asks_the_questioner_has_failed() -> None:
    out = left_out(run(says(), by_asker("no list", asks()), settings=TWO))
    assert out.status == "failed" and "questioner" in out.why


@pytest.mark.parametrize(
    ("row", "quote", "why"),
    [
        ((FEE, "holds", "Pay £85.20."), "The fee is eighty-five pounds and more.", "quote"),
        ((FEE, "holds", "Pay £85.20 within 14 days."), "", "14"),
        ((FEE, "holds", "Pay £85.20. " + "Please. " * 90), "", "long"),
        ((FEE, "maybe", "Pay £85.20."), "", "kind"),
    ],
    ids=["a quote that is not there", "a value that is not there", "too long", "no such kind"],
)
def test_a_sentence_that_does_not_hold_is_dropped(
    row: tuple[str, str, str], quote: str, why: str
) -> None:
    out = left_out(run(says(row, quote=quote)))
    assert out.status == "ok" and out.points == () and why in out.why


def test_a_passage_that_does_not_exist_is_dropped() -> None:
    row = {"passage": "E99", "kind": "holds", "sentence": "Pay £85.20.", "quote": FEE}
    out = left_out(run(json.dumps({"language": "English", "sentences": [row]})))
    assert out.points == () and "E99" in out.why


def test_a_value_that_the_reply_has_may_be_corrected() -> None:
    row = (FEE, "wrong", "The fee is £85.20, not £70 as I wrote.")
    out = left_out(run(says(row), text="Pay £70 and file form D-10."))
    assert [p.reason for p in out.points] == ["wrong"]


def test_at_most_three_and_one_rule_once() -> None:
    out = left_out(run(says(PAY, PAY, HAVE)))
    assert [p.doc_id for p in out.points] == ["fees", "machine"]
    pond = ("A pond needs no consent.", "holds", "A pond needs no consent.")
    form = ("Consent to dig is requested on form D-10.", "holds", "Use form D-10.")
    assert len(left_out(run(says(PAY, HAVE, pond, form))).points) == ask.MOST == 3


def test_in_another_language_the_heading_is_the_drafters() -> None:
    row = (FEE, "holds", "Zahlen Sie £85,20.")
    more = {"language": "German", "also": "Was die Unterlagen auch sagen:", "correction": "Falsch:"}
    (p,) = left_out(run(says(row, **more))).points
    assert (p.heading, p.text) == ("Was die Unterlagen auch sagen:", "Zahlen Sie £85,20.")
    (p,) = left_out(
        run(says(row, language="German", also=""))
    ).points  # the sentence is no worse for it
    assert p.heading is None


# -------------------------------------------------- a draft that became too long: it was cut

FLASH = "openai/deepseek-4-1-flash"


def told(body: dict[str, Any]) -> Settings:
    """The Drafter's model, and what each request to it says about thinking."""
    return Settings(dossier_assessor_model=FLASH, model_extra_body={FLASH: body})


QUIET = told({"chat_template_kwargs": {"enable_thinking": False}})


def cut(whole: Any, at: str) -> Any:
    """`whole`, a Drafter, whose reply ends in the middle of the sentence that has `at`."""

    def reply(prompt: str) -> str:
        text = whole(prompt)
        return text[: text.index(at) + len(at) // 2]

    return reply


POND = ("A pond needs no consent.", "holds", "A pond needs no consent.")


def test_of_a_draft_that_was_cut_the_whole_sentences_are_told() -> None:
    """A draft may have 20 sentences and more where three were asked for."""
    r = run(cut(says(PAY, HAVE, POND), POND[2]))
    out = left_out(r)
    assert (out.status, [p.text for p in out.points]) == ("ok", [PAY[2], HAVE[2]])
    assert "the draft was cut" in out.why and "2 sentences" in out.why
    assert r.roles == [d.PLANNER_ROLE, DRAFTER]  # and it is not asked for again
    texts = [x["text"] for x in r.out.persistence_record()["seek_dossier"]["drafted"]]
    assert texts == [PAY[2], HAVE[2]]


def test_a_cut_draft_goes_through_the_same_checks_and_has_at_most_three() -> None:
    form = ("Consent to dig is requested on form D-10.", "holds", "Use form D-10.")
    false = (FEE, "holds", "Pay £99.99 for the consent.")
    out = left_out(run(cut(says(false, HAVE, PAY, POND, form, form), form[2])))
    assert [p.text for p in out.points] == [HAVE[2], PAY[2], POND[2]]
    assert "£99.99" in out.why or "99.99" in out.why


def test_the_language_and_the_word_for_each_passage_are_kept_of_a_cut_draft() -> None:
    whole = json.dumps(
        {
            "language": "German",
            "passages": [{"passage": "E1", "word": "told"}, {"passage": "E2", "word": "holds"}],
            "sentences": [{"passage": "E2", "kind": "holds", "sentence": "Ja.", "quote": "q"}] * 2,
            "also": "Was die Unterlagen auch sagen:",
        }
    )
    got = ask.parse(whole[: whole.rindex('"sentence"')])
    assert got is not None and got.cut and len(got.sentences) == 1
    assert (got.language, dict(got.words)) == ("german", {0: "told", 1: "holds"})
    after = ask.parse(whole[: whole.index("}]") + 1 + whole[whole.index("}]") + 1 :].rindex("}")])
    assert after is not None and after.cut  # cut between two sentences


def test_a_cut_draft_without_one_whole_sentence_has_failed_as_before() -> None:
    out = left_out(run(cut(says(PAY, HAVE), PAY[2])))
    assert (out.status, out.points) == ("failed", ()) and "drafter" in out.why


@pytest.mark.parametrize(
    "reply",
    [
        '{"language": "English", "sentences": [{"passage": "E1", "sentence": "He said "no".", "quote": "q"}]}',
        '{"sentences": [{"passage": "E1", "sentence": "One.", "quote": "q"}, {"passage" "E2"}]}',
        '{"sentences": [{"passage": "E1", "sentence": "One.", "quote": "q"}, {"passage" "E2"}]}\n```',
        "No JSON at all",
        "",
    ],
)
def test_a_reply_that_ends_and_is_not_in_the_form_is_not_taken_for_a_cut_one(reply: str) -> None:
    assert ask.parse(reply) is None


def test_a_draft_that_was_not_cut_is_read_as_before() -> None:
    got = ask.parse(json.dumps({"language": "English", "sentences": []}))
    assert got is not None and not got.cut and got.sentences == ()


@pytest.mark.parametrize(
    ("body", "sent"),
    [
        ({"chat_template_kwargs": {"enable_thinking": False}}, 2400),
        ({"reasoning_effort": "none"}, 2400),
        ({"chat_template_kwargs": {"enable_thinking": True}}, 9000),
        ({}, 9000),
    ],
)
def test_the_length_is_capped_for_a_model_that_only_writes(body: dict[str, Any], sent: int) -> None:
    """The client sends three times what it is given, as room for thinking."""
    r = run(says(PAY), settings=told(body))
    given = {k["role"]: k["max_tokens"] for k in r.llms.llm.kwargs}[DRAFTER]
    assert int(given * DEFAULT_REASONING_HEADROOM) == sent


def test_the_backup_that_thinks_keeps_its_room() -> None:
    script = {d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: says(PAY)}
    script[d.PLANNER_ROLE] = lambda prompt: asks("Fees Schedule")
    quiet = QUIET.model_copy(update={"dossier_check_points": False})
    r = Run(script, draft={"text": DRAFT, "mode": "ask"}, settings=quiet)
    got = {k["role"]: k["max_tokens"] for k in r.llms.llm.kwargs}
    assert (got[d.ASSESSOR_ROLE], got[d.ASSESSOR_BACKUP_ROLE]) == (800, ask.MAX_TOKENS)


# ----------------------------------------------------------------------------- a greeting


@pytest.mark.parametrize(
    ("message", "reply", "searched", "ends"),
    [
        ("Thanks, that helps!", "You are welcome.", False, True),
        ("תודה רבה!", "בשמחה.", False, True),
        ("Thanks, that helps!", "You are welcome.", True, False),  # it looked something up
        ("And for my son?", "The same.", False, False),
        ("I fell on site 3", "Get well soon.", False, False),
        ("Thanks!", "You are welcome. The fee is 70 EUR.", False, False),
        ("I am going to take the old asbestos roof down myself on the weekend.", "Good luck!", False, False),
        ("Thanks!", "You are welcome. " + "Keep the form with your papers. " * 6, False, False),
    ],
)  # fmt: skip
def test_only_a_greeting_ends_it_before_the_first_call(
    message: str, reply: str, searched: bool, ends: bool
) -> None:
    r = run(says(), need=message, text=reply, searched=searched)
    assert (r.roles == []) == ends
    assert left_out(r).status == "ok" and bool(left_out(r).questions) != ends


# ----------------------------------------------------------------------------- when a step fails


def test_a_drafter_that_fails_is_named_and_nothing_is_told() -> None:
    for reply in (boom, "no JSON", json.dumps({"language": "English"})):
        out = left_out(run(reply))
        assert out.status == "failed" and out.why and out.points == ()


def test_when_nothing_is_found_the_drafter_is_not_asked() -> None:
    r = run(boom, lambda prompt: asks("nothing has this"), need="What of owls?")
    assert r.roles == [d.PLANNER_ROLE] and left_out(r).status == "ok"
    assert r.r.dossier is not None and r.r.dossier.status == "no_evidence"


# ----------------------------------------------------------------------------- one look more


def test_what_the_drafter_misses_is_looked_up_once_when_it_is_set() -> None:
    first = says(PAY, missing=["excavator"])
    replies = iter([first, says(PAY, HAVE, missing=["excavator, once more"])])
    asker = lambda prompt: asks("Fees Schedule")  # noqa: E731
    r = run(lambda p: next(replies)(p), asker, settings=Settings(dossier_ask_looks=2))
    assert r.roles == [d.PLANNER_ROLE, DRAFTER, DRAFTER]
    assert [p.doc_id for p in left_out(r).points] == ["fees", "machine"]
    assert left_out(r).questions == ("Fees Schedule", "excavator")
    r = run(first, asker, settings=Settings(dossier_ask_looks=1))
    assert r.roles == [d.PLANNER_ROLE, DRAFTER] and len(left_out(r).points) == 1


def test_a_second_look_that_fails_costs_nothing_of_the_first() -> None:
    replies = iter([says(PAY, missing=["excavator"]), boom])
    asker = lambda prompt: asks("Fees Schedule")  # noqa: E731
    r = run(lambda p: next(replies)(p), asker, settings=Settings(dossier_ask_looks=2))
    assert [p.doc_id for p in left_out(r).points] == ["fees"]


# ----------------------------------------------------------------------------- the words of a condition


@pytest.mark.parametrize(
    ("quote", "sentence", "kind", "fault"),
    [
        ("You should take advice.", "You must take advice.", "holds", "strength"),
        ("You should take advice.", "You should take advice.", "holds", ""),
        ("You should take advice. You must sign it.", "You must sign it.", "holds", ""),
        ("Pay the fee.", "You must pay the fee.", "holds", ""),
        ("You may appeal within 14 days.", "You have to appeal within 14 days.", "holds", "strength"),
        ("If the van is over 3.5 t, pay the levy.", "Pay the levy.", "if", "condition"),
        ("If the van is over 3.5 t, pay the levy.", "Pay the levy if it is over 3.5 t.", "if", ""),
        ("If the van is over 3.5 t, pay the levy.", "Pay the levy.", "holds", "condition"),
        ("If the van is over 3.5 t, pay the levy.", "Because your van is over 3.5 t, pay it.", "holds", ""),
        ("Unless you are a tenant, pay the levy.", "As an owner you pay the levy.", "holds", ""),
        ("Pay the levy.", "Pay the levy.", "holds", ""),
        ("It can be sent by post.", "It must be sent by post.", "holds", "strength"),
        ("Join if you are registered.", "To join you must be registered.", "holds", ""),
        ("Pay by a charge on the bill. If you move, you stop paying.", "You pay by a charge on the bill.", "holds", ""),
        ("Pay by a charge on the bill. If you move, you stop paying.", "You pay by a charge on the bill.", "if", "condition"),
        ("It can be sent by post.", "It must be signed.", "holds", ""),
        ("Make sure that vans can still pass.", "Vans must still be able to pass.", "holds", ""),
        ("You have 3 blocks of leave, more if you allow it.", "You have 3 blocks of leave.", "holds", ""),
        ("Your car must have an MOT (if it is old) and 4 wheels.", "Your car must have 4 wheels.", "holds", ""),
        ("Only if you are registered can you join.", "You can join.", "holds", "condition"),
        # right sentences that an earlier form of this check stopped
        ("A handler may pass up to 400 EUR. Estimates above go to a leader.", "Above 400 EUR it must go to a leader.", "if", ""),
        ("Send form FM1 to show why you could not go.", "You must send form FM1 to show why you could not go.", "holds", ""),
        ("It is only fair if you act reasonably.", "You must act reasonably, or the dismissal may be unfair.", "holds", ""),
        ("Prove that you trade: bank statements, if appropriate advertising.", "You must prove that you trade.", "holds", ""),
        ("You can apply online for the visa. You must do this to travel.", "To travel you must apply online.", "holds", ""),
    ],
)  # fmt: skip
def test_a_condition_or_a_should_that_became_a_duty(
    quote: str, sentence: str, kind: str, fault: str
) -> None:
    assert ask.turned(quote, sentence, kind) == fault


# ----------------------------------------------------------------------------- what is said of the person


def reasoned(sentence: str, told_by: str) -> LeftOutOut:
    """The Drafter's one sentence, with the words of the person that it says show the reason."""

    def reply(prompt: str) -> str:
        row = {"passage": label(prompt, FEE), "quote": FEE, "told_by": told_by, "kind": "holds"}
        return json.dumps({"language": "English", "sentences": [row | {"sentence": sentence}]})

    return left_out(run(reply))


def test_a_reason_that_the_person_has_not_written_is_not_told_as_a_fact() -> None:
    """A reason that the person never gave is dropped."""
    for told_by in ("", "the trench is a deep one and it is near a listed house"):
        out = reasoned("Because the house is listed, pay £85.20 for the consent.", told_by)
        assert out.points == () and "reason" in out.why, told_by


def test_a_reason_in_the_persons_own_words_is_told() -> None:
    assert "I live beside the ruins" in CONTEXT and "lends me an excavator" in CONTEXT
    for told_by in (NEED, "i live BESIDE the ruins", "I live beside the ruins ... lends me an excavator.",
                    "How do I get consent to dig a trench? I live beside the ruins of a 12th-century abbey."):  # fmt: skip
        out = reasoned("Because you are digging, pay £85.20 for the consent.", told_by)
        assert len(out.points) == 1 and out.why == "", told_by


def test_a_sentence_without_a_reason_needs_no_words_of_the_person() -> None:
    assert len(reasoned("Pay £85.20 for the consent.", "").points) == 1


@pytest.mark.parametrize(
    ("sentence", "told_by", "invented"),
    [
        ("Because of the storms, the office opens at 10.", "", False),
        ("As soon as you move, tell the council.", "", False),
        ("Since 1 April 2022 every business must sign up.", "", False),
        ("If you hire the boat because your own is broken, pay the fee.", "", False),
        ("Pay the fee, because you hire the boat.", "", True),
        ("As a tenant you must ask first.", "", True),
        ("As a tenant you must ask first.", "I rent the house", False),
        ("Since you rent the house, ask first.", "I bought the house", True),
    ],
)
def test_what_counts_as_a_reason_about_the_person(
    sentence: str, told_by: str, invented: bool
) -> None:
    said = ask.Said(0, "holds", sentence, "Ask first.", told_by)
    assert ask.invents(said, "I rent the house. What now?") is invented


def without_reply(*queries: str) -> Any:
    """The documents, whose search has no reply in time for `queries`."""

    def behaviour(call: ToolCall, t: float) -> ToolResult:
        lost = str(call.arguments["query"]) in queries
        return error_result(call, "timeout") if lost else library()(call, t)

    return behaviour


def test_silence_after_searches_that_had_no_reply_is_a_failure_and_says_so() -> None:
    """Searches that were cut must not read as "nothing left out"."""
    r = run(says(), behaviour=without_reply("Fees Schedule", "excavator"))
    out = left_out(r)
    assert out.status == "failed" and "searches did not finish (timeout)" in out.why
    assert r.r.dossier is not None and not r.r.dossier.complete
    assert out.questions == ("Fees Schedule", "excavator")


def test_what_the_other_searches_found_is_told_and_the_lost_one_is_named() -> None:
    r = run(says(PAY), behaviour=without_reply("excavator"))
    out = left_out(r)
    assert (out.status, len(out.points)) == ("ok", 1) and "did not finish" in out.why
    few = left_out(
        run(
            says(),
            lambda prompt: asks("Fees Schedule", "excavator", "pond", "abbey"),
            behaviour=without_reply("excavator"),
        )
    )
    assert few.status == "ok" and "did not finish" in few.why


def test_after_a_slow_questioner_there_is_still_time_to_search() -> None:
    """The other modes stop their searches 25 seconds before the deadline, for the verdicts, or at half of the time.
    Here two short calls follow."""
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += 22.0 if role == d.PLANNER_ROLE else 1.0

    r = run(says(PAY), clock=clock, on_call=tick, limits={"deadline_ms": 40000})
    assert (left_out(r).status, len(left_out(r).points)) == ("ok", 1), left_out(r).why
