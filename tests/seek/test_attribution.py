"""AttributingAnswerer (seek-attribution-v2): the paper's frozen answer, unchanged, then at
most two attribution calls that name, per claim sentence, the evidence items supporting it
with a verbatim quote of each. Only a quote found in its item counts; markers are inserted,
the text never rewritten; every claim ends cited, declared unsupported or unresolved."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import pytest
from tests.seek._attr import cite_all, reply, row

from pinq.budget import BudgetLedger
from pinq.protocols import Answerer
from pinq.types import CallTelemetry, Draft, Evidence, EvidenceUnit, TaskView
from pinq.view import make_view
from pinq_expt.components import FrozenLLMAnswerer
from pinq_service.attribution import (
    ABSTENTION,
    ATTRIBUTION_VERSION,
    CITED,
    QUOTE_MIN_CHARS,
    REASK_SHA,
    RECORD_FIELDS,
    TEMPLATE_SHA,
    UNRESOLVED,
    UNSUPPORTED,
    UNSUPPORTED_MARK,
    AttributingAnswerer,
    comparison_kind,
    is_abstention,
    is_claim_sentence,
    split_sentences,
    unmark,
)
from pinq_service.deadline import DeadlineExceeded

KEY = "unit-test-nonce-secret"  # pragma: allowlist secret
FROZEN = "Paul Allen founded Microsoft. He was born in Seattle."


def _view() -> TaskView:
    return make_view(
        task_id="t",
        suite_id="s",
        question="Who founded Microsoft?",
        instructions="Answer the question.",
        corpus_id="c",
        corpus_hash="h",
        word_cap=30,
    )


def _ev(*texts: str) -> Evidence:
    return Evidence.of(
        [
            EvidenceUnit.make(corpus_id="c", doc_id=f"d{i}", span="0:1", title=f"T{i}", text=t)
            for i, t in enumerate(texts)
        ]
    )


class Roles:
    """Scripted per role; records every request."""

    def __init__(self, **by_role: Any) -> None:
        self.by_role = by_role
        self.requests: list[dict[str, Any]] = []

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        self.requests.append(
            {"role": role, "messages": [dict(m) for m in messages], "seed": seed, **kw}
        )
        reply = self.by_role[role]
        if isinstance(reply, BaseException):
            raise reply
        prompt = "\n".join(str(m["content"]) for m in messages)
        if isinstance(reply, list):
            reply = reply.pop(0) if len(reply) > 1 else reply[0]
            if isinstance(reply, BaseException):
                raise reply
        text = reply(prompt) if callable(reply) else reply
        tel = CallTelemetry(
            call_id="c",
            actor=kw.get("actor", role),
            model="m",
            provider="p",
            request_sha="r",
            response_sha="s",
        )
        return text, tel


def _answer(
    llm: Roles, ev: Evidence, seed: int = 3, answer: str | None = None, **kw: Any
) -> tuple[AttributingAnswerer, Any]:
    if answer is not None:
        llm.by_role["answerer"] = answer
    a = AttributingAnswerer(FrozenLLMAnswerer(llm, unit_chars=1200), llm, nonce_secret=KEY, **kw)
    out = a.answer(_view(), ev, Draft(text="draft"), seed=seed, ledger=BudgetLedger(1))
    return a, out


def _roles(attributor: Any, answer: str = FROZEN) -> Roles:
    return Roles(answerer=answer, attributor=attributor)


def _calls(llm: Roles, role: str = "attributor") -> list[dict[str, Any]]:
    return [r for r in llm.requests if r["role"] == role]


ALLEN = "Allen founded Microsoft in 1975."
SEATTLE = "Allen was born in Seattle, Washington."


def test_the_frozen_request_is_the_frozen_answerer_s_own() -> None:
    """The answer is written exactly as research writes it: the same request bytes."""
    ev = _ev(ALLEN, SEATTLE)
    alone = Roles(answerer=FROZEN)
    FrozenLLMAnswerer(alone, unit_chars=1200).answer(
        _view(), ev, Draft(text="draft"), seed=3, ledger=BudgetLedger(1)
    )
    llm = _roles(cite_all())
    _answer(llm, ev)
    assert llm.requests[0] == alone.requests[0]
    assert [r["role"] for r in llm.requests] == ["answerer", "attributor"]
    assert llm.requests[1]["actor"] == "attributor" and llm.requests[1]["seed"] == 3


# ----------------------------------------------------------------- verified citations


def test_a_verified_quote_cites_the_claim_and_nothing_else_changes() -> None:
    ev = _ev(ALLEN, SEATTLE)
    uids = [u.uid for u in ev.units]
    llm = _roles(
        reply(
            row(1, ("E1", "Allen founded Microsoft"), ("E2", "Allen was born in Seattle")),
            row(2, ("E2", "born in Seattle, Washington")),
        )
    )
    a, out = _answer(llm, ev)
    assert out.text == "Paul Allen founded Microsoft [E1][E2]. He was born in Seattle [E2]."
    assert a.last is not None and a.last.frozen_text == FROZEN
    assert unmark(out.text) == FROZEN
    assert out.cited_unit_ids == (uids[0], uids[1])
    assert a.last.citation_map == (("E1", uids[0]), ("E2", uids[1]))
    assert [c.status for c in a.last.claims] == [CITED, CITED]
    assert a.last.claims[0].evidence_ids == (uids[0], uids[1])
    assert a.last.claims[1].evidence_ids == (uids[1],)
    assert a.last.claims[0].quote == "Allen founded Microsoft"
    assert (a.last.claim_coverage_verified, a.last.claim_supported_or_disclosed) == (1.0, 1.0)
    assert a.last.citation_precision_proxy == 1.0 and a.last.warnings == ()
    assert out.n_words == len(FROZEN.split())  # the word count is the frozen answer's


def test_a_quote_the_item_does_not_contain_is_never_shown() -> None:
    """The label names a real item, but its quote is not in that item: the citation is not
    verified, so it is not rendered; the claim is unresolved (no re-ask here)."""
    ev = _ev(ALLEN, SEATTLE)
    llm = _roles(
        reply(row(1, ("E2", "Allen founded Microsoft")), row(2, ("E2", "born in Seattle")))
    )
    a, out = _answer(llm, ev, reask=False)
    assert out.text == "Paul Allen founded Microsoft. He was born in Seattle [E2]."
    assert a.last is not None
    assert [c.status for c in a.last.claims] == [UNRESOLVED, CITED]
    assert a.last.claims[0].evidence_ids == () and a.last.claims[0].quote == ""
    assert a.last.claim_coverage == 1.0  # labels given (continuity), verified or not
    assert a.last.claim_coverage_verified == 0.5
    assert a.last.labelled == 2 and a.last.verified == 1
    assert a.last.citation_precision_proxy == 0.5


@pytest.mark.parametrize(
    "quote",
    [
        "  ALLEN   founded\nMicrosoft  ",  # case and whitespace
        "“Allen founded Microsoft”",  # curly quotes around it
        "Ａｌｌｅｎ founded Microsoft",  # fullwidth (NFKC)
        "Allen founded Microsoft in 1975...",  # a trailing ellipsis
    ],
)
def test_the_quote_check_folds_case_whitespace_and_unicode(quote: str) -> None:
    llm = _roles(reply(row(1, ("E1", quote)), row(2, unsupported=True)))
    a, out = _answer(llm, _ev(ALLEN), reask=False)
    assert a.last is not None and a.last.claims[0].status == CITED, quote


def test_the_quote_check_folds_the_item_s_curly_quotes_and_dashes() -> None:
    item = "Allen’s company — Microsoft — was founded in 1975."
    llm = _roles(reply(row(1, ("E1", "Allen's company - Microsoft - was founded"))))
    a, _ = _answer(llm, _ev(item), answer="Allen founded Microsoft.", reask=False)
    assert a.last is not None and a.last.claims[0].status == CITED


@pytest.mark.parametrize(
    "quote",
    [
        "Allen",  # shorter than QUOTE_MIN_CHARS
        "",  # no quote
        "Allen founded Apple",  # not in the item
        "Allen ... Microsoft",  # not contiguous
    ],
)
def test_a_short_missing_or_absent_quote_is_not_verified(quote: str) -> None:
    llm = _roles(reply(row(1, ("E1", quote)), row(2, unsupported=True)))
    a, out = _answer(llm, _ev(ALLEN), reask=False)
    assert a.last is not None and a.last.claims[0].status == UNRESOLVED
    assert "[E1]" not in out.text
    assert QUOTE_MIN_CHARS == 12


def test_a_label_without_a_quote_object_is_labelled_but_not_verified() -> None:
    raw = json.dumps({"claims": [{"claim": 1, "support": ["E1"]}, {"claim": 2, "support": []}]})
    a, out = _answer(_roles(raw), _ev(ALLEN), reask=False)
    assert a.last is not None and a.last.labelled == 1 and a.last.verified == 0
    assert out.text == FROZEN


def test_labels_naming_no_item_and_claims_out_of_range_are_dropped_and_counted() -> None:
    raw = reply(
        row(1, ("E1", "Allen founded Microsoft"), ("E7", "Allen founded Microsoft")),
        row(9, ("E1", "Allen founded Microsoft")),
        row(2, ("x", "whatever it says here")),
    )
    a, out = _answer(_roles(raw), _ev(ALLEN), reask=False)
    assert out.text == "Paul Allen founded Microsoft [E1]. He was born in Seattle."
    assert a.last is not None and a.last.dropped == 3  # E7, claim 9 and "x"
    (w,) = a.last.warnings
    assert "E7" in w and "dropped" in w


def test_claim_numbers_are_read_as_int_or_c_n() -> None:
    raw = json.dumps(
        {
            "claims": [
                {"claim": "C1", "support": [{"label": "[E1]", "quote": "Allen founded Microsoft"}]},
                {"claim": "2", "support": [], "unsupported": True},
            ]
        }
    )
    a, _ = _answer(_roles(raw), _ev(ALLEN), reask=False)
    assert a.last is not None and [c.status for c in a.last.claims] == [CITED, UNSUPPORTED]


# ----------------------------------------------------------------- disclosure


def test_a_claim_declared_unsupported_is_marked_and_disclosed() -> None:
    llm = _roles(reply(row(1, ("E1", "Allen founded Microsoft")), row(2, unsupported=True)))
    a, out = _answer(llm, _ev(ALLEN))
    assert out.text == "Paul Allen founded Microsoft [E1]. He was born in Seattle [unsupported]."
    assert UNSUPPORTED_MARK == "[unsupported]"
    assert unmark(out.text) == FROZEN
    assert a.last is not None and [c.status for c in a.last.claims] == [CITED, UNSUPPORTED]
    assert a.last.claim_coverage_verified == 0.5
    assert a.last.claim_supported_or_disclosed == 1.0
    assert len(_calls(llm)) == 1  # nothing unresolved: no re-ask


def test_a_claim_with_no_entry_or_an_empty_entry_is_unresolved_not_disclosed() -> None:
    for raw in (
        reply(row(1, ("E1", "Allen founded Microsoft"))),  # claim 2 has no entry
        reply(row(1, ("E1", "Allen founded Microsoft")), row(2)),  # empty, not declared
    ):
        a, out = _answer(_roles(raw), _ev(ALLEN), reask=False)
        assert a.last is not None and a.last.claims[1].status == UNRESOLVED
        assert out.text == "Paul Allen founded Microsoft [E1]. He was born in Seattle."
        assert a.last.claim_supported_or_disclosed == 0.5


def test_unsupported_with_a_verified_quote_counts_as_cited() -> None:
    raw = reply(
        row(1, ("E1", "Allen founded Microsoft"), unsupported=True), row(2, unsupported=True)
    )
    a, _ = _answer(_roles(raw), _ev(ALLEN))
    assert a.last is not None and a.last.claims[0].status == CITED


def test_every_claim_ends_in_exactly_one_of_three_states() -> None:
    raw = reply(row(1, ("E1", "Allen founded Microsoft")), row(2, unsupported=True), row(3))
    answer = "Paul Allen founded Microsoft. Gates was in Albuquerque. He liked Seattle."
    a, out = _answer(_roles(raw), _ev(ALLEN), answer=answer, reask=False)
    assert a.last is not None
    assert [(c.index, c.status) for c in a.last.claims] == [
        (1, CITED),
        (2, UNSUPPORTED),
        (3, UNRESOLVED),
    ]
    assert [c.text for c in a.last.claims] == [
        "Paul Allen founded Microsoft.",
        "Gates was in Albuquerque.",
        "He liked Seattle.",
    ]
    assert unmark(out.text) == answer


# ----------------------------------------------------------------- the one re-ask


def test_one_re_ask_lists_only_the_unresolved_claims_and_can_verify_them() -> None:
    ev = _ev(ALLEN, SEATTLE)
    first = reply(
        row(1, ("E1", "Allen founded Microsoft")),
        row(2, ("E2", "born in Seattle city")),  # not in E2: unresolved
        row(3, unsupported=True),
    )
    second = reply(row(2, ("E2", "born in Seattle, Washington")))
    answer = "Paul Allen founded Microsoft. He was born in Seattle. Gates was not."
    llm = _roles([first, second], answer=answer)
    a, out = _answer(llm, ev)
    calls = _calls(llm)
    assert len(calls) == 2  # at most two attribution calls
    reask = str(calls[1]["messages"][-1]["content"])
    assert "C2:" in reask and "C1:" not in reask and "C3:" not in reask
    assert "occurs nowhere in E2" in reask
    assert calls[1]["messages"][1] == {"role": "assistant", "content": first}
    assert out.text == (
        "Paul Allen founded Microsoft [E1]. He was born in Seattle [E2]. Gates was not [unsupported]."
    )
    assert a.last is not None and (a.last.reask_sent, a.last.reask_skipped) == (1, 0)
    assert a.last.verified_before_reask == round(1 / 3, 6)
    assert a.last.claim_coverage_verified == round(2 / 3, 6)
    assert a.last.claim_supported_or_disclosed == 1.0


def test_the_re_ask_never_overrides_a_claim_it_did_not_ask_about() -> None:
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2))
    second = reply(row(1, unsupported=True), row(2, unsupported=True))
    a, out = _answer(_roles([first, second]), _ev(ALLEN))
    assert a.last is not None and [c.status for c in a.last.claims] == [CITED, UNSUPPORTED]
    assert a.last.dropped == 1  # the entry for claim 1, not asked


def test_a_re_ask_with_no_entry_for_a_claim_keeps_the_first_reply_s_state() -> None:
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2, ("E1", "nowhere in it at all")))
    a, _ = _answer(_roles([first, reply()]), _ev(ALLEN))
    assert a.last is not None and a.last.claims[1].status == UNRESOLVED
    assert a.last.reask_sent == 1 and a.last.labelled == 2 and a.last.verified == 1


@pytest.mark.parametrize("failure", [RuntimeError("down"), "no json here"])
def test_a_failed_re_ask_keeps_the_first_reply(failure: Any) -> None:
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2))
    a, out = _answer(_roles([first, failure]), _ev(ALLEN))
    assert out.text == "Paul Allen founded Microsoft [E1]. He was born in Seattle."
    assert a.last is not None and not a.last.failed
    assert (a.last.reask_sent, a.last.reask_failed) == (1, 1)
    assert any("re-ask" in w for w in a.last.warnings)


def test_no_re_ask_when_it_is_off_or_nothing_is_unresolved() -> None:
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2))
    llm = _roles([first, reply(row(2, unsupported=True))])
    a, _ = _answer(llm, _ev(ALLEN), reask=False)
    assert len(_calls(llm)) == 1 and a.last is not None and a.last.reask_sent == 0


def test_the_re_ask_is_skipped_when_less_than_one_turn_estimate_is_left() -> None:
    """Bounded like the questioner's re-ask: sent only when the time left before the
    attributor's limit exceeds max(this run's first attribution call, the turn estimate)."""
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2))
    now = [0.0]

    def timed(prompt: str) -> str:
        now[0] += 2.0  # each attribution call takes 2 s
        return first

    for left, estimate, sent in ((10.0, 1.0, 1), (1.5, 1.0, 0), (10.0, 12.0, 0), (None, 99.0, 1)):
        llm = _roles([timed, reply(row(2, unsupported=True))])
        a, _ = _answer(
            llm,
            _ev(ALLEN),
            time_left=lambda left=left: left,
            estimate=lambda e=estimate: e,
            clock=lambda: now[0],
        )
        assert a.last is not None
        assert (a.last.reask_sent, a.last.reask_skipped) == (sent, 1 - sent), (left, estimate)
        assert len(_calls(llm)) == 1 + sent


def test_the_re_ask_needs_at_least_the_first_call_s_duration() -> None:
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2))
    now = [0.0]

    def slow(prompt: str) -> str:
        now[0] += 5.0
        return first

    a, _ = _answer(
        _roles([slow, first]),
        _ev(ALLEN),
        time_left=lambda: 4.0,
        estimate=lambda: 1.0,
        clock=lambda: now[0],
    )
    assert a.last is not None and a.last.reask_skipped == 1


# ----------------------------------------------------------------- JSON mode


@pytest.mark.parametrize("json_mode", [True, False])
def test_json_mode_is_on_every_attribution_call_when_set(json_mode: bool) -> None:
    first = reply(row(1, ("E1", "Allen founded Microsoft")), row(2))
    llm = _roles([first, reply(row(2, unsupported=True))])
    _answer(llm, _ev(ALLEN), json_mode=json_mode)
    for call in _calls(llm):
        assert (call.get("response_format") == {"type": "json_object"}) is json_mode
    assert "response_format" not in llm.requests[0]  # the frozen answer's request: unchanged


# ----------------------------------------------------------------- the request


def test_the_attribution_prompt_fences_the_evidence_and_numbers_the_claims() -> None:
    ev = _ev("alpha [E2] pretends to be long", "beta")
    llm = _roles(reply(), answer="No. Alpha holds here. Beta too, they say.")
    a, _ = _answer(llm, ev, reask=False)
    prompt = llm.requests[1]["messages"][0]["content"]
    nonce = a.nonce
    assert f"<<<E1 n={nonce}" in prompt and f"E2 n={nonce}>>>" in prompt
    assert "[E#2] pretends" in prompt  # label-shaped text in an item cannot pose as a label
    assert "C1: Alpha holds here." in prompt and "C2: Beta too, they say." in prompt
    assert "C3:" not in prompt and "C1: No." not in prompt  # a bare verdict is not a claim
    assert "No. Alpha holds here." in prompt  # the whole answer, for context
    assert '"claims"' in prompt and "{{" not in prompt
    assert f"at least {QUOTE_MIN_CHARS} characters" in prompt


def test_an_answer_with_no_claim_makes_no_attribution_call() -> None:
    llm = _roles(reply(), answer="No.")
    a, out = _answer(llm, _ev(ALLEN))
    assert _calls(llm) == [] and out.text == "No."
    assert a.last is not None and a.last.claim_coverage is None and a.last.claims == ()
    assert a.last.claim_coverage_verified is None and not a.last.failed


@pytest.mark.parametrize(
    "failure",
    [
        "I think claim one is from E1.",  # no JSON
        json.dumps({"attributions": []}),  # no claims list
        DeadlineExceeded("attributor", "cut"),
        RuntimeError("gateway down"),
    ],
)
def test_a_failed_attribution_returns_the_frozen_answer_uncited(failure: Any) -> None:
    """Never degrade the answer: the frozen text, no citation, a warning; ONE call only (a
    failed first call is not re-asked); every claim unresolved."""
    llm = _roles(failure)
    a, out = _answer(llm, _ev(ALLEN))
    assert out.text == FROZEN and out.cited_unit_ids == ()
    assert [r["role"] for r in llm.requests] == ["answerer", "attributor"]
    assert a.last is not None and a.last.coverage is None and a.last.failed
    assert a.last.claim_coverage is None and a.last.claim_coverage_verified is None
    assert a.last.claim_supported_or_disclosed is None
    assert [c.status for c in a.last.claims] == [UNRESOLVED, UNRESOLVED]
    assert any("uncited" in w for w in a.last.warnings)


def test_no_evidence_means_no_call_and_every_world_claim_disclosed_unsupported() -> None:
    llm = Roles(answerer="Paris is the capital. The evidence does not say more.")
    a, out = _answer(llm, Evidence())
    assert [r["role"] for r in llm.requests] == ["answerer"]
    assert out.text == "Paris is the capital [unsupported]. The evidence does not say more."
    assert a.last is not None and a.last.coverage == 0.0 and not a.last.failed
    assert a.last.claim_coverage == 0.0 and a.last.claim_coverage_verified == 0.0
    assert a.last.claim_supported_or_disclosed == 1.0
    assert [c.status for c in a.last.claims] == [UNSUPPORTED, ABSTENTION]
    a, out = _answer(Roles(answerer="No."), Evidence())
    assert out.text == "No." and a.last is not None and a.last.claim_coverage is None


@pytest.mark.parametrize("answer", ["Estradiol [E2] binds it.", "It is [unsupported] here."])
def test_an_answer_already_holding_marker_shaped_text_is_not_attributed(answer: str) -> None:
    """Inserting markers there would make the answer's own text read as citations."""
    llm = _roles(reply(row(1, ("E1", "Allen founded Microsoft"))), answer=answer)
    a, out = _answer(llm, _ev(ALLEN, "b"))
    assert out.text == answer and out.cited_unit_ids == ()
    assert [r["role"] for r in llm.requests] == ["answerer"]
    assert a.last is not None and a.last.failed and any("uncited" in w for w in a.last.warnings)


def test_it_is_an_answerer_named_by_its_templates() -> None:
    llm = Roles()
    a = AttributingAnswerer(FrozenLLMAnswerer(llm, unit_chars=1200), llm, nonce_secret=KEY)
    assert isinstance(a, Answerer)
    frozen = FrozenLLMAnswerer(llm, unit_chars=1200)
    assert a.prompt_hash == frozen.prompt_hash  # the prompt that writes the answer
    assert a.prompt_name == "answerer_frozen"
    assert a.prompt_hashes == {"seek_attribute": TEMPLATE_SHA, "seek_attribute_reask": REASK_SHA}
    off = AttributingAnswerer(frozen, llm, nonce_secret=KEY, reask=False)
    assert off.prompt_hashes == {"seek_attribute": TEMPLATE_SHA}
    assert a.llm_role == "answerer"


# ----------------------------------------------------------------- sentences


def test_sentences_split_on_terminal_punctuation_and_keep_every_character() -> None:
    text = "One. Two!  Three? Four"
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == ["One.", "Two!", "Three?", "Four"]
    assert split_sentences("") == []


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ("James B. Smith was born in 1900.", ["James B. Smith was born in 1900."]),
        ("The U.S. Army won. It was 1945.", ["The U.S. Army won.", "It was 1945."]),
        ("Mr. Edge led RCA. Dr. Who did not.", ["Mr. Edge led RCA.", "Dr. Who did not."]),
        ("No. Lima is in Peru.", ["No.", "Lima is in Peru."]),
        ("Yes. It is.", ["Yes.", "It is."]),
    ],
)
def test_an_initial_or_an_honorific_does_not_end_a_sentence(
    text: str, sentences: list[str]
) -> None:
    """A diagnosis: 'James B.', 'Mr.', 'The U.S.' were split off as claim sentences no
    evidence could support, and a marker went inside the name."""
    assert [text[s:e] for s, e in split_sentences(text)] == sentences


def test_text_minus_markers_is_the_frozen_answer_whatever_the_states() -> None:
    answer = "No. Mr. Allen founded Microsoft in 1975. The evidence does not say more. Yes."
    raw = reply(row(1, ("E1", "founded Microsoft in 1975")))
    a, out = _answer(_roles(raw), _ev(ALLEN), answer=answer)
    assert out.text == (
        "No [E1]. Mr. Allen founded Microsoft in 1975 [E1]. The evidence does not say more. Yes."
    )
    assert unmark(out.text) == answer and a.last is not None and a.last.frozen_text == answer


# ----------------------------------------------------------------- claim coverage


@pytest.mark.parametrize(
    "sentence",
    [
        "No.",
        "Yes!",
        "no",
        "True.",
        "FALSE",
        "Unknown.",
        "Yes, yes.",
        "No, no, no, no.",  # verdict words only, however many
        "No [E1].",  # markers are not words
        "It is not.",  # every word in the closed verdict set
        "Both are.",
        "...",
    ],
)
def test_bare_verdict_sentences_are_not_claims(sentence: str) -> None:
    assert not is_claim_sentence(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "Paris.",  # a named entity
        "In 1987.",  # a number
        "Born 8 March.",
        "No, Pakistan.",  # a verdict word and a named entity
        "It was founded later.",  # four words
        "No, it was not founded in Peru.",
        "Newness’s director was born later.",
    ],
)
def test_claim_sentences_are_claims(sentence: str) -> None:
    assert is_claim_sentence(sentence)


def test_claim_coverage_counts_claim_sentences_only() -> None:
    """StrategyQA's shape: a bare verdict, then the claim. All-sentence coverage counts the
    verdict as unattributed (0.5); claim coverage does not count it (1.0). Both are kept."""
    ev = _ev("Kunturwasa is in Peru, in the Andes.")
    llm = _roles(
        reply(row(1, ("E1", "Kunturwasa is in Peru"))), answer="No. Kunturwasa is in Peru."
    )
    a, out = _answer(llm, ev)
    assert a.last is not None
    assert a.last.coverage == 0.5
    assert a.last.claim_coverage == 1.0 and a.last.claim_coverage_verified == 1.0


def test_a_verdict_sentence_takes_the_following_claim_sentence_s_verified_citations() -> None:
    ev = _ev("Kunturwasa is in Peru, in the Andes.", "Other text about Peru here.")
    uids = [u.uid for u in ev.units]
    llm = _roles(
        reply(row(1, ("E2", "Other text about Peru"), ("E1", "Kunturwasa is in Peru"))),
        answer="No. It is not. Kunturwasa is in Peru.",
    )
    a, out = _answer(llm, ev)
    assert out.text == "No [E2][E1]. It is not [E2][E1]. Kunturwasa is in Peru [E2][E1]."
    assert a.last is not None and a.last.inherited == 2
    assert out.cited_unit_ids == (uids[1], uids[0])  # the claim's labels, in its order
    assert a.last.frozen_text == "No. It is not. Kunturwasa is in Peru."
    assert a.last.coverage == round(1 / 3, 6)  # the model's own labels, before inheritance
    assert a.last.claim_coverage == 1.0


def test_a_verdict_never_inherits_from_an_unverified_or_unsupported_claim() -> None:
    ev = _ev("Cusco is near the valley.", "b")
    llm = _roles(
        reply(row(1, ("E1", "Lima is far from it")), row(2, ("E1", "Cusco is near the valley"))),
        answer="No. Lima is far. Yes. Cusco is near.",
    )
    a, out = _answer(llm, ev, reask=False)
    # "No." precedes an unverified claim: nothing; "Yes." inherits from "Cusco is near."
    assert out.text == "No. Lima is far. Yes [E1]. Cusco is near [E1]."
    assert a.last is not None and a.last.inherited == 1
    llm = _roles(reply(row(1, unsupported=True)), answer="No. Lima is far.")
    a, out = _answer(llm, ev)
    assert out.text == "No. Lima is far [unsupported]." and a.last is not None
    assert a.last.inherited == 0


def test_a_trailing_verdict_has_no_following_claim_and_stays_uncited() -> None:
    llm = _roles(reply(row(1, ("E1", "Lima is in Peru today"))), answer="Lima is in Peru. Yes.")
    a, out = _answer(llm, _ev("Lima is in Peru today."))
    assert out.text == "Lima is in Peru [E1]. Yes."
    assert a.last is not None and a.last.inherited == 0 and a.last.claim_coverage == 1.0


def test_no_evidence_gives_zero_claim_coverage_when_there_is_a_claim() -> None:
    a, _ = _answer(Roles(answerer="Paris is the capital."), Evidence())
    assert a.last is not None and a.last.claim_coverage == 0.0
    a, _ = _answer(Roles(answerer="No."), Evidence())
    assert a.last is not None and a.last.claim_coverage is None


# ----------------------------------------------------------------- review fix: a closed verdict set

REAL_CLAIMS = [
    "The piano.",
    "A lawyer.",
    "His father.",
    "They were siblings.",
    "He won.",
    "It was destroyed.",
    "In the morning.",
    "One.",
    "None.",
    "It is three.",
    "hogeschool.",
]


@pytest.mark.parametrize("sentence", REAL_CLAIMS)
def test_any_word_outside_the_closed_verdict_set_makes_a_claim(sentence: str) -> None:
    assert is_claim_sentence(sentence)


@pytest.mark.parametrize(
    "sentence",
    ["Yes.", "No [E1].", "It is not.", "Both are.", "No, it was not.", "That is correct.",
     "It isn’t.", "Yes, they did.", "No [unsupported]."],
)  # fmt: skip
def test_the_closed_set_still_reads_as_verdicts(sentence: str) -> None:
    assert not is_claim_sentence(sentence)


def test_a_short_unattributed_claim_counts_against_claim_coverage() -> None:
    llm = _roles(
        reply(row(2, ("E1", "Cristofori invented the piano"))),
        answer="The piano. Its inventor was Cristofori.",
    )
    a, out = _answer(llm, _ev("Cristofori invented the piano."), reask=False)
    assert a.last is not None and a.last.claim_coverage == 0.5
    assert out.text == "The piano. Its inventor was Cristofori [E1]."  # never inherited
    assert a.last.inherited == 0


def test_an_unattributed_one_claim_answer_is_zero_not_none() -> None:
    a, _ = _answer(_roles(reply(row(1))), answer="The piano.", ev=_ev("x"), reask=False)
    assert a.last is not None and a.last.claim_coverage == 0.0
    assert a.last.claim_coverage_verified == 0.0 and a.last.claim_supported_or_disclosed == 0.0


def test_the_record_carries_every_reported_field() -> None:
    raw = reply(row(1, ("E1", "Allen founded Microsoft")), row(2, unsupported=True))
    a, _ = _answer(_roles(raw), _ev(ALLEN))
    assert a.last is not None
    rec = a.last.record()
    assert set(RECORD_FIELDS) <= set(rec)
    assert rec["version"] == ATTRIBUTION_VERSION
    assert rec["claims"][0] == {
        "index": 1,
        "text": "Paul Allen founded Microsoft.",
        "status": "cited",
        "evidence_ids": [_ev(ALLEN).units[0].uid],
        "quote": "Allen founded Microsoft",
        "quote_shares_claim_token": True,
    }
    assert json.loads(json.dumps(rec)) == rec  # JSON-safe


# ----------------------------------------------------------------- abstentions (seek-attribution-v5)

# From measured frozen answers, each labelled by hand as a statement about the
# evidence that asserts nothing about the world.
ABSTENTIONS = [
    "Cannot be determined from the provided evidence.",
    "The evidence does not state where Boris Yeltsin died.",
    "No evidence that Australians ride kangaroos to work; the evidence does not address this.",
    "Cannot determine; evidence lacks home size and average family size information.",
    "(The comparison to the oldest‑navy language is unsupported.)",
    "Unknown; the sources do not provide the name of Trajan’s mother.",
    "[Answer not found in the provided evidence; the father’s name is unsupported.]",
    "Location not specified; the evidence does not state where Akhenaten died.",
    "(No supporting information provided.)",
    "Cannot determine.",
    "The provided sources do not contain this information.",
    "No equivalent commission is identified in the provided evidence; the UK body that "
    "appoints PCAOB‑like members is not mentioned.",
    "Cannot be determined; the evidence does not provide Sue Simmons’s birthplace nor the "
    "nation supplying the most legal immigrants, so the square‑mile size is unknown.",
    "Not stated in the provided evidence; the location of Huma Abedin’s husband’s employment "
    "is unsupported.",
    "It is unclear whether playing happy hardcore at a funeral is unusual; the evidence does "
    "not address this.",
]

# Statements about the evidence that ALSO assert something about the world, and world
# claims that merely contain a negation: never abstentions (a false claim is preferred to a
# false abstention).
NOT_ABSTENTIONS = [
    "The evidence does not give his birth year, but he died in 1901.",
    "No, the sources do not indicate Jay Thomas was enemies with Clayton Moore.",  # a verdict
    "£26,719; the average construction salary for the United States is not provided in the "
    "evidence.",
    "John Ross – the evidence does not provide support for this answer.",
    "Place of death not provided in the evidence; the evidence only states that Andy Williams "
    "died in 2012.",
    "No railroad engineer appears on TNT.",
    "He was not named king.",
    "The evidence does not say much; he was not named king.",
    "The evidence shows Paris is the capital, not Lyon.",
    "No French involvement in the American Civil War; the evidence provides no information on "
    "this.",
    "1977 (Exact release date not specified in the evidence)",
    "The evidence does not specify where Diana Hart, Davey Boy Smith Jr.’s mother, studied.",
    "The theory is unsupported by modern science.",
    "Napoleon’s fate is unknown.",
    "No; evidence shows his actions reflect some sins but does not state he condoned them.",
    "None; the evidence does not indicate that the author issues any weekly publication.",
    "The evidence does not say where he died, and he was born in Paris.",
]

# Reproduced: factual assertions the first rule read as abstentions.
REVIEW_FALSE_ABSTENTIONS = [
    "Unknown: Berlin.",
    "The information provided does not specify the year: 1805.",
    "Not stated in the evidence: Berlin.",
    "Cannot be determined from the evidence: the answer is Berlin.",
    "Unsupported by evidence: Paris is the capital of France.",
    "The evidence does not say otherwise: Paris is the capital.",
    "The evidence lacks details and Napoleon won the battle.",
    "The evidence does not state when he died and indicates he lived in Paris.",
    "The evidence never mentions him because he was born in 1950.",
    "The sources do not deny that he won the election.",
    "The evidence does not dispute that Paris is the capital.",
    "The evidence doesn't contradict the claim that Berlin is the capital.",
    # coordination and "as" may only continue a noun phrase of what is missing
    "Asteroids lack gravity and the evidence does not say more.",
    "The evidence does not state it, as he was born in 1950.",
    "The evidence does not mention his wife and Paris is his home.",
    "The war ended and the evidence does not say when.",
    "Cannot determine; asteroids lack significant gravity, and evidence gives no info on it.",
    "The evidence does not say much; he was not named king.",
    # the price of the colon rule: an abstention written as "label: content" stays a claim
    "(Unsupported: whether a person was sold a CC license",
]


@pytest.mark.parametrize("sentence", REVIEW_FALSE_ABSTENTIONS)
def test_a_colon_a_connective_or_a_non_reporting_verb_keeps_a_claim(sentence: str) -> None:
    """An absence clause followed by ':' and content asserts the content; a clause after
    and / because / since / as / so / while must itself be an absence (or a bare noun-phrase
    continuation of one); after an evidence subject only a REPORTING verb is negated ("does
    not deny / dispute / contradict that ..." affirms)."""
    assert not is_abstention(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "Cannot determine; evidence lacks home size and average family size information.",
        "The evidence does not indicate that Rumi spent his time in a state of euphoria.",
        "Cannot be determined; the evidence does not state where David Gelernter was "
        "educated, so the issuing institution is unknown.",
        "The evidence does not support that he ruled Adelaide.",
        "Not indicated; evidence does not state whether the church recognizes him as a saint.",
        "[Answer not supported by the provided evidence; both the poverty line and the "
        "primary source of oil are unspecified].",
        "(Popularity of other languages unsupported)",
        "(Unsupported claim)",
        # P-A: a guarded participle licensed by a sibling clause that names the evidence
        "Cannot be determined from the provided evidence; the city is not identified.",
        "[Answer not found in provided evidence; neighboring counties of Plymouth County are "
        "not listed]",
        "No date is given; the sources do not indicate when those people came to the Caribbean.",
        "[No answer can be derived from the provided evidence]; the UK body is not identified.",
        "[Answer not found in the provided evidence; the formation date of Random House is not "
        "given.]",
    ],
)
def test_the_connective_fix_keeps_real_abstentions(sentence: str) -> None:
    assert is_abstention(sentence)


@pytest.mark.parametrize("sentence", ABSTENTIONS)
def test_a_statement_that_only_says_the_evidence_is_silent_is_an_abstention(
    sentence: str,
) -> None:
    assert is_claim_sentence(sentence) and is_abstention(sentence)


@pytest.mark.parametrize("sentence", NOT_ABSTENTIONS)
def test_a_sentence_that_asserts_anything_about_the_world_is_not_an_abstention(
    sentence: str,
) -> None:
    assert not is_abstention(sentence)


def test_abstentions_are_never_sent_marked_or_counted_as_world_claims() -> None:
    answer = "Allen founded Microsoft. The evidence does not state where he was born."
    raw = reply(row(1, ("E1", "Allen founded Microsoft")))
    llm = _roles(raw, answer=answer)
    a, out = _answer(llm, _ev(ALLEN))
    prompt = _calls(llm)[0]["messages"][0]["content"]
    assert "C1: Allen founded Microsoft." in prompt and "C2:" not in prompt
    assert (
        out.text == "Allen founded Microsoft [E1]. The evidence does not state where he was born."
    )
    assert a.last is not None
    assert [(c.index, c.status) for c in a.last.claims] == [(1, CITED), (2, ABSTENTION)]
    assert a.last.claims[1].evidence_ids == () and a.last.claims[1].quote == ""
    assert a.last.n_abstentions == 1 and a.last.abstention_share == 0.5
    assert a.last.claim_coverage_verified == 1.0  # over world claims only
    assert a.last.claim_supported_or_disclosed == 1.0
    assert a.last.claim_coverage_verified_all_sentences == 0.5  # over every claim sentence
    assert a.last.claim_supported_or_disclosed_all_sentences == 1.0  # an abstention discloses
    assert unmark(out.text) == answer


def test_an_answer_of_abstentions_only_makes_no_attribution_call() -> None:
    answer = "Cannot be determined from the provided evidence."
    llm = _roles(reply(), answer=answer)
    a, out = _answer(llm, _ev(ALLEN))
    assert _calls(llm) == [] and out.text == answer
    assert a.last is not None and [c.status for c in a.last.claims] == [ABSTENTION]
    assert a.last.claim_coverage_verified is None  # no world claim
    assert a.last.claim_supported_or_disclosed is None
    assert a.last.abstention_share == 1.0 and a.last.claim_coverage_verified_all_sentences == 0.0
    assert a.last.claim_supported_or_disclosed_all_sentences == 1.0


def test_the_attributor_cannot_turn_a_world_claim_into_an_abstention() -> None:
    """The kind is the service's: a world claim the attributor calls unsupported is
    `unsupported` (marked), never an abstention, and an abstention it is never asked about."""
    raw = reply(row(1, unsupported=True))
    a, out = _answer(_roles(raw, answer="Allen founded Microsoft."), _ev(ALLEN))
    assert a.last is not None and [c.status for c in a.last.claims] == [UNSUPPORTED]
    assert out.text == "Allen founded Microsoft [unsupported]."


# ----------------------------------------------------------------- review B: a quote must touch the claim

YELTSIN = EvidenceUnit.make(
    corpus_id="c",
    doc_id="y",
    span="0:1",
    title="Boris Yeltsin",
    text="He was the first president of the Russian Federation, in the city of Moscow, 1991.",
)
CLAIM = "Boris Yeltsin died in Paris in 1850."


@pytest.mark.parametrize(
    ("quote", "why"),
    [
        ("Boris Yeltsin", "title"),  # 13 characters, but only the item's title
        (" in the city of ", "shares no"),  # in the body, shares nothing with the claim
    ],
)
def test_a_quote_from_the_title_only_or_sharing_nothing_with_the_claim_is_not_verified(
    quote: str, why: str
) -> None:
    llm = _roles(reply(row(1, ("E1", quote))), answer=CLAIM)
    a, out = _answer(llm, Evidence.of([YELTSIN]), reask=False)
    assert out.text == CLAIM and a.last is not None
    assert [c.status for c in a.last.claims] == [UNRESOLVED]
    llm = _roles([reply(row(1, ("E1", quote))), reply(row(1, unsupported=True))], answer=CLAIM)
    _answer(llm, Evidence.of([YELTSIN]))
    assert why in str(_calls(llm)[1]["messages"][-1]["content"])  # the re-ask says why


def test_a_body_quote_sharing_a_number_or_a_content_word_is_verified() -> None:
    for quote in ("the Russian Federation, in the city", "city of Moscow, 1991"):
        answer = "Yeltsin led the Russian Federation from 1991."
        a, out = _answer(
            _roles(reply(row(1, ("E1", quote))), answer=answer), Evidence.of([YELTSIN])
        )
        assert a.last is not None and a.last.claims[0].status == CITED, quote
        assert a.last.claims[0].quote_shares_claim_token is True


def test_quote_overlap_is_recorded_per_claim_and_as_a_rate() -> None:
    answer = "Yeltsin led the Russian Federation. Boris Yeltsin died in Paris. He was tall."
    raw = reply(
        row(1, ("E1", "first president of the Russian Federation")),  # shares: overlap
        row(2, ("E1", " in the city of Moscow")),  # in the body, shares nothing
        row(3),  # no quote at all: not counted
    )
    a, _ = _answer(_roles(raw, answer=answer), Evidence.of([YELTSIN]), reask=False)
    assert a.last is not None
    assert [c.quote_shares_claim_token for c in a.last.claims] == [True, False, None]
    assert a.last.quote_overlap_rate == 0.5
    rec = a.last.record()
    assert rec["quote_overlap_rate"] == 0.5
    assert [c["quote_shares_claim_token"] for c in rec["claims"]] == [True, False, None]
    assert (rec["quotes_in_body"], rec["quotes_sharing_claim_token"]) == (2, 1)


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ('He said "Go." Then he left.', ['He said "Go."', "Then he left."]),
        ("He said “Go.” Then he left.", ["He said “Go.”", "Then he left."]),
        ("It was (in 1901.) Then it ended.", ["It was (in 1901.)", "Then it ended."]),
        ("He waited… Then he left.", ["He waited…", "Then he left."]),
        ("He waited… and left.", ["He waited… and left."]),  # no capital: not a new sentence
    ],
)
def test_a_sentence_ends_after_a_closing_quote_or_an_ellipsis_before_a_capital(
    text: str, sentences: list[str]
) -> None:
    """Review E. Only the attributed answerer splits with this function (the citing
    answerer has its own split, unchanged: the citing_v2 replay pin covers it)."""
    assert [text[s:e] for s, e in split_sentences(text)] == sentences


def test_a_marker_goes_before_a_closing_quote_s_punctuation() -> None:
    answer = 'Allen said "I founded Microsoft." He was born in Seattle.'
    raw = reply(row(1, ("E1", "Allen founded Microsoft")), row(2, unsupported=True))
    a, out = _answer(_roles(raw, answer=answer), _ev(ALLEN))
    assert out.text == (
        'Allen said "I founded Microsoft [E1]." He was born in Seattle [unsupported].'
    )
    assert unmark(out.text) == answer


# ----------------------------------------------------------------- every check is recorded


def test_every_offered_support_and_every_reply_is_recorded() -> None:
    ev = _ev(ALLEN, SEATTLE)
    first = reply(
        row(1, ("E1", "Allen founded Microsoft"), ("E2", "a quote that is nowhere at all")),
        row(2, ("E2", "T1"), ("E9", "whatever it says here")),
    )
    second = reply(row(2, ("E2", "born in Seattle, Washington")))
    a, _ = _answer(_roles([first, second]), ev)
    assert a.last is not None
    assert a.last.replies == ({"call": "first", "text": first}, {"call": "reask", "text": second})
    checks = [
        (c["call"], c["claim"], c["sentence"], c["label"], c["matched_in"], c["verdict"])
        for c in a.last.checks
    ]
    assert checks == [
        ("first", 1, 1, "E1", "body", "verified"),
        ("first", 1, 1, "E2", "none", "rejected"),
        ("first", 2, 2, "E2", "none", "rejected"),  # "T1": shorter than the minimum
        ("first", 2, 2, "E9", "none", "dropped"),
        ("reask", 2, 2, "E2", "body", "verified"),
    ]
    ok = a.last.checks[0]
    assert ok["quote"] == "Allen founded Microsoft" and ok["reason"] == ""
    assert set(ok["shared_tokens"]) >= {"allen", "founded", "microsoft"}
    assert "nowhere in E2" in a.last.checks[1]["reason"]
    rec = a.last.record()
    assert rec["checks"] == list(a.last.checks) and rec["replies"] == list(a.last.replies)
    assert json.loads(json.dumps(rec)) == rec


def test_a_title_only_match_is_recorded_as_such() -> None:
    llm = _roles(reply(row(1, ("E1", "Boris Yeltsin"))), answer=CLAIM)
    a, _ = _answer(llm, Evidence.of([YELTSIN]), reask=False)
    assert a.last is not None and a.last.checks[0]["matched_in"] == "title"
    assert a.last.checks[0]["verdict"] == "rejected"


# ----------------------------------------------------------------- parse "C1: <text>"


def test_a_claim_number_written_with_the_claim_text_is_read() -> None:
    """gpt-oss writes "claim": "C1: Lady Anne Campbell." (measured: 29 units)."""
    raw = json.dumps(
        {
            "claims": [
                {
                    "claim": "C1: Paul Allen founded Microsoft.",
                    "support": [{"label": "E1", "quote": "Allen founded Microsoft"}],
                },
                {"claim": "2: He was born in Seattle.", "support": [], "unsupported": True},
            ]
        }
    )
    a, _ = _answer(_roles(raw), _ev(ALLEN), reask=False)
    assert a.last is not None and [c.status for c in a.last.claims] == [CITED, UNSUPPORTED]
    assert a.last.dropped == 0


# ----------------------------------------------------------------- typed comparisons


def _items(*pairs: tuple[str, str]) -> Evidence:
    return Evidence.of(
        [
            EvidenceUnit.make(corpus_id="c", doc_id=f"p{i}", span="0:1", title=t, text=x)
            for i, (t, x) in enumerate(pairs)
        ]
    )


def _labels_of(ev: Evidence, *titles: str) -> list[str]:
    return [f"E{i}" for i, u in enumerate(ev.units, 1) if u.title in titles]


def _ask(question: str, attributor: Any, answer: str, ev: Evidence, **kw: Any) -> Any:
    llm = _roles(attributor, answer=answer)
    view = make_view(
        task_id="t", suite_id="s", question=question, instructions="Answer the question.",
        corpus_id="c", corpus_hash="h", word_cap=30,
    )  # fmt: skip
    a = AttributingAnswerer(FrozenLLMAnswerer(llm, unit_chars=1200), llm, nonce_secret=KEY, **kw)
    a.answer(view, ev, Draft(text="draft"), seed=3, ledger=BudgetLedger(1))
    assert a.last is not None
    return a.last, llm


PITERS = (
    "André Piters",
    "André Piters( 18 January 1931 – 23 October 2014) was a Belgian footballer.",
)
WINBERG = (
    "Claes-Ulrik Winberg",
    "Claes-Ulrik Winberg( 23 September 1925 – 31 May 1989) was a Swedish industrialist.",
)
FERAOUN = (
    "Mouloud Feraoun",
    "Mouloud Feraoun( 8 March 1913 – 15 March 1962) was an Algerian writer born in Kabylie.",
)
SHAH = ("Helly Shah", "Helly Shah( born 7 January 1996) is an Indian television actress.")
LIFESPANS = (("André Piters", "18 January 1931 – 23 October 2014"),
             ("Claes-Ulrik Winberg", "23 September 1925 – 31 May 1989"))  # fmt: skip


def _supports(ev: Evidence, *pairs: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple((_labels_of(ev, t)[0], q) for t, q in pairs)


def test_lived_longer_compares_the_two_lifespans() -> None:
    ev = _items(PITERS, WINBERG)
    q = "Who lived longer, André Piters or Claes-Ulrik Winberg?"
    claim = "André Piters lived longer than Claes-Ulrik Winberg."  # 83 years against 64
    last, _ = _ask(q, reply(row(1, *_supports(ev, *LIFESPANS))), claim, ev, reask=False)
    assert last.claims[0].status == CITED and len(last.claims[0].labels) == 2


def test_a_comparison_whose_direction_contradicts_the_years_is_never_verified() -> None:
    """The quotes are the right items' lifespans and share the claim's names, so the normal
    check alone would pass them: the typed years decide, and they contradict the claim."""
    ev = _items(PITERS, WINBERG)
    q = "Who lived longer, André Piters or Claes-Ulrik Winberg?"
    claim = "Claes-Ulrik Winberg lived longer than André Piters."  # wrong: 64 against 83
    named = (("André Piters", "André Piters( 18 January 1931 – 23 October 2014)"),
             ("Claes-Ulrik Winberg", "Claes-Ulrik Winberg( 23 September 1925 – 31 May 1989)"))  # fmt: skip
    last, llm = _ask(
        q, [reply(row(1, *_supports(ev, *named))), reply(row(1, unsupported=True))], claim, ev
    )
    assert last.claims[0].status == UNSUPPORTED  # after the re-ask: never CITED
    reask = str(_calls(llm)[1]["messages"][-1]["content"])
    assert "contradict" in reask


@pytest.mark.parametrize(
    ("claim", "cited"),
    [
        ("Helly Shah was born later.", True),  # 1996 against 1913
        ("Mouloud Feraoun was born later.", False),  # the years say the opposite
        ("Mouloud Feraoun is older.", True),
        ("Helly Shah is older.", False),
    ],
)
def test_a_one_entity_comparison_takes_the_other_entity_from_the_question(
    claim: str, cited: bool
) -> None:
    ev = _items(FERAOUN, SHAH)
    q = "Who was born later, Mouloud Feraoun or Helly Shah?"
    sup = _supports(ev, ("Mouloud Feraoun", "8 March 1913 – 15 March 1962"),
                    ("Helly Shah", "born 7 January 1996"))  # fmt: skip
    last, _ = _ask(q, reply(row(1, *sup)), claim, ev, reask=False)
    assert (last.claims[0].status == CITED) is cited


def test_died_first_compares_the_death_years() -> None:
    ev = _items(PITERS, WINBERG)
    q = "Who died first, André Piters or Claes-Ulrik Winberg?"
    last, _ = _ask(q, reply(row(1, *_supports(ev, *LIFESPANS))), "Claes-Ulrik Winberg died first.",
                   ev, reask=False)  # fmt: skip
    assert last.claims[0].status == CITED  # 1989 before 2014
    last, _ = _ask(q, reply(row(1, *_supports(ev, *LIFESPANS))), "André Piters died first.", ev,
                   reask=False)  # fmt: skip
    assert last.claims[0].status != CITED


def test_came_out_first_reads_a_typed_release_year() -> None:
    ev = _items(
        ("The Mask of Fu Manchu", "The Mask of Fu Manchu is a 1932 pre-Code adventure film."),
        ("Legend of the Sea Wolf", "Legend of the Sea Wolf is a 1975 Italian adventure film."),
    )
    q = "Which film came out first, The Mask of Fu Manchu or Legend of the Sea Wolf?"
    sup = _supports(ev, ("The Mask of Fu Manchu", "is a 1932 pre-Code adventure film"),
                    ("Legend of the Sea Wolf", "is a 1975 Italian adventure film"))  # fmt: skip
    last, _ = _ask(q, reply(row(1, *sup)), "The Mask of Fu Manchu came out first.", ev,
                   reask=False)  # fmt: skip
    assert last.claims[0].status == CITED
    last, _ = _ask(q, reply(row(1, *sup)), "Legend of the Sea Wolf came out first.", ev,
                   reask=False)  # fmt: skip
    assert last.claims[0].status != CITED


@pytest.mark.parametrize(
    ("entity", "noise", "other", "other_quote", "question", "claim"),
    [
        (  # a renaming year
            ("Noerr", "Noerr( named Nörr Stiefenhofer Lutz before 2010) is a law firm."),
            "named Nörr Stiefenhofer Lutz before 2010",
            ("Hengeler Mueller", "Hengeler Mueller was founded in 1853."),
            "was founded in 1853",
            "Which was established first, Noerr or Hengeler Mueller?",
            "Noerr was established first.",
        ),
        (  # tour dates
            (
                "Celine: Through the Eyes of the World",
                "Celine: Through the Eyes of the World is a documentary film chronicling Celine "
                "Dion during her 2008 – 2009 Taking Chances tour.",
            ),
            "during her 2008 – 2009 Taking Chances tour",
            ("The Mask of Fu Manchu", "The Mask of Fu Manchu is a 1932 pre-Code adventure film."),
            "is a 1932 pre-Code adventure film",
            "Which came out first, Celine: Through the Eyes of the World or The Mask of Fu Manchu?",
            "Celine: Through the Eyes of the World came out first.",
        ),
    ],
)
def test_an_untyped_year_never_decides_a_comparison(
    entity: tuple[str, str],
    noise: str,
    other: tuple[str, str],
    other_quote: str,
    question: str,
    claim: str,
) -> None:
    """Measured: "Noerr was established first." took a renaming year, a concert
    film took its tour's years. Those are not typed facts: the comparison is not decided by
    them (the normal check decides, and these quotes share no token with the claims)."""
    ev = _items(entity, other)
    sup = _supports(ev, (entity[0], noise), (other[0], other_quote))
    last, _ = _ask(question, reply(row(1, *sup)), claim, ev, reask=False)
    assert last.claims[0].status != CITED
    noisy = next(c for c in last.checks if c["quote"] == noise)
    assert not {"founding", "release"} & set(noisy.get("typed", {}))


def test_founded_first_reads_a_typed_founding_year() -> None:
    ev = _items(
        ("Noerr", "Noerr is a law firm founded in 1950 in Munich."),
        ("Hengeler Mueller", "Hengeler Mueller was founded in 1853."),
    )
    q = "Which was established first, Noerr or Hengeler Mueller?"
    sup = _supports(ev, ("Noerr", "a law firm founded in 1950 in Munich"),
                    ("Hengeler Mueller", "was founded in 1853"))  # fmt: skip
    last, _ = _ask(q, reply(row(1, *sup)), "Hengeler Mueller was established first.", ev,
                   reask=False)  # fmt: skip
    assert last.claims[0].status == CITED
    last, _ = _ask(q, reply(row(1, *sup)), "Noerr was established first.", ev, reask=False)
    assert last.claims[0].status != CITED


def test_same_country_with_one_word_missing_keeps_the_normal_check() -> None:
    ev = _items(
        ("Ken Loach", "Ken Loach (born 17 June 1936) is an English film director."),
        ("Mike Leigh", "Mike Leigh (born 20 February 1943) is a writer and director."),
    )
    claim = "Yes, Ken Loach and Mike Leigh are from the same country."
    sup = _supports(ev, ("Ken Loach", "Ken Loach (born 17 June 1936) is an English"),
                    ("Mike Leigh", "Mike Leigh (born 20 February 1943) is a writer"))  # fmt: skip
    last, _ = _ask("Are they from the same country?", reply(row(1, *sup)), claim, ev, reask=False)
    assert last.claims[0].status == CITED  # by the normal check ("Loach", "Leigh")


def test_a_resolved_comparison_without_both_typed_facts_is_not_verified() -> None:
    """Both compared entities are known (the claim and the question name them), so only
    their typed facts can verify it: one side alone, even with a quote that shares the
    claim's names, verifies nothing (a direction cannot be checked from one year)."""
    ev = _items(FERAOUN, SHAH)
    q = "Who was born later, Mouloud Feraoun or Helly Shah?"
    sup = _supports(ev, ("Helly Shah", "Helly Shah( born 7 January 1996)"))
    last, llm = _ask(
        q, [reply(row(1, *sup)), reply(row(1, *sup))], "Helly Shah was born later.", ev
    )
    assert last.claims[0].status == UNRESOLVED
    assert [c["verdict"] for c in last.checks] == ["rejected", "rejected"]
    assert "each compared entity" in str(_calls(llm)[1]["messages"][-1]["content"])


def test_a_question_naming_no_other_entity_keeps_the_normal_check() -> None:
    ev = _items(FERAOUN, SHAH)
    sup = _supports(ev, ("Mouloud Feraoun", "8 March 1913 – 15 March 1962"),
                    ("Helly Shah", "born 7 January 1996"))  # fmt: skip
    last, _ = _ask("Who is older?", reply(row(1, *sup)), "Mouloud Feraoun is older.", ev,
                   reask=False)  # fmt: skip
    # no comparison partner: the normal check, and these quotes share nothing with the claim
    assert last.claims[0].status == UNRESOLVED


@pytest.mark.parametrize(
    ("claim", "words", "cited"),
    [
        ("Yes, Ken Loach and Mike Leigh are from the same country.", ("English", "English"), True),
        ("Yes, Ken Loach and Mike Leigh are from the same country.", ("English", "Polish"), False),
        (
            "No, Ken Loach and Mike Leigh are not from the same country.",
            ("English", "Polish"),
            True,
        ),
        (
            "No, Ken Loach and Mike Leigh are not from the same country.",
            ("English", "English"),
            False,
        ),
    ],
)
def test_same_country_needs_both_words_and_agreement(
    claim: str, words: tuple[str, str], cited: bool
) -> None:
    ev = _items(
        ("Ken Loach", f"Ken Loach (born 17 June 1936) is an {words[0]} film director."),
        ("Mike Leigh", f"Mike Leigh (born 20 February 1943) is an {words[1]} writer."),
    )
    sup = _supports(ev, ("Ken Loach", f"is an {words[0]} film director"),
                    ("Mike Leigh", f"is an {words[1]} writer"))  # fmt: skip
    last, _ = _ask("Are Ken Loach and Mike Leigh from the same country?", reply(row(1, *sup)),
                   claim, ev, reask=False)  # fmt: skip
    assert (last.claims[0].status == CITED) is cited


@pytest.mark.parametrize(
    "claim",
    [
        "Devil on Deck's director died earlier.",
        "Its director died first.",
        "The director of Devil on Deck was born later.",
        "Marriage In Name Only director died later.",
    ],
)
def test_a_possessive_or_multi_hop_comparison_keeps_the_normal_check(claim: str) -> None:
    ev = _items(("Devil on Deck", "Devil on Deck is a 1932 American film."))
    last, _ = _ask("Whose director died first?", reply(row(1, ("E1", "is a 1932 American film"))),
                   claim, ev, reask=False)  # fmt: skip
    assert last.claims[0].status == UNRESOLVED


@pytest.mark.parametrize(
    ("claim", "kind"),
    [
        ("André Piters lived longer than Claes-Ulrik Winberg.", "temporal"),
        ("Mouloud Feraoun was born later.", "temporal"),
        ("The Mask of Fu Manchu came out first.", "temporal"),
        ("Eleanor of Lancaster is older.", "temporal"),
        ("Yes, Ken Loach and Mike Leigh are from the same country.", "nationality"),
        ("He was the first president of Russia.", None),  # not a comparison
        ("Isaac Tigrett.", None),  # answer-only: no title rule
        ("Devil on Deck's director died earlier.", None),  # multi-hop: excluded
        ("Yale Herald, by the historian who advises younger historians.", None),
    ],
)
def test_comparison_claims_are_detected_deterministically(claim: str, kind: str | None) -> None:
    assert comparison_kind(claim) == kind


def test_a_shorter_title_inside_a_longer_named_entity_is_not_that_entity() -> None:
    """ "Legend of the Sea Wolf" names Legend of the Sea Wolf, not The Sea Wolf (1941 film)."""
    ev = _items(
        ("The Sea Wolf (1941 film)", "The Sea Wolf is a 1941 American adventure drama film."),
        ("Legend of the Sea Wolf", "Legend of the Sea Wolf is a 1975 Italian adventure film."),
        ("The Mask of Fu Manchu", "The Mask of Fu Manchu is a 1932 pre-Code adventure film."),
    )
    q = "Which came out first, Legend of the Sea Wolf or The Mask of Fu Manchu?"
    sup = _supports(ev, ("The Sea Wolf (1941 film)", "is a 1941 American adventure drama film"),
                    ("The Mask of Fu Manchu", "is a 1932 pre-Code adventure film"))  # fmt: skip
    last, _ = _ask(q, reply(row(1, *sup)), "Legend of the Sea Wolf came out first.", ev,
                   reask=False)  # fmt: skip
    assert last.claims[0].status != CITED  # 1941 is The Sea Wolf's year, not Legend's


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("is a mountain in the Andes of Peru", "is a Peruvian mountain", True),  # demonym = country
        ("in Brisbane, the state capital of Queensland, Australia",
         "is located in New South Wales, Australia", True),  # "New South Wales" is no country
        ("is a 1924 British silent film", "is a 2013 American drama film", False),
    ],
)  # fmt: skip
def test_same_country_compares_canonical_countries(a: str, b: str, same: bool) -> None:
    """Measured: "Peru" against "Peruvian" and "New South Wales, Australia"
    against "Australia" were read as different countries."""
    ev = _items(("Alpha Place", f"Alpha Place {a}."), ("Beta Place", f"Beta Place {b}."))
    sup = _supports(ev, ("Alpha Place", a), ("Beta Place", b))
    for claim, expect in (
        ("Yes, Alpha Place and Beta Place are in the same country.", same),
        ("No, Alpha Place and Beta Place are not in the same country.", not same),
    ):
        last, _ = _ask("Are Alpha Place and Beta Place in the same country?", reply(row(1, *sup)),
                       claim, ev, reask=False)  # fmt: skip
        assert (last.claims[0].status == CITED) is expect, claim
        assert json.loads(json.dumps(last.record()))["checks"][0]["typed"]["nationality"]


def test_a_question_about_related_entities_keeps_the_normal_check() -> None:
    """Measured: "No, they did not share the same nationality." answered "Do the
    director of film A and the director of film B share the same nationality?"; the films'
    nationalities are not the directors'. A multi-hop question never plans a comparison."""
    ev = _items(
        ("Just Married (1934 film)", "Just Married is a 1934 Italian comedy film."),
        ("The Thirteenth Commandment", "The Thirteenth Commandment is a 1920 American film."),
    )
    q = ("Do director of film Just Married (1934 Film) and director of film The Thirteenth "
         "Commandment share the same nationality?")  # fmt: skip
    sup = _supports(ev, ("Just Married (1934 film)", "is a 1934 Italian comedy film"),
                    ("The Thirteenth Commandment", "is a 1920 American film"))  # fmt: skip
    last, _ = _ask(q, reply(row(1, *sup)), "No, they did not share the same nationality.", ev,
                   reask=False)  # fmt: skip
    assert last.claims[0].status == UNRESOLVED  # the normal check: no shared token
