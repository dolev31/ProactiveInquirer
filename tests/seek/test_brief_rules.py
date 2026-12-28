"""The pure brief rules: parse, judge (findings, answer pipeline, basis),
status, rank and the identity policy."""

from __future__ import annotations

import json
import random

import pytest

from pinq.types import EvidenceUnit
from pinq_service import brief
from pinq_service.brief import (
    Finding,
    Judged,
    ParsedReply,
    brief_policy,
    judge,
    parse_reply,
    rank,
    status_of,
)


def _units(*texts: str, titles: tuple[str, ...] = ()) -> tuple[EvidenceUnit, ...]:
    return tuple(
        EvidenceUnit.make(
            corpus_id="s/search",
            doc_id=f"d{i}",
            span="0:1",
            title=titles[i] if i < len(titles) else f"Title {i}",
            text=t,
        )
        for i, t in enumerate(texts)
    )


def _reply(answer: object = None, findings: object = (), unknown: object = ()) -> str:
    return json.dumps({"answer": answer, "findings": findings, "unknown": unknown})


def _judge(reply: str, units: tuple[EvidenceUnit, ...], max_words: int = 60) -> Judged:
    parsed = parse_reply(reply)
    assert parsed is not None
    return judge(parsed, units, max_words)


# ----------------------------------------------------------------------------- parse


def test_parse_fenced_and_bare_json_with_text_around() -> None:
    body = '{"answer": "Paris", "findings": [{"item": "E1", "quote": "born in Paris"}], "unknown": ["why?"]}'
    for text in (f"```json\n{body}\n```", f"Here you go: {body} Hope that helps.", body):
        got = parse_reply(text)
        assert isinstance(got, ParsedReply)
        assert got.answer == "Paris"
        assert got.findings == (("E1", "born in Paris"),)
        assert got.unknown == ("why?",)
        assert not got.truncated and got.problems == ()


def test_a_truncated_reply_salvages_its_complete_findings() -> None:
    cut = (
        '{"answer": "Paris", "findings": [{"item": "E1", "quote": "born in Paris"}, '
        '{"item": "E2", "quote": "died in Rome in 1990"}, {"item": "E3", "quo'
    )
    got = parse_reply(cut)
    assert got is not None and got.truncated
    assert got.answer is None and got.unknown == ()
    assert got.findings == (("E1", "born in Paris"), ("E2", "died in Rome in 1990"))


def test_a_cut_reply_with_no_complete_finding_does_not_parse() -> None:
    assert parse_reply('{"answer": "Paris", "findings": [{"item": "E1", "quo') is None


@pytest.mark.parametrize("value", ["null", "N/A", "n/a", "unknown", "None", "", "  ", "NULL"])
def test_null_like_answers_are_none(value: str) -> None:
    got = parse_reply(_reply(answer=value))
    assert got is not None and got.answer is None and got.problems == ()
    got = parse_reply('{"answer": null, "findings": []}')
    assert got is not None and got.answer is None


def test_numbers_become_strings_and_other_types_become_none_with_a_problem() -> None:
    got = parse_reply('{"answer": 7, "findings": []}')
    assert got is not None and got.answer == "7" and got.problems == ()
    for bad in ('["Paris"]', "true", '{"a": 1}'):
        got = parse_reply('{"answer": %s, "findings": []}' % bad)
        assert got is not None and got.answer is None and got.problems


def test_absent_keys_parse_and_wrong_container_types_do_not() -> None:
    got = parse_reply('{"answer": "Paris"}')
    assert got is not None and got.findings == () and got.unknown == ()
    assert parse_reply('{"answer": "x", "findings": "E1"}') is None
    assert parse_reply('{"answer": "x", "unknown": "what?"}') is None


def test_no_object_at_all_does_not_parse() -> None:
    for text in ("", "Paris is the answer.", "[1, 2]", '{"foo": 1}', "{ not json"):
        assert parse_reply(text) is None


def test_unknown_entries_are_flattened_cut_and_only_strings_are_kept() -> None:
    long = "w " * 300
    got = parse_reply(_reply(unknown=["when\n did   he die?", 3, "", long]))
    assert got is not None
    assert got.unknown[0] == "when did he die?"
    assert all(len(u) <= brief.BRIEF_UNKNOWN_CHARS for u in got.unknown)
    assert len(got.unknown) == 2


# ----------------------------------------------------------------------------- findings


def test_findings_verify_against_the_item_text_and_show_the_source_sentence() -> None:
    units = _units("Intro. X was not born in 1932. He lived in Rome.", "Other text here.")
    j = _judge(_reply("1932", [{"item": "E1", "quote": "born in 1932"}]), units)
    assert j.findings == (Finding("E1", units[0].uid, 17, 29, "X was not born in 1932."),)
    assert j.findings[0].label == "E1" and j.findings[0].uid == units[0].uid
    assert j.n_proposed == 1 and j.rejected == () and j.n_duplicate == 0


def test_a_bare_and_a_bracketed_label_are_both_accepted() -> None:
    units = _units("The bridge opened in 1932 and closed in 1990.", "Zeta text of the second item.")
    j = _judge(
        _reply(
            None,
            [
                {"item": "E1", "quote": "bridge opened in 1932"},
                {"item": "[E2]", "quote": "text of the second item"},
            ],
        ),
        units,
    )
    assert [f.label for f in j.findings] == ["E1", "E2"]


def test_an_item_that_names_nothing_is_rejected() -> None:
    units = _units("a", "b", "c")
    j = _judge(
        _reply(None, [{"item": "E9", "quote": "x" * 20}, {"item": "3", "quote": "x" * 20}, 7]),
        units,
    )
    assert j.findings == ()
    assert [why for _, why in j.rejected] == [brief.R_NO_ITEM] * 3
    assert j.n_proposed == 3


def test_every_rejection_reason() -> None:
    units = _units("The bridge opened in 1932 and closed later.", titles=("Golden Gate Bridge",))
    j = _judge(
        _reply(
            None,
            [
                {"item": "E1", "quote": "short"},
                {"item": "E1", "quote": "golden gate bridge"},
                {"item": "E1", "quote": "the tunnel opened in 1932"},
                {"item": "E1", "quote": "word " * 60},
                {"item": "E1", "quote": None},
            ],
        ),
        units,
    )
    assert [why for _, why in j.rejected] == [
        brief.R_TOO_SHORT,
        brief.R_TITLE_ONLY,
        brief.R_ABSENT,
        brief.R_TOO_LONG,
        brief.R_TOO_SHORT,
    ]
    assert all(label == "E1" for label, _ in j.rejected)


def test_a_word_boundary_miss_is_rejected() -> None:
    units = _units("He was the grandson of John Smith.")
    j = _judge(_reply(None, [{"item": "E1", "quote": "son of John Smith"}]), units)
    assert j.findings == () and j.rejected == (("E1", brief.R_ABSENT),)


def test_duplicates_are_counted_not_rejected() -> None:
    units = _units("The bridge opened in 1932 and closed in 1990.")
    q = {"item": "E1", "quote": "bridge opened in 1932"}
    j = _judge(_reply(None, [q, dict(q), {"item": "e1", "quote": "Bridge OPENED in 1932."}]), units)
    assert len(j.findings) == 1 and j.n_duplicate == 2 and j.rejected == ()
    assert j.n_proposed == 3


def test_the_cap_keeps_the_first_five_verified() -> None:
    text = " ".join(f"Sentence number {i} is here." for i in range(8))
    units = _units(text)
    qs = [{"item": "E1", "quote": f"sentence number {i} is here"} for i in range(8)]
    qs.insert(1, {"item": "E1", "quote": "not in the text at all"})
    j = _judge(_reply(None, qs), units)
    assert len(j.findings) == brief.BRIEF_MAX_FINDINGS == 5
    assert [f.shown for f in j.findings] == [f"Sentence number {i} is here." for i in range(5)]
    assert len(j.rejected) == 1  # the cap's overflow is a warning, not a rejection
    assert any("5" in w for w in j.warnings)


def test_unknown_is_capped_at_three() -> None:
    j = _judge(_reply(None, [], ["a?", "b?", "c?", "d?"]), _units("x"))
    assert j.unknown == ("a?", "b?", "c?")


# ----------------------------------------------------------------------------- answer


_BORN = "X was born in Paris in 1932 and moved to Rome."
_FIND = [{"item": "E1", "quote": "born in Paris in 1932"}]


def test_an_abstention_is_dropped_before_the_cap() -> None:
    j = _judge(_reply("The evidence does not state when he died.", _FIND), _units(_BORN), 3)
    assert j.answer is None and j.answer_dropped == "hedge" and j.basis is None


def test_an_abstention_sentence_makes_the_whole_answer_null() -> None:
    # The abstention sentence no longer goes while the rest stays
    j = _judge(_reply("Paris. The evidence does not say more.", _FIND), _units(_BORN))
    assert j.answer is None and j.answer_dropped == "hedge"


def test_an_unclear_statement_is_null_with_why_hedge() -> None:
    j = _judge(_reply("It is unclear whether he was born in Paris.", _FIND), _units(_BORN))
    assert j.answer is None and j.answer_dropped == "hedge"


@pytest.mark.parametrize(
    "hedge",
    [
        "He was probably born in Paris, but it is unclear.",
        "The evidence suggests Paris.",
        "Paris, though the information is not stated clearly.",
    ],
)
def test_a_hedge_is_never_returned_as_an_answer(hedge: str) -> None:
    j = _judge(_reply(hedge, _FIND), _units(_BORN))
    assert j.answer is None and j.answer_dropped == "hedge"


def test_a_valid_answer_with_no_verified_finding_is_unsupported() -> None:
    j = _judge(_reply("Paris", [{"item": "E1", "quote": "made up words here"}]), _units(_BORN))
    assert j.answer is None and j.answer_dropped == "unsupported"
    assert j.rejected and j.findings == ()
    j = _judge(_reply("Paris"), _units(_BORN))
    assert j.answer is None and j.answer_dropped == "unsupported"


def test_markers_in_the_answer_are_stripped_with_a_warning() -> None:
    j = _judge(_reply("Paris [E2] and Rome [E1].", _FIND), _units(_BORN, "other"))
    assert j.answer == "Paris and Rome."
    assert any("marker" in w for w in j.warnings)


def test_the_word_cap_is_applied_last() -> None:
    j = _judge(_reply("Paris in France on the river Seine", _FIND), _units(_BORN), 3)
    assert j.answer == "Paris in France"


def test_a_null_answer_is_not_dropped() -> None:
    j = _judge(_reply(None, _FIND, ["when?"]), _units(_BORN))
    assert j.answer is None and j.answer_dropped == "none" and len(j.findings) == 1


def test_the_truncated_flag_becomes_a_warning() -> None:
    j = _judge(
        '{"answer": "x", "findings": [{"item": "E1", "quote": "born in Paris in 1932"}, {"item": "E1", "quo',
        _units(_BORN),
    )
    assert j.answer is None and len(j.findings) == 1
    assert any("cut" in w for w in j.warnings)


# ----------------------------------------------------------------------------- basis


def _basis(
    answer: str, units: tuple[EvidenceUnit, ...], findings: list[dict[str, str]]
) -> str | None:
    j = _judge(_reply(answer, findings), units)
    assert j.answer is not None, j.answer_dropped
    return j.basis


def test_basis_inferred_when_the_answer_opens_with_a_verdict() -> None:
    assert _basis("No, he was born in Paris", _units(_BORN), _FIND) == "inferred"
    assert _basis("Yes", _units(_BORN), _FIND) == "inferred"


def test_basis_stated_when_one_finding_contains_the_answer() -> None:
    units = _units("Tangled Destinies is a 1932 film directed by Frank R. Strayer.", "Other.")
    f = [{"item": "E1", "quote": "a 1932 film directed by Frank R. Strayer"}]
    assert _basis("Strayer", units, f) == "stated"
    assert _basis("Frank R. Strayer.", units, f) == "stated"


def test_basis_inferred_when_the_words_come_from_two_findings() -> None:
    units = _units("Alpha was born in Paris, the capital.", "Beta died in Rome long ago.")
    f = [
        {"item": "E1", "quote": "born in Paris, the capital"},
        {"item": "E2", "quote": "died in Rome long ago"},
    ]
    assert _basis("Paris and Rome", units, f) == "inferred"


def test_basis_respects_word_boundaries() -> None:
    units = _units("He ruled for 12 May days of the year.")
    f = [{"item": "E1", "quote": "ruled for 12 May days"}]
    assert _basis("12 years", units, f) == "inferred"
    units = _units("Mother of invention, 1932 and 12 more.")
    assert _basis("12", units, [{"item": "E1", "quote": "1932 and 12 more"}]) == "stated"
    assert _basis("193", units, [{"item": "E1", "quote": "1932 and 12 more"}]) == "inferred"


def test_a_short_name_inside_a_finding_is_stated() -> None:
    units = _units("Ra is the sun god of ancient Egypt.")
    assert _basis("Ra", units, [{"item": "E1", "quote": "Ra is the sun god of"}]) == "stated"


def test_basis_is_none_without_an_answer() -> None:
    j = _judge(_reply(None, _FIND), _units(_BORN))
    assert j.basis is None


# ----------------------------------------------------------------------------- status


@pytest.mark.parametrize(
    ("n_verified", "answer", "n_gathered", "want"),
    [
        (2, "Paris", 5, "answered"),
        (1, "Paris", 1, "answered"),
        (2, None, 5, "partial"),
        (0, None, 5, "evidence_only"),
        (0, None, 0, "not_found"),
    ],
)
def test_status_table(n_verified: int, answer: str | None, n_gathered: int, want: str) -> None:
    assert status_of(n_verified, answer, n_gathered) == want


def test_exactly_one_status_holds_for_random_cases() -> None:
    rng = random.Random(20261205)
    seen: set[str] = set()
    for _ in range(2000):
        n_gathered = rng.randint(0, 9)
        n_verified = rng.randint(0, min(n_gathered, 5))
        answer = rng.choice([None, "x"]) if n_verified else None
        rules = {
            "answered": answer is not None,
            "partial": answer is None and n_verified >= 1,
            "evidence_only": n_verified == 0 and n_gathered >= 1,
            "not_found": n_gathered == 0,
        }
        holding = [s for s, ok in rules.items() if ok]
        assert len(holding) == 1, (n_verified, answer, n_gathered, holding)
        assert status_of(n_verified, answer, n_gathered) == holding[0]
        seen.add(holding[0])
    assert seen == set(rules)


def _j(answer: str | None, n: int) -> Judged:
    fs = tuple(Finding(f"E{i + 1}", f"u{i}", 0, 1, "s") for i in range(n))
    return Judged(answer, None, "none", fs, (), n, 0, (), ())


def test_rank_orders_status_then_verified_findings() -> None:
    assert rank(_j("a", 1)) > rank(_j(None, 4)) > rank(_j(None, 1)) > rank(_j(None, 0))
    assert rank(_j("a", 2)) > rank(_j("a", 1))
    assert rank(_j(None, 0)) == (0, 0)


# ----------------------------------------------------------------------------- identity


def test_brief_policy_has_every_identity_field_and_moves_with_each_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = brief_policy(True, True, repair_min_s=3.0, answer_grace_s=2.0)
    assert set(base) >= {
        "version",
        "json_mode",
        "max_tokens",
        "quote_min_chars",
        "quote_max_chars",
        "max_findings",
        "finding_show_chars",
        "max_unknown",
        "unknown_chars",
        "repair",
        "abstention_rule",
        "answer_repair_min_s",
        "answer_grace_s",
        "hedge_patterns",
        "rule_tables",
    }
    assert base["version"] == brief.BRIEF_VERSION == "seek-brief-v2"
    assert brief_policy(False, True, repair_min_s=3.0, answer_grace_s=2.0) != base
    assert brief_policy(True, False, repair_min_s=3.0, answer_grace_s=2.0) != base
    for const in (
        "BRIEF_MAX_TOKENS",
        "BRIEF_MAX_FINDINGS",
        "BRIEF_QUOTE_MAX_CHARS",
        "BRIEF_FINDING_SHOW_CHARS",
        "BRIEF_MAX_UNKNOWN",
        "BRIEF_UNKNOWN_CHARS",
        "QUOTE_MIN_CHARS",
        "BRIEF_VERSION",
    ):
        value = getattr(brief, const)
        monkeypatch.setattr(brief, const, value + 1 if isinstance(value, int) else value + "x")
        assert brief_policy(True, True, repair_min_s=3.0, answer_grace_s=2.0) != base, const
        monkeypatch.setattr(brief, const, value)
    assert brief_policy(True, True, repair_min_s=3.0, answer_grace_s=2.0) == base


# ----------------------------------------------------------------------------- revision 3

STRAYER = "Tangled Destinies is a 1932 American film directed by Frank R. Strayer. It was lost."
STRAYER_F = [{"item": "E1", "quote": "a 1932 American film directed by Frank R. Strayer"}]


def _jr(answer: object, findings: list[dict[str, str]], text: str, max_words: int = 60) -> Judged:
    return _judge(_reply(answer, findings), _units(text), max_words)


@pytest.mark.parametrize(
    ("text", "quote", "answer"),
    [
        ("The town's population was 1,200 in 2010.", "the town's population was 1,200", "200"),
        (
            "The bridge cost 12.5 million dollars to build.",
            "the bridge cost 12.5 million dollars",
            "12",
        ),
        (
            "The film was directed by John Smith-Jones in 1950.",
            "the film was directed by John Smith-Jones",
            "John Smith",
        ),
        (
            "The farm has an area of 10² square metres in total.",
            "an area of 10² square metres",
            "102 square metres",
        ),
    ],
)
def test_r3_a_fragment_of_a_token_is_inferred_never_stated(
    text: str, quote: str, answer: str
) -> None:
    j = _jr(answer, [{"item": "E1", "quote": quote}], text)
    assert len(j.findings) == 1 and j.answer == answer and j.basis == "inferred"


def test_r3_the_whole_token_is_still_stated() -> None:
    j = _jr(
        "1,200",
        [{"item": "E1", "quote": "the town's population was 1,200"}],
        "The town's population was 1,200 in 2010.",
    )
    assert j.basis == "stated"
    j = _jr(
        "John Smith-Jones",
        [{"item": "E1", "quote": "directed by John Smith-Jones"}],
        "Directed by John Smith-Jones in 1950.",
    )
    assert j.basis == "stated"


def test_r4_an_answer_with_any_abstention_sentence_is_null_with_why_hedge() -> None:
    j = _jr(
        "Frank R. Strayer. This cannot be determined from the provided evidence.",
        STRAYER_F,
        STRAYER,
    )
    assert j.answer is None and j.answer_dropped == "hedge" and j.basis is None
    assert len(j.findings) == 1 and brief.status_of(len(j.findings), j.answer, 1) == "partial"
    j = _jr("The evidence does not state when he died.", STRAYER_F, STRAYER, 3)
    assert j.answer is None and j.answer_dropped == "hedge"
    j = _jr("Paris. The evidence does not say more.", STRAYER_F, STRAYER)
    assert j.answer is None and j.answer_dropped == "hedge"


@pytest.mark.parametrize(
    "answer",
    [
        "N/A.",
        "None.",
        "null.",
        "?",
        "…",
        "-",
        "!!!",
        "I don't know.",
        "I don’t know.",
        "Not sure.",
        "It's not clear who directed it.",
        "No idea.",
        "Hard to say.",
        "I cannot say.",
        "The sources indicate Frank R. Strayer.",
        "Evidence suggests Frank R. Strayer.",
        "The evidence shows Frank R. Strayer.",
        "E1 says the director was Frank R. Strayer.",
        "The snippets don't specify.",
        "Per E1, Frank R. Strayer.",
        "According to E1, Frank R. Strayer.",
        "The sources do not say.",
    ],
)
def test_r5_non_answers_are_null(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer is None, answer
    assert j.basis is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), 1e400])
def test_r5_non_finite_numbers_are_null(value: float) -> None:
    reply = '{"answer": %s, "findings": []}' % (
        "NaN" if value != value else "Infinity" if value > 0 else "-Infinity"
    )
    got = parse_reply(reply)
    assert got is not None and got.answer is None


def test_r5_an_ordinary_answer_with_a_hedge_looking_word_survives() -> None:
    for answer in ("Frank R. Strayer", "Strayer, the sources' author", "Yes"):
        j = _jr(answer, STRAYER_F, STRAYER)
        assert j.answer == answer, answer


def test_r6_the_basis_is_computed_on_the_uncapped_answer() -> None:
    src = "He was born in Lyon, not in Paris as often claimed."
    f = [{"item": "E1", "quote": "He was born in Lyon, not in Paris"}]
    j = _jr("Paris is wrong; he was born in Lyon.", f, src, 1)
    assert j.answer == "Paris" and j.basis == "inferred" and j.answer_cut is True
    j = _jr("Paris is wrong; he was born in Lyon.", f, src, 60)
    assert j.answer_cut is False
    j = _jr("Lyon", f, src, 1)
    assert j.basis == "stated" and j.answer_cut is False


def test_r11_a_null_list_counts_as_absent() -> None:
    got = parse_reply('{"answer": "x y", "findings": null, "unknown": null}')
    assert got is not None and got.findings == () and got.unknown == ()


def test_r15_the_policy_carries_when_the_repair_runs() -> None:
    base = brief_policy(True, True, repair_min_s=3.0, answer_grace_s=2.0)
    assert base["answer_repair_min_s"] == 3.0 and base["answer_grace_s"] == 2.0
    assert brief_policy(True, True, repair_min_s=4.0, answer_grace_s=2.0) != base
    assert brief_policy(True, True, repair_min_s=3.0, answer_grace_s=5.0) != base


# ----------------------------------------------------------------------------- uncertainty words


@pytest.mark.parametrize(
    "answer",
    [
        "Probably Frank R. Strayer.",
        "Frank R. Strayer, probably",
        "Likely Frank R. Strayer",
        "Possibly Frank R. Strayer",
        "Perhaps Frank R. Strayer",
        "It may be Frank R. Strayer",
        "He might be Frank R. Strayer",
        "It could be Frank R. Strayer",
        "Frank R. Strayer, but I cannot be certain.",
        "Frank R. Strayer, not certain",
        "Frank R. Strayer, though uncertain",
        "Unsure, Frank R. Strayer",
        "It seems Frank R. Strayer",
        "He appears to be Frank R. Strayer",
        "PROBABLY Frank R. Strayer",
        "Unknown director.",
        "Item E1 names Frank R. Strayer as director.",
        "E1 lists Frank R. Strayer.",
        "E1 mentions Frank R. Strayer",
        "E1 gives Frank R. Strayer",
        "E1 indicates Frank R. Strayer",
        "In E1, Frank R. Strayer.",
        "Per E1, Frank R. Strayer.",
    ],
)
def test_r5b_hedged_and_meta_answers_are_null_with_why_hedge(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer is None and j.answer_dropped == "hedge", answer


@pytest.mark.parametrize(
    "answer",
    ["Likelihood ratio", "The Unknown Soldier", "Maybe Baby", "Possibility theory", "Perhapsburg"],
)
def test_r5b_valid_answers_stay_valid(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer == answer and j.answer_dropped == "none", answer


def test_r5b_the_patterns_are_one_named_versioned_constant_in_the_policy() -> None:
    assert brief.BRIEF_HEDGE_VERSION == "brief-hedge-v4"
    assert brief.BRIEF_HEDGE_PATTERNS and all(
        isinstance(p, str) for p in brief.BRIEF_HEDGE_PATTERNS
    )
    pol = brief_policy(True, True, repair_min_s=3.0, answer_grace_s=2.0)
    assert pol["hedge_patterns"] == brief.BRIEF_HEDGE_VERSION


# ----------------------------------------------------------------------------- revision 4


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, it could be done in a day.",
        "Yes, sharks may be found in freshwater rivers.",
        "Yes, a cat could be trained to use a toilet.",
        "No, the water was not clear.",
        "Yes; the items show signs of wear.",
        "Yes, it appears to be a hybrid species.",
        "Yes, it could be seen from space.",
        "No, it could not have happened before 1950.",
        "Unknown Woman",
        "Perhaps Love",
        "Uncertain Glory",
        "The Likely Lads",
        "Unknown Pleasures",
        "It Might Be You",
        "Possibly Maybe",
        "Unknown Mortal Orchestra",
        "Na",
        "The Unknown Soldier",
        "Maybe Baby",
        "Likelihood ratio",
        "Yes, the sources of the Nile are in Uganda.",
        "No, he did not know her.",
        "No; she said she didn't know him.",
        "Yes, they could be siblings because they share a father.",
        "Yes – penguins can be found there.",
        "No — honey never spoils.",
        "Zero",
        "No one",
        "Both are American.",
        "Ibn Battuta",
    ],
)
def test_r16_these_stay_answers(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer == answer and j.answer_dropped == "none", answer


@pytest.mark.parametrize(
    "answer",
    [
        "Yes, probably.",
        "Probably Frank R. Strayer.",
        "Unknown director.",
        "unclear who directed it",
        "The sources indicate X.",
        "E1 says X.",
        "Yes, E3 shows new games every year.",
        "Yes, possibly.",
        "No, perhaps not.",
        "Yes, but I am unsure.",
        "It seems Frank R. Strayer",
        "Uncertain who directed it.",
        "Yes, likely.",
        "Frank R. Strayer, cannot be certain",
        "The passages state Frank R. Strayer.",
        "Frank R. Strayer, it may be",
    ],
)
def test_r16_these_are_still_null(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer is None and j.answer_dropped == "hedge", answer


def test_r16_na_is_not_null_like_but_none_is() -> None:
    got = parse_reply('{"answer": "Na", "findings": []}')
    assert got is not None and got.answer == "Na"
    got = parse_reply('{"answer": "None", "findings": []}')
    assert got is not None and got.answer is None


def _stated(src: str, quote: str, answer: str) -> str | None:
    j = _jr(answer, [{"item": "E1", "quote": quote}], src)
    assert len(j.findings) == 1, j.rejected
    return j.basis


def test_r17_dashes_are_boundaries() -> None:
    src = "He was born in Lyon—then a small town—in 1932."
    j = _jr("Lyon", [{"item": "E1", "quote": "He was born in Lyon"}], src)
    assert len(j.findings) == 1 and j.basis == "stated"
    assert (
        _stated(
            "World War II lasted from 1939–1945 in Europe.",
            "World War II lasted from 1939–1945",
            "1945",
        )
        == "stated"
    )
    # a quote with a hyphen still finds an en dash in the source, and an ASCII hyphen still continues a token
    assert (
        _stated("The war ran 1939–1945 in Europe.", "The war ran 1939-1945 in Europe", "1945")
        == "stated"
    )
    assert (
        _stated(
            "It was directed by John Smith-Jones in 1950.",
            "directed by John Smith-Jones",
            "John Smith",
        )
        == "inferred"
    )
    assert _stated("The 1870-71 war began in July.", "The 1870-71 war began", "1870") == "inferred"


def test_r18_a_mixed_number_keeps_its_whole() -> None:
    from pinq_service.prompt_safety import compat_map

    assert compat_map("1½ ½ 2⅓") == "1+1/2 1/2 2+1/3"
    assert (
        _stated("The bag weighs 1½ pounds in total.", "The bag weighs 1+1/2 pounds", "1/2 pounds")
        == "inferred"
    )
    assert (
        _stated("The bag weighs 1½ pounds in total.", "The bag weighs 1+1/2 pounds", "1+1/2 pounds")
        == "stated"
    )


@pytest.mark.parametrize(
    ("src", "quote", "answer"),
    [
        (
            "The farm has an area of 10² square metres.",
            "The farm has an area of 10^2 square metres",
            "10",
        ),
        (
            "The treaty was signed on 12/05/1990 in Bonn.",
            "The treaty was signed on 12/05/1990",
            "12",
        ),
        ("The race was won in 3:45 by Smith.", "The race was won in 3:45 by Smith", "3"),
    ],
)
def test_r19_a_token_continued_by_a_caret_slash_or_colon(src: str, quote: str, answer: str) -> None:
    assert _stated(src, quote, answer) == "inferred"
    assert _stated(src, quote, answer + "!") != "stated"


def test_r21_the_version_and_the_rule_table_digest() -> None:
    assert brief.BRIEF_VERSION == "seek-brief-v2"
    pol = brief_policy(True, True, repair_min_s=3.0, answer_grace_s=2.0)
    assert pol["rule_tables"] == brief.rule_tables_digest() and len(pol["rule_tables"]) == 64  # type: ignore[arg-type]


def test_r21_changing_any_rule_table_changes_the_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    base = brief.rule_tables_digest()
    assert brief.RULE_TABLES  # the named tables: "module:attribute"
    for name in brief.RULE_TABLES:
        mod_name, attr = name.split(":")
        mod = importlib.import_module(mod_name)
        value = getattr(mod, attr)
        if isinstance(value, frozenset):
            changed = value | {"zzchanged"}
        elif isinstance(value, tuple):
            changed = (*value, "zzchanged")
        elif isinstance(value, dict):
            changed = {**value, "zzchanged": "x"}
        else:
            changed = str(value) + "zz"
        monkeypatch.setattr(mod, attr, changed)
        assert brief.rule_tables_digest() != base, name
        monkeypatch.setattr(mod, attr, value)
        assert brief.rule_tables_digest() == base, name


# ----------------------------------------------------------------------- names that are questions


@pytest.mark.parametrize(
    "answer", ["Unclear who.", "Unknown when.", "Uncertain which one.", "Unclear.", "Uncertain"]
)
def test_r16b_these_are_null(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer is None, answer


@pytest.mark.parametrize(
    "answer",
    ["Unknown Woman", "Perhaps Love", "How Green Was My Valley", "Who Framed Roger Rabbit"],
)
def test_r16b_these_titles_stay_answers(answer: str) -> None:
    j = _jr(answer, STRAYER_F, STRAYER)
    assert j.answer == answer and j.answer_dropped == "none", answer


def test_r16b_unclear_and_uncertain_are_null_like() -> None:
    for word in ("unclear", "Uncertain.", "unknown"):
        got = parse_reply('{"answer": "%s", "findings": []}' % word)
        assert got is not None and got.answer is None, word
