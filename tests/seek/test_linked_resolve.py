"""`linked`: grouping references into targets, their rank, the exact-match resolution rule and
the quote (docs/SEEK_LINKED.md, "Resolution: exact, or not at all" and "Rank").

Pure functions over evidence units: no source, no clock, no model.
"""

from __future__ import annotations

import hashlib

import pytest

from pinq.types import Evidence, EvidenceUnit
from pinq_service import linked as lk


def unit(
    text: str, doc: str = "d1", title: str = "", corpus: str = "wiki/search", salt: str = ""
) -> EvidenceUnit:
    digest = hashlib.sha256((text + salt).encode()).hexdigest()[:12]
    return EvidenceUnit.make(
        corpus_id=corpus, doc_id=doc, span=f"0:{len(text)}@{digest}", title=title, text=text
    )


def targets(*units: EvidenceUnit) -> list[lk.Target]:
    return lk.group_targets(lk.extract(list(units)).cues)


def target(text: str = "see Export Control Procedure.") -> lk.Target:
    (t,) = targets(unit(text))
    return t


# ------------------------------------------------------------------------------ normal form


def test_the_normal_form_is_nfkc_casefold_and_one_space() -> None:
    assert lk.normal_form("  “Export   Control\tProcedure”. ") == "export control procedure"
    assert lk.normal_form("ＰＯＬ－１０４") == "pol-104"  # full-width
    assert lk.normal_form("Straße") == lk.normal_form("STRASSE") == "strasse"
    assert lk.normal_form("Règlement   Général") == "règlement général"
    assert lk.normal_form("Café") == lk.normal_form("Café")  # composed or not


# ----------------------------------------------------------------------- targets and their rank


def test_one_designator_named_twice_is_one_target_with_its_strongest_cue_first() -> None:
    a = unit("See Export Control Procedure for more.", doc="a")
    b = unit("Pay is subject to the conditions in EXPORT CONTROL PROCEDURE.", doc="b")
    (t,) = targets(a, b)
    assert [c.strength for c in t.cues] == [3, 1]
    assert t.cues[0].doc_id == "b" and t.cues[1].doc_id == "a"
    assert t.text == "EXPORT CONTROL PROCEDURE"  # the strongest cue's own spelling


def test_rank_is_strength_then_position_and_nothing_else() -> None:
    texts = [
        "See Alpha Report here. Described in Beta Report here. Pursuant to Gamma Report here.",
        "Subject to Delta Report here. See Epsilon Report here.",
    ]
    units = [unit(t, doc=f"d{i}") for i, t in enumerate(texts)]
    ranked = targets(*units)
    canonical = [u.uid for u in Evidence.of(units).units]
    pos = {u.uid: (canonical.index(u.uid), u.text) for u in units}

    def where(name: str) -> tuple[int, int]:
        for u in units:
            if name in u.text:
                return pos[u.uid][0], u.text.index(name)
        raise AssertionError(name)

    names = [t.text.split()[0] for t in ranked]
    assert set(names) == {"Alpha", "Beta", "Gamma", "Delta", "Epsilon"}
    strength = {"Delta": 3, "Gamma": 2, "Alpha": 1, "Beta": 1, "Epsilon": 1}
    expected = sorted(names, key=lambda n: (-strength[n], where(n)))
    assert names == expected
    assert [t.cues[0].strength for t in ranked] == sorted(
        (strength[n] for n in names), reverse=True
    )


def test_a_target_is_ranked_before_any_lookup_and_resolution_plays_no_part() -> None:
    # `group_targets` takes cues alone: nothing about a source can enter the order
    import inspect

    assert list(inspect.signature(lk.group_targets).parameters) == ["cues"]


# --------------------------------------------------------------------- the exact-match rule


def match(t: lk.Target, pool: list[EvidenceUnit], read: list[EvidenceUnit] = ()) -> lk.Match:  # type: ignore[assignment]
    return lk.match_target(t, pool, frozenset(u.uid for u in read))


def test_a_title_matches_exactly_up_to_case_width_and_whitespace() -> None:
    t = target()
    for title in (
        "Export Control Procedure",
        "EXPORT  CONTROL  PROCEDURE",
        "export control procedure",
    ):
        m = match(t, [unit("Licence text.", doc="e1", title=title)])
        assert (m.status, m.key) == ("found", ("wiki/search", "e1"))


@pytest.mark.parametrize(
    "title",
    [
        "Export Control Procedure Annex",  # contains the designator
        "Export Control",  # contained in it
        "Export Control Procedures",  # one letter off
        "Export Controll Procedure",
        "The Export Control Procedure",  # an article
        "",
    ],
)
def test_nothing_but_equality_matches(title: str) -> None:
    m = match(target(), [unit("Licence text.", doc="e1", title=title)])
    assert m.status == "not_found" and m.unit is None and m.key is None


def test_the_document_id_is_tried_before_the_title() -> None:
    t = target("refer to POL-104 for details")
    by_id = unit("Id text.", doc="pol-104", title="Retention Rules")
    by_title = unit("Title text.", doc="x-9", title="POL-104")
    m = match(t, [by_title, by_id])
    assert (m.status, m.key) == ("found", ("wiki/search", "pol-104"))
    assert match(t, [by_title]).key == ("wiki/search", "x-9")  # no id match: the title
    assert match(t, [unit("t", doc="POL-1040")]).status == "not_found"  # an id is not a prefix


def test_two_documents_with_one_title_are_ambiguous_and_none_is_chosen() -> None:
    t = target()
    pool = [
        unit("Text one.", doc="exp-2", title="Export Control Procedure"),
        unit("Text two.", doc="exp-1", title="Export Control Procedure"),
    ]
    m = match(t, pool)
    assert m.status == "ambiguous" and m.unit is None and m.key is None
    assert m.candidates == ("exp-1", "exp-2")  # sorted: the order the lookup returned is not used


def test_one_id_in_two_corpora_is_ambiguous_too() -> None:
    t = target("see POL-104 now")
    pool = [
        unit("a", doc="POL-104", corpus="a/search"),
        unit("b", doc="POL-104", corpus="b/search"),
    ]
    assert match(t, pool).status == "ambiguous"


def test_the_windows_of_one_document_are_not_an_ambiguity() -> None:
    t = target()
    w1 = unit("Window one.", doc="e1", title="Export Control Procedure")
    w2 = unit("Window two.", doc="e1", title="Export Control Procedure")
    m = match(t, [w1, w2])
    assert (m.status, m.unit) == ("found", w1)


def test_the_first_window_the_run_has_not_read_is_the_one_quoted() -> None:
    t = target()
    w1 = unit("Window one.", doc="e1", title="Export Control Procedure")
    w2 = unit("Window two.", doc="e1", title="Export Control Procedure")
    m = match(t, [w1, w2], read=[w1])
    assert (m.status, m.unit) == ("found", w2)


def test_a_document_the_run_read_whole_is_already_read_and_nothing_is_repeated() -> None:
    t = target()
    w1 = unit("Window one.", doc="e1", title="Export Control Procedure")
    w2 = unit("Window two.", doc="e1", title="Export Control Procedure")
    m = match(t, [w1, w2], read=[w2, w1])
    assert m.status == "already_read" and m.key == ("wiki/search", "e1")
    assert m.unit == w1  # the evidence unit it names: the first in the pool's order


def test_a_document_only_the_evidence_holds_still_matches() -> None:
    """The pool is the lookup's results and the run's own evidence."""
    t = target()
    held = unit("Held.", doc="e1", title="Export Control Procedure")
    m = lk.match_target(t, [*[], held], frozenset({held.uid}))
    assert m.status == "already_read"


def test_a_capital_the_tries_its_form_with_it_first() -> None:
    t = target("see The Export Control Procedure.")
    with_the = unit("a", doc="a", title="The Export Control Procedure")
    without = unit("b", doc="b", title="Export Control Procedure")
    assert match(t, [without, with_the]).key == ("wiki/search", "a")  # not ambiguous: form 1 wins
    assert match(t, [without]).key == ("wiki/search", "b")  # form 2


def test_a_non_ascii_title_matches_exactly() -> None:
    t = target("see “Règlement Général”")
    assert match(t, [unit("x", doc="r1", title="RÈGLEMENT GÉNÉRAL")]).status == "found"
    assert match(t, [unit("x", doc="r1", title="Reglement General")]).status == "not_found"
    cjk = target("see 「個人情報保護方針」")
    assert match(cjk, [unit("x", doc="j1", title="個人情報保護方針")]).status == "found"


# --------------------------------------------------------------------------------- the quote


def test_a_quote_is_a_prefix_of_the_unit_cut_at_a_word() -> None:
    text = "alpha beta gamma delta epsilon"
    assert lk.quote_of(text, 100) == (text, False)
    assert lk.quote_of(text, len(text)) == (text, False)
    assert lk.quote_of(text, 12) == ("alpha beta", True)
    assert lk.quote_of(text, 10) == ("alpha beta", True)
    assert lk.quote_of("abcdefghij", 4) == ("abcd", True)  # one long word: a hard cut
    assert lk.quote_of("Règlement Général de la Société", 20) == ("Règlement Général de", True)


@pytest.mark.parametrize("limit", [1, 7, 33, 80, 600])
def test_a_quote_never_exceeds_its_limit_and_is_always_verbatim(limit: int) -> None:
    text = " ".join(f"word{i}" for i in range(200))
    q, cut = lk.quote_of(text, limit)
    assert len(q) <= limit and text.startswith(q) and cut is (len(q) < len(text))
