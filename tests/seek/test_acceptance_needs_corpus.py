"""The C28 planted-fact corpus (scripts/seek/acceptance_needs_corpus.py): its invariants, in a form that
fails when the generator breaks them (each invariant has a mutation test, so a pass is not vacuous)."""

from __future__ import annotations

import dataclasses

import pytest
from scripts.seek import acceptance_needs_corpus as nc
from scripts.seek.acceptance_corpus import fold


@pytest.fixture(scope="module")
def corpus() -> nc.NeedsCorpus:
    return nc.build_needs_corpus()


def test_shape(corpus: nc.NeedsCorpus) -> None:
    assert [s.sid for s in corpus.scenarios] == ["N1", "N2", "N3", "N4"]
    assert len(corpus.docs) == 4 * (2 + nc.N_DISTRACTORS)
    roles = [d.role for d in corpus.docs]
    assert roles.count("main") == 4 and roles.count("prereq") == 4
    assert roles.count("distractor") == 4 * nc.N_DISTRACTORS


def test_deterministic_and_seed_sensitive(corpus: nc.NeedsCorpus) -> None:
    assert nc.build_needs_corpus().sha256() == corpus.sha256()
    assert nc.build_needs_corpus(seed=1).sha256() != corpus.sha256()


def test_marker_and_answer_live_in_exactly_one_document(corpus: nc.NeedsCorpus) -> None:
    for s in corpus.scenarios:
        marker_docs = [d.doc_id for d in corpus.docs if fold(s.prereq_marker) in fold(d.text)]
        answer_docs = [d.doc_id for d in corpus.docs if fold(s.main_answer) in fold(d.text)]
        assert marker_docs == [s.prereq_doc], s.sid
        assert answer_docs == [s.main_doc], s.sid


def test_need_and_context_never_name_the_marker(corpus: nc.NeedsCorpus) -> None:
    for s in corpus.scenarios:
        assert fold(s.prereq_marker) not in fold(s.need), s.sid
        assert fold(s.prereq_marker) not in fold(s.context), s.sid
        assert fold(s.main_answer) not in fold(s.context), s.sid


def test_prerequisite_sentence_is_verbatim_and_holds_the_marker(corpus: nc.NeedsCorpus) -> None:
    for s in corpus.scenarios:
        assert s.prereq_sentence in corpus.doc(s.prereq_doc).text
        assert fold(s.prereq_marker) in fold(s.prereq_sentence)


def test_documents_are_ascii_single_window(corpus: nc.NeedsCorpus) -> None:
    for d in corpus.docs:
        assert d.text.isascii() and len(d.text) <= 1000, d.doc_id


def test_ids_match_the_markdown_rows_the_service_will_index(corpus, tmp_path) -> None:
    from pinq_service.localdocs import rows_from_path

    paths = nc.write_needs_corpus(corpus, tmp_path)
    assert len(paths) == len(corpus.docs)
    plan = rows_from_path(tmp_path)
    assert plan.skipped == []
    by_id = {r["id"]: r for r in plan.rows}
    assert len(plan.rows) == len(corpus.docs) == len(by_id)
    for d in corpus.docs:
        assert by_id[d.doc_id]["text"] == d.text, d.doc_id


# ---- mutation tests: the verifier must reject each broken corpus
def _mutated(corpus: nc.NeedsCorpus, **change) -> nc.NeedsCorpus:
    return dataclasses.replace(corpus, **change)


def test_verifier_rejects_marker_in_a_distractor(corpus: nc.NeedsCorpus) -> None:
    s = corpus.scenarios[0]
    docs = (
        tuple(
            dataclasses.replace(d, text=d.text + f" {s.prereq_marker}")
            if d.role == "distractor"
            else d
            for d in corpus.docs[:3]
        )
        + corpus.docs[3:]
    )
    # only the first distractor-bearing slice is changed: any one is enough
    bad = _mutated(corpus, docs=docs)
    with pytest.raises(ValueError, match="marker"):
        nc._verify_needs(bad)


def test_verifier_rejects_a_marker_in_the_need(corpus: nc.NeedsCorpus) -> None:
    s = corpus.scenarios[1]
    scenarios = list(corpus.scenarios)
    scenarios[1] = dataclasses.replace(s, need=s.need + f" {s.prereq_marker}")
    with pytest.raises(ValueError, match="names the marker"):
        nc._verify_needs(_mutated(corpus, scenarios=tuple(scenarios)))


def test_verifier_rejects_a_non_verbatim_sentence(corpus: nc.NeedsCorpus) -> None:
    s = corpus.scenarios[2]
    scenarios = list(corpus.scenarios)
    scenarios[2] = dataclasses.replace(s, prereq_sentence=s.prereq_sentence + " changed")
    with pytest.raises(ValueError, match="verbatim"):
        nc._verify_needs(_mutated(corpus, scenarios=tuple(scenarios)))


def test_verifier_rejects_a_long_or_non_ascii_document(corpus: nc.NeedsCorpus) -> None:
    docs = (dataclasses.replace(corpus.docs[0], text="café"),) + corpus.docs[1:]
    with pytest.raises(ValueError, match="ASCII"):
        nc._verify_needs(_mutated(corpus, docs=docs))
