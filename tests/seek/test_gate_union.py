"""Gate 3 (scripts/seek/union.py, gate.py --corpus union): one BM25 index over the union of a
suite's per-task pools, with the research EvidenceUnits passed through unchanged.

What is pinned: every pool unit is in the index exactly once (as a member of exactly one
deduplicated group); duplicates never fill a result twice; a task gets ITS OWN copy of a
duplicated paragraph (so gold, keyed by the task's own uid, still matches); a task's gold
units are retrievable; the corpus mode and the union's content are run identity; the gate
runs end to end in union mode for both qd and plain_rag, and `pi score` matches the runs to
gold in a separate process.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from scripts.seek import gate, union
from tests.seek.test_driver import STOP, ask
from tests.seek.test_gate_smoke import Factory, plan_for, run_dirs, settings

from pinq.ids import evidence_uid
from pinq.types import EvidenceUnit

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    from pi_eval.build.synth_build import build  # test-side only: the gate never imports it

    root = tmp_path_factory.mktemp("gate3")
    corpus, _gold, _ = build(n_tasks=12, n_facets=2, depth=2, seed=11, root=root)
    return root, corpus.parent


def _u(task: str, idx: int, title: str, text: str) -> EvidenceUnit:
    return EvidenceUnit.make(
        corpus_id="c", doc_id=f"{task}:{idx}", span=f"0:{len(text)}", title=title, text=text
    )


@dataclass
class PoolSuite:
    """A three-task pool suite: t1 and t2 share one paragraph (t2's copy differs in case and
    whitespace only); t3 shares nothing."""

    suite_id: str = "toy"
    corpus_id: str = "c"
    corpus_hash: str = "h"

    def __post_init__(self) -> None:
        self.pools = {
            "t1": (
                _u("t1", 0, "Ada Lovelace", "Ada Lovelace wrote the first program in 1843."),
                _u("t1", 1, "Analytical Engine", "Babbage designed the analytical engine."),
            ),
            "t2": (
                _u("t2", 0, "Turing", "Alan Turing proposed the imitation game."),
                _u("t2", 1, "ada lovelace", "Ada  Lovelace wrote the FIRST program in 1843."),
            ),
            "t3": (_u("t3", 0, "Hopper", "Grace Hopper built the first compiler."),),
        }

    def task_ids(self) -> tuple[str, ...]:
        return tuple(self.pools)

    def units(self, tid: str) -> tuple[EvidenceUnit, ...]:
        return self.pools[tid]


def test_every_pool_unit_is_in_the_index_exactly_once() -> None:
    suite = PoolSuite()
    idx = union.UnionIndex.build(suite, suite.task_ids())
    members = [u.uid for g in idx.groups for u in g]
    every = [u.uid for t in suite.task_ids() for u in suite.units(t)]
    assert Counter(members) == Counter(every) and len(members) == len(set(members)) == 5
    assert (idx.n_units, idx.n_distinct, idx.n_tasks) == (5, 4, 3)
    # the duplicate pair is one group, its canonical member the first occurrence (task order)
    (pair,) = [g for g in idx.groups if len(g) == 2]
    assert [u.doc_id for u in pair] == ["t1:0", "t2:1"]


def test_a_task_gets_its_own_copy_and_a_duplicate_never_fills_two_slots() -> None:
    suite = PoolSuite()
    idx = union.UnionIndex.build(suite, suite.task_ids())
    q = "Who wrote the first program in 1843?"
    by_task = {t: idx.for_task(t).search(q, 4) for t in suite.task_ids()}
    assert by_task["t1"][0].doc_id == "t1:0"
    assert by_task["t2"][0].doc_id == "t2:1"  # t2's own uid, so t2's gold matches
    assert by_task["t3"][0].doc_id == "t1:0"  # neither: the canonical copy
    for hits in by_task.values():
        texts = [union.norm(h.text) for h in hits]
        assert len(texts) == len(set(texts))  # no paragraph twice
        assert all(h.score > 0 for h in hits)
    # the copy handed back is the task's research unit itself (uid, span, title, text), only
    # the score set, as BM25Retriever does
    own = by_task["t2"][0]
    src = suite.units("t2")[1]
    assert (own.uid, own.span, own.title, own.text) == (src.uid, src.span, src.title, src.text)
    # a foreign task's paragraph is retrievable: the index is the union, not the task's pool
    assert idx.for_task("t3").search("imitation game", 2)[0].doc_id == "t2:0"


def test_a_pool_holding_a_paragraph_twice_gets_its_first_copy() -> None:
    suite = PoolSuite()
    suite.pools = {
        "t1": (_u("t1", 0, "X", "alpha beta"), _u("t1", 1, "x", "Alpha  beta")),
        "t2": (_u("t2", 0, "Y", "gamma"),),
    }
    idx = union.UnionIndex.build(suite, suite.task_ids())
    assert idx.n_distinct == 2 and idx.n_units == 3
    assert [h.doc_id for h in idx.for_task("t1").search("alpha", 2)] == ["t1:0"]


def test_the_ranking_is_the_bm25_ranking_over_distinct_paragraphs() -> None:
    from pinq_adapters.retrieval.bm25 import BM25Retriever

    suite = PoolSuite()
    idx = union.UnionIndex.build(suite, suite.task_ids())
    canon = [g[0] for g in idx.groups]
    ref = BM25Retriever(canon, corpus_id="c", corpus_hash="h")
    for q in ("first program", "engine", "compiler first", "nothing matches zzz"):
        want = [(u.doc_id, u.score) for u in ref.search(q, 3)]
        got = [(u.doc_id, u.score) for u in idx.for_task("t3").search(q, 3)]
        assert got == want


def test_the_union_searches_with_the_postings_index() -> None:
    """The full-scan BM25Retriever held the GIL for ~1.5 s per frames query, so Seek's 8 s
    corpus calls timed out under concurrency. The postings index ranks
    identically (tests/seek/test_bm25_postings.py) at a few ms per query."""
    from pinq_service.bm25 import BM25PostingsRetriever

    suite = PoolSuite()
    idx = union.UnionIndex.build(suite, suite.task_ids())
    assert isinstance(idx._bm25, BM25PostingsRetriever)


def test_the_union_sha_is_its_content_and_a_task_outside_it_is_refused() -> None:
    suite = PoolSuite()
    a = union.UnionIndex.build(suite, suite.task_ids())
    assert a.sha == union.UnionIndex.build(suite, ("t3", "t2", "t1")).sha  # order-free
    b = union.UnionIndex.build(suite, ("t1", "t2"))
    assert a.sha != b.sha
    with pytest.raises(KeyError):
        b.for_task("t3")
    with pytest.raises(ValueError, match="twice"):
        union.UnionIndex.build(suite, ("t1", "t1"))


# ----------------------------------------------------------------- through the gate


def test_union_plan_builds_one_index_over_the_split_s_pools(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    from pi_run.cli import _select_task_ids

    plan, suite = plan_for(synth, tmp_path, n_tasks=1, seeds=(0,), corpus_mode="union")
    split_tasks = _select_task_ids(suite, "synth", n=10**9, split="test", offset=0)
    assert len(split_tasks) > 1 and plan.union is not None
    assert plan.union.n_tasks == len(split_tasks)
    assert plan.union.n_units == sum(len(suite.units(t)) for t in split_tasks)
    d = plan.describe()
    assert d["corpus"] == "union" and d["union"]["sha"] == plan.union.sha
    assert d["union"]["units"] == plan.union.n_units
    task_plan, _ = plan_for(synth, tmp_path, n_tasks=1, seeds=(0,))
    assert task_plan.union is None and task_plan.describe()["corpus"] == "task"
    with pytest.raises(gate.GateError, match="corpus"):
        plan_for(synth, tmp_path, corpus_mode="global")


def test_a_task_s_gold_units_are_retrievable_from_the_union(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """Synth gold is one unit per (facet, step), uid evidence_uid(synth_v1, "t:f:d", span).
    Each is found in the union by its record token, under the task's own uid."""
    plan, suite = plan_for(synth, tmp_path, n_tasks=3, seeds=(0,), corpus_mode="union")
    assert plan.union is not None
    for task in plan.task_ids:
        r = gate.retriever_for(plan, suite, task)
        for u in suite.units(task):
            if ":dist:" in u.doc_id:
                continue
            token = u.title.split()[-1]
            hits = r.search(f"What does record {token} say?", 5)
            assert hits and hits[0].uid == u.uid
            assert u.uid == evidence_uid("synth_v1", u.doc_id, u.span)
    # and another task's records too: the task searches the union, not its own pool
    a, b = plan.task_ids[:2]
    foreign = next(u for u in suite.units(b) if ":dist:" not in u.doc_id)
    hits = gate.retriever_for(plan, suite, a).search(f"record {foreign.title.split()[-1]}", 1)
    assert [h.uid for h in hits] == [foreign.uid]


def test_a_qd_unit_searches_the_union(synth: tuple[Path, Path], tmp_path: Path) -> None:
    """The Questioner asks for a record of ANOTHER task: only the union can return it."""
    out = tmp_path / "runs"
    plan, suite = plan_for(synth, out, n_tasks=2, seeds=(0,), corpus_mode="union")
    a, b = plan.task_ids
    foreign = next(u for u in suite.units(b) if ":dist:" not in u.doc_id)

    class AskForeign(Factory):
        def __call__(self, ledger: Any) -> Any:
            llm = super().__call__(ledger)
            asked: list[str] = []

            def inquirer(prompt: str) -> str:
                if asked:
                    return STOP
                asked.append("x")
                return ask(f"What does record {foreign.title.split()[-1]} say?")

            llm.script["inquirer"] = inquirer
            return llm

    gate.run_gate(plan, suite, settings=settings(), llm_factory=AskForeign(), allow_dirty=True)
    by_task = {
        json.loads((d / "manifest.json").read_text())["task_id"]: [
            json.loads(x)["uid"] for x in (d / "evidence.jsonl").read_text().splitlines()
        ]
        for d in run_dirs(out)
    }
    assert foreign.uid in by_task[a]


def test_a_plain_rag_unit_retrieves_its_question_from_the_union(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "runs"
    plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), corpus_mode="union", mode="plain_rag")
    gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    (task,) = plan.task_ids
    (d,) = run_dirs(out)
    (turn, *_) = [json.loads(x) for x in (d / "turns.jsonl").read_text().splitlines()]
    union_ = plan.union
    assert union_ is not None
    want = [u.uid for u in union_.for_task(task).search(suite.view(task).question, plan.k)]
    own = {u.uid for u in suite.units(task)}
    # the union's ranking, foreign units included
    assert turn["retrieved_uids"] == want and set(want) - own


@pytest.mark.parametrize("mode", ["qd", "plain_rag"])
def test_the_gate_runs_in_union_mode_with_research_uids(
    synth: tuple[Path, Path], tmp_path: Path, mode: str
) -> None:
    out = tmp_path / "runs"
    plan, suite = plan_for(
        synth, out, n_tasks=2, seeds=(0,), corpus_mode="union", mode=mode, instructions="generic"
    )
    summary = gate.run_gate(
        plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True
    )
    assert summary["by_status"] == {"ok": 2}
    assert summary["plan"]["corpus"] == "union"
    every = {u.uid: u for t in plan.union.tasks for u in suite.units(t)}  # type: ignore[union-attr]
    for d in run_dirs(out):
        pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
        assert pins["seek_corpus"] == "union" and pins["seek_union_sha"] == plan.union.sha  # type: ignore[union-attr]
        rows = [json.loads(x) for x in (d / "evidence.jsonl").read_text().splitlines()]
        assert rows
        for r in rows:
            u = every[r["uid"]]  # a research unit of some pool, its uid unchanged
            assert (r["corpus_id"], r["doc_id"], r["span"]) == (u.corpus_id, u.doc_id, u.span)


def test_the_corpus_mode_is_run_identity(synth: tuple[Path, Path], tmp_path: Path) -> None:
    out = tmp_path / "runs"
    for mode in ("task", "union"):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), corpus_mode=mode)
        gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    dirs = run_dirs(out)
    assert len(dirs) == 2  # never resumed across modes
    pins = [json.loads((d / "manifest.json").read_text())["upstream_pins"] for d in dirs]
    assert sorted(p["seek_corpus"] for p in pins) == ["task", "union"]
    assert len({p["seek_gate_config_sha"] for p in pins}) == 2


def test_the_cli_takes_corpus_union_and_the_corpus_dir(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    argv = ["--suite", "synth", "--n-tasks", "2", "--seeds", "0", "--out", str(tmp_path / "o")]
    argv += ["--corpus-dir", str(corpus), "--root", str(root), "--dry-run"]
    assert gate.main([*argv, "--corpus", "union"], llm_factory=lambda ledger: None) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["corpus"] == "union" and plan["union"]["units"] > 0
    assert gate.main(argv, llm_factory=lambda ledger: None) == 0
    assert json.loads(capsys.readouterr().out)["corpus"] == "task"


def test_pi_score_matches_union_runs_to_gold_in_a_separate_process(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    import duckdb

    root, _ = synth
    out, parquet = tmp_path / "runs", tmp_path / "parquet"
    plan, suite = plan_for(synth, out, n_tasks=2, seeds=(0,), corpus_mode="union")
    gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    env = {k: v for k, v in os.environ.items() if k != "PI_GOLD_ROOT"}
    env["PYTHONPATH"] = str(REPO / "src")
    base = [sys.executable, "-m", "pi_run.cli"]
    for args in (
        ["compact", "--root", str(root), "--runs-root", str(out), "--out", str(parquet)],
        [
            "score",
            "--root",
            str(root),
            "--parquet",
            str(parquet),
            "--runs-root",
            str(out),
            "--gold-root",
            str(root / "data" / "gold"),
            "--corpora-root",
            str(root / "data" / "corpora"),
            "--allow-no-judge",
        ],
    ):
        done = subprocess.run([*base, *args], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
    rows: dict[str, Any] = dict(
        duckdb.sql(
            f"SELECT metric_name, avg(value) FROM '{parquet / 'scores.parquet'}' "
            "WHERE metric_name IN ('evidence_coverage') GROUP BY 1"
        ).fetchall()
    )
    assert rows["evidence_coverage"] > 0
