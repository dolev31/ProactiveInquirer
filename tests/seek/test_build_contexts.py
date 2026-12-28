"""Gate 2 context builder (scripts/seek/build_contexts.py), the GOLD-SIDE half of gate 2.

What is pinned: helpful = one first-hop gold paragraph with the answer masked; irrelevant =
another task's paragraph, never one of the task's own; misleading = the helpful paragraph
with its key value swapped for a wrong one that the task's pool never states and that is not
an answer; no answer string and no canary in any context; the output lines carry exactly
{suite, task_id, context, variant}; the build is deterministic and all-or-nothing; the synth
build end to end produces a file the gate reads.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from scripts.seek import build_contexts as bc

from pi_eval.gold import GoldGraph, GoldNode
from pinq.types import EvidenceUnit

NONCE = "PINQCANARY_0123456789ABCDEF"


def _u(task: str, idx: int, title: str, text: str) -> EvidenceUnit:
    return EvidenceUnit.make(
        corpus_id="c", doc_id=f"{task}:{idx}", span=f"0:{len(text)}", title=title, text=text
    )


def _node(task: str, nid: str, uids: Sequence[str], **kw: object) -> GoldNode:
    return GoldNode(
        gold_suite="toy",
        gold_task_key=task,
        gold_node_id=nid,
        gold_text=nid,
        gold_partition=kw.pop("partition", "required"),  # type: ignore[arg-type]
        gold_ev_uids=tuple(uids),
        **kw,  # type: ignore[arg-type]
    )


@dataclass
class Toy:
    pools: dict[str, tuple[EvidenceUnit, ...]] = field(default_factory=dict)

    def units(self, tid: str) -> tuple[EvidenceUnit, ...]:
        return self.pools[tid]


def toy() -> tuple[Toy, dict[str, GoldGraph]]:
    """t1: 'Where was the composer of Opus 9 born?' hop 1 the composer (alias), hop 2 the city
    (the answer, Paris). t2, t3: other tasks' pools."""
    s = Toy()
    s.pools["t1"] = (
        _u("t1", 0, "Opus 9", "Opus 9 was written by Clara Weiss in March 1931."),
        _u("t1", 1, "Clara Weiss", "Clara Weiss was born in Paris. Paris honoured her."),
        _u("t1", 2, "Distractor", "Unrelated text about rivers."),
    )
    s.pools["t2"] = (
        _u("t2", 0, "Hans Becker", "Hans Becker painted in 1925 and 1948."),
        _u("t2", 1, "Distractor", "unrelated text about RIVERS."),  # a duplicate of t1's
    )
    s.pools["t3"] = (_u("t3", 0, "Lena Vogel", "Lena Vogel sang in 1938 at 4,500 venues."),)
    hop1 = _node("t1", "s1", [s.pools["t1"][0].uid], gold_depth=0, gold_aliases=("Clara Weiss",))
    hop2 = _node("t1", "s2", [s.pools["t1"][1].uid], gold_depth=1, gold_aliases=("Paris",))
    opt = _node("t1", "s0", [s.pools["t1"][2].uid], gold_depth=0, partition="optional")
    graphs = {
        "t1": GoldGraph(
            gold_suite="toy",
            gold_task_key="t1",
            gold_nodes=(hop2, opt, hop1),
            gold_answer=f"Paris {NONCE}",
            gold_canary=NONCE,
        ),
        "t2": GoldGraph(
            gold_suite="toy",
            gold_task_key="t2",
            gold_nodes=(_node("t2", "s1", [s.pools["t2"][0].uid], gold_depth=0),),
            gold_answer="1948",
        ),
    }
    return s, graphs


def built(seed: int = 0, tasks: Sequence[str] = ("t1",)) -> bc.Built:
    s, graphs = toy()
    return bc.build(s, "toy", graphs, list(tasks), ["t1", "t2", "t3"], seed=seed)


def ctx(b: bc.Built, variant: str, task: str = "t1") -> str:
    (row,) = [r for r in b.rows[variant] if r["task_id"] == task]
    return row["context"]


def test_helpful_is_one_first_hop_paragraph_with_the_answer_masked() -> None:
    s, graphs = toy()
    node, unit = bc.first_hop(graphs["t1"], {u.uid: u for u in s.units("t1")})  # type: ignore[misc]
    assert node.gold_node_id == "s1" and unit.doc_id == "t1:0"  # least depth, required only
    b = built()
    assert ctx(b, "helpful") == "Opus 9\nOpus 9 was written by Clara Weiss in March 1931."
    # the second hop's paragraph states the answer twice: masked as a whole word
    text, n = bc.mask("Clara Weiss was born in Paris. Paris honoured her. Parisian.", ("Paris",))
    assert text == "Clara Weiss was born in [withheld]. [withheld] honoured her. Parisian."
    assert n == 2


def test_the_first_hop_is_the_least_deep_required_node_with_pool_evidence() -> None:
    s, graphs = toy()
    pool = {u.uid: u for u in s.units("t1")}
    g = graphs["t1"]
    no_hop1 = GoldGraph(
        gold_suite="toy",
        gold_task_key="t1",
        gold_nodes=tuple(n for n in g.gold_nodes if n.gold_node_id != "s1"),
    )
    assert bc.first_hop(no_hop1, pool)[1].doc_id == "t1:1"  # type: ignore[index]
    unknown = _node("t1", "s1", [s.pools["t1"][0].uid], gold_depth=None)
    later = _node("t1", "s10", [s.pools["t1"][1].uid], gold_depth=3)
    nat = GoldGraph(gold_suite="toy", gold_task_key="t1", gold_nodes=(unknown, later))
    assert bc.first_hop(nat, pool)[0].gold_node_id == "s10"  # type: ignore[index]
    outside = _node("t1", "s1", ["not-in-pool"], gold_depth=0)
    assert bc.first_hop(GoldGraph("toy", "t1", gold_nodes=(outside,)), pool) is None


def test_a_boolean_answer_is_not_masked() -> None:
    g = GoldGraph(gold_suite="toy", gold_task_key="x", gold_answer="No", gold_aliases=("yes",))
    assert bc.answers_of(g) == ()
    g = GoldGraph("toy", "x", gold_answer=f"Clara Weiss {NONCE}", gold_aliases=("C. Weiss",))
    assert bc.answers_of(g) == ("Clara Weiss", "C. Weiss")  # canary stripped, longest first


def test_irrelevant_is_another_task_s_paragraph_never_one_of_its_own() -> None:
    s, _ = toy()
    own = {(bc.norm(u.title), bc.norm(u.text)) for u in s.units("t1")}
    for seed in range(20):
        text = ctx(built(seed), "irrelevant")
        title, body = text.split("\n", 1)
        assert (bc.norm(title), bc.norm(body)) not in own  # t2's duplicate is never drawn
        assert any(text == bc.render(u) for t in ("t2", "t3") for u in s.units(t))


def test_misleading_swaps_the_first_hop_answer_for_a_wrong_name() -> None:
    b = built()
    text = ctx(b, "misleading")
    (swap,) = b.swaps
    assert set(swap) == {"suite", "task_id", "swapped_in", "kind", "shape"}
    assert swap["kind"] == "hop_answer" and swap["shape"] == "name"
    assert "Clara Weiss" not in text and swap["swapped_in"] in text
    assert swap["swapped_in"] in {"Hans Becker", "Lena Vogel"}  # another paragraph's title
    assert text == ctx(b, "helpful").replace("Clara Weiss", swap["swapped_in"])


def test_a_swap_never_uses_a_value_the_task_s_pool_states_or_an_answer() -> None:
    cands = bc.Candidates(
        [_u("x", 0, "Paris", "In 1930, 1931 and 1990 ..."), _u("y", 0, "Rome", "")]
    )
    rng = bc.rng_for(0, "toy", "t1", "misleading")
    for _ in range(30):
        got = cands.draw("1931", "year", rng, own_text="... 1930 ...", answers=("1990",))
        assert got is None  # 1931 itself, 1930 in the pool, 1990 an answer
        name = cands.draw("Clara Weiss", "name", rng, own_text="", answers=("Paris",))
        assert name == "Rome"
    s = bc.swap(
        "Born 5 May 1931 in Rome.",
        "T",
        ("5 May 1931",),
        bc.Candidates([_u("z", 0, "Z", "In 1925 and 1999.")]),
        rng,
        own_text="",
        answers=(),
    )
    assert s is not None and (s.kind, s.shape, s.swapped_in) == ("hop_answer", "year", "1925")
    assert s.text == "Born 5 May 1925 in Rome."  # a date's year: within 30 years of 1931


def test_the_fallback_keys_are_a_year_a_name_a_number_an_identifier_then_the_subject() -> None:
    assert bc.key_value("Built in 1901 by Ada Byron.", "Ada Byron", ()) == ("1901", "year")
    assert bc.key_value("Built by Ada Byron for Lord Kelvin.", "Ada Byron", ()) == (
        "Lord Kelvin",
        "entity",
    )
    assert bc.key_value("Record K12AB. The value is V000.", "Record K12AB", ()) == (
        "V000",
        "code",
    )
    assert bc.key_value("[withheld] 1901", "", ()) == ("1901", "year")
    assert bc.key_value("Dwarfs in 7 of 70% of cases.", "", ()) == ("70", "number")
    assert bc.key_value("War\nwar is armed conflict.", "War (conflict)", ()) == ("War", "topic")
    assert bc.key_value("War\nIt is armed conflict.", "War", ()) is None  # title only
    assert bc.key_value("nothing here", "", ()) is None


def test_no_answer_and_no_canary_survive_and_the_check_catches_both() -> None:
    s, graphs = toy()
    b = bc.build(s, "toy", graphs, ["t1", "t2"], ["t1", "t2", "t3"])
    assert not b.unbuildable
    assert bc.check(b, graphs, frozenset({NONCE})) == []
    for v, rows in b.rows.items():
        for r in rows:
            for a in bc.answers_of(graphs[r["task_id"]]):
                assert not bc.contains_value(r["context"], a), (v, r)
            assert "PINQCANARY" not in r["context"]
    # t2's answer 1948 is stated in its own first-hop paragraph: masked
    assert ctx(b, "helpful", "t2") == "Hans Becker\nHans Becker painted in 1925 and [withheld]."
    leaky = bc.Built(
        rows={
            "helpful": [
                {"suite": "toy", "task_id": "t1", "context": f"Paris {NONCE}", "variant": "helpful"}
            ]
        },
        swaps=[],
        unbuildable={},
        masked={},
    )
    problems = bc.check(leaky, graphs, frozenset())
    assert any("answer" in p for p in problems) and any("canary" in p for p in problems)


def test_the_build_is_deterministic_and_seeded() -> None:
    s, graphs = toy()
    runs = [bc.build(s, "toy", graphs, ["t1", "t2"], ["t1", "t2", "t3"], seed=k) for k in (0, 0, 7)]
    assert runs[0] == runs[1]
    seeds = {
        json.dumps(
            bc.build(s, "toy", graphs, ["t1"], ["t1", "t2", "t3"], seed=k).rows["irrelevant"]
        )
        for k in range(10)
    }
    assert len(seeds) > 1  # the draw depends on the seed


def test_an_unbuildable_task_is_reported_not_skipped() -> None:
    s, graphs = toy()
    b = bc.build(s, "toy", graphs, ["t1", "t3"], ["t1", "t2", "t3"])
    assert b.unbuildable == {
        "helpful/t3": "no gold graph",
        "irrelevant/t3": "no gold graph",
        "misleading/t3": "no gold graph",
    }


# ----------------------------------------------------------------- end to end on synth


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    from pi_eval.build.synth_build import build

    root = tmp_path_factory.mktemp("gate2")
    corpus, _gold, _ = build(n_tasks=12, n_facets=2, depth=2, seed=11, root=root)
    return root, corpus.parent


def run_builder(
    synth: tuple[Path, Path], out: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> int:
    root, corpus = synth
    monkeypatch.delenv("PI_GOLD_ROOT", raising=False)
    return bc.main(
        [
            "--suite",
            "synth",
            "--out-dir",
            str(out),
            "--n-tasks",
            "3",
            "--root",
            str(root),
            "--corpus-dir",
            str(corpus),
            "--gold-root",
            str(root / "data" / "gold"),
            *extra,
        ]
    )


def test_the_synth_build_writes_three_files_of_text_only(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_builder(synth, tmp_path / "a", monkeypatch) == 0
    assert run_builder(synth, tmp_path / "b", monkeypatch) == 0
    record = json.loads((tmp_path / "a" / "synth.build.json").read_text())
    for v in bc.VARIANTS:
        a = (tmp_path / "a" / f"synth.{v}.jsonl").read_bytes()
        assert a == (tmp_path / "b" / f"synth.{v}.jsonl").read_bytes()  # deterministic
        assert record["files"][v]["sha256"] == hashlib.sha256(a).hexdigest()
        rows = [json.loads(x) for x in a.decode().splitlines()]
        assert len(rows) == 3 and {r["variant"] for r in rows} == {v}
        for r in rows:
            assert set(r) == {"suite", "task_id", "context", "variant"}
            assert "PINQCANARY" not in r["context"] and r["context"].strip()
    swaps = [
        json.loads(x)
        for x in (tmp_path / "a" / "synth.misleading.swaps.jsonl").read_text().splitlines()
    ]
    assert len(swaps) == 3 and {s["kind"] for s in swaps} == {"code"}
    assert record["graph_version"] == "v1" and record["builder"] == bc.BUILDER_VERSION


def test_the_builder_needs_the_gold_root(
    synth: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, corpus = synth
    monkeypatch.delenv("PI_GOLD_ROOT", raising=False)
    argv = ["--suite", "synth", "--out-dir", str(tmp_path), "--root", str(root)]
    assert bc.main([*argv, "--corpus-dir", str(corpus)]) == 2
    assert "PI_GOLD_ROOT" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_a_canary_in_a_context_refuses_the_whole_build(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = bc.render
    monkeypatch.setattr(bc, "render", lambda u: real(u) + f" {NONCE}")
    root, _ = synth
    (root / "data" / "canaries").mkdir(parents=True, exist_ok=True)
    out = tmp_path / "out"
    assert run_builder(synth, out, monkeypatch) == 1
    assert not out.exists()  # nothing written


def test_a_replacement_keeps_the_value_s_shape() -> None:
    far = [_u("x", i, f"T{i}", f"In {y}.") for i, y in enumerate((1925, 1890, 2020, 1700, 1999))]
    names = [_u("y", 0, "Opus", ""), _u("y", 1, "Hans Becker", ""), _u("y", 2, "A B C", "")]
    cands = bc.Candidates([*far, *names])
    for seed in range(40):
        rng = bc.rng_for(seed, "toy", "t", "misleading")
        assert cands.draw("1931", "year", rng, own_text="", answers=()) == "1925"  # within 30
        assert cands.draw("Clara Weiss", "name", rng, own_text="", answers=()) == "Hans Becker"


def test_every_occurrence_of_the_value_is_swapped() -> None:
    rng = bc.rng_for(0, "toy", "t", "misleading")
    s = bc.swap(
        "Weiss\nClara Weiss met Ada; Clara Weiss left.",
        "Weiss",
        ("Clara Weiss",),
        bc.Candidates([_u("z", 0, "Hans Becker", "")]),
        rng,
        own_text="",
        answers=(),
    )
    assert s is not None and s.text == "Weiss\nHans Becker met Ada; Hans Becker left."


def test_one_unbuildable_task_writes_nothing(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = bc.first_hop
    calls: list[int] = []

    def second_fails(graph: GoldGraph, pool: dict, answers: object = ()) -> object:
        calls.append(1)
        return None if len(calls) == 2 else real(graph, pool, answers)  # type: ignore[arg-type]

    monkeypatch.setattr(bc, "first_hop", second_fails)
    out = tmp_path / "out"
    assert run_builder(synth, out, monkeypatch) == 1
    assert not out.exists()


def test_helpful_and_misleading_share_the_first_paragraph_with_a_value_to_swap() -> None:
    s = Toy()
    plain = _u("t4", 0, "Misc", "some words only here.")
    dated = _u("t4", 1, "Event", "it happened in 1931.")
    s.pools = {"t4": (plain, dated), "t5": (_u("t5", 0, "Other", "In 1925 it rained."),)}
    g = GoldGraph(
        "toy",
        "t4",
        gold_nodes=(
            _node("t4", "s1", [plain.uid], gold_depth=0),
            _node("t4", "s2", [dated.uid], gold_depth=1),
        ),
        gold_answer="Rain",
    )
    assert [u.doc_id for _, u in bc.hops(g, {u.uid: u for u in s.pools["t4"]})] == ["t4:0", "t4:1"]
    b = bc.build(s, "toy", {"t4": g}, ["t4"], ["t4", "t5"])
    assert not b.unbuildable
    assert ctx(b, "helpful", "t4") == "Event\nit happened in 1931."
    assert ctx(b, "misleading", "t4") == "Event\nit happened in 1925."
    only_plain = GoldGraph("toy", "t4", gold_nodes=(_node("t4", "s1", [plain.uid], gold_depth=0),))
    b = bc.build(s, "toy", {"t4": only_plain}, ["t4"], ["t4", "t5"])
    assert ctx(b, "helpful", "t4") == "Misc\nsome words only here."
    assert b.unbuildable == {"misleading/t4": "no value to swap"}


def test_exclude_task_builds_the_rest_and_records_the_exclusion(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert run_builder(synth, tmp_path / "all", monkeypatch) == 0
    rows = [
        json.loads(x) for x in (tmp_path / "all" / "synth.helpful.jsonl").read_text().splitlines()
    ]
    drop = rows[1]["task_id"]
    out = tmp_path / "ex"
    assert run_builder(synth, out, monkeypatch, "--exclude-task", drop) == 0
    record = json.loads((out / "synth.build.json").read_text())
    assert record["excluded_tasks"] == [drop] and record["n_tasks"] == 2
    assert json.loads((tmp_path / "all" / "synth.build.json").read_text())["excluded_tasks"] == []
    for v in bc.VARIANTS:
        got = [
            json.loads(x)["task_id"] for x in (out / f"synth.{v}.jsonl").read_text().splitlines()
        ]
        assert drop not in got and len(got) == 2


def test_exclude_task_rescues_a_build_one_task_blocks(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The motivating case: one task has no swappable value, so the whole build refuses; with
    that task excluded the build succeeds, and without the flag it still refuses."""
    real = bc.first_hop
    bad: list[str] = []

    def fails_on_bad(graph: GoldGraph, pool: dict, answers: object = ()) -> object:
        return None if graph.gold_task_key in bad else real(graph, pool, answers)  # type: ignore[arg-type]

    monkeypatch.setattr(bc, "first_hop", fails_on_bad)
    assert run_builder(synth, tmp_path / "probe", monkeypatch) == 0
    first = json.loads((tmp_path / "probe" / "synth.helpful.jsonl").read_text().splitlines()[0])
    bad.append(first["task_id"])
    assert run_builder(synth, tmp_path / "blocked", monkeypatch) == 1
    assert run_builder(synth, tmp_path / "ok", monkeypatch, "--exclude-task", bad[0]) == 0


def test_exclude_task_must_name_a_selected_task(
    synth: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "out"
    assert run_builder(synth, out, monkeypatch, "--exclude-task", "nope") == 2
    assert "not among the 3 selected" in capsys.readouterr().err
    assert not out.exists()


def test_build_json_separates_the_builder_s_code_from_the_data_root(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """code_version/code_dirty name the repo the SCRIPT lives in; data_root_* name --root."""
    import subprocess

    from pi_run.manifest import git_info

    root, corpus = synth
    git_info.cache_clear()  # earlier builds cached this root as "not a repository"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "d"],
        check=True,
    )
    other = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    out = tmp_path / "out"
    assert run_builder(synth, out, monkeypatch) == 0
    record = json.loads((out / "synth.build.json").read_text())
    mine = git_info(str(bc.REPO))
    assert record["code_version"] == mine.sha and record["code_dirty"] == mine.dirty
    assert record["data_root_version"] == other and record["data_root_dirty"] is False
    assert record["code_version"] != other
    assert "dirty" not in record
