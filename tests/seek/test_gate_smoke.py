"""Gate 1 harness (scripts/seek/gate.py) on the synth suite with fake LLMs.

What is pinned: the dry run plans and calls no model; every unit is written as a research
run directory that `pi_run.compact` accepts; evidence uids are the suite's own (so gold
matches them); a run through SeekDriver in parity mode renders, prompt for prompt, what the
research loop renders for the same task; resume skips only "ok"; ceilings and failures are
"error" units; the firewall holds (PI_GOLD_ROOT refused, pi_eval never imported).
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from scripts.seek import gate
from tests.seek import _attr as attr
from tests.seek.test_driver import STOP, FakeLLM, ask

from pi_run.worker import RUN_FILES
from pinq.budget import BudgetLedger
from pinq.loop import run_loop
from pinq_expt import arms as arm_table
from pinq_service.attribution import ATTRIBUTION_VERSION

REPO = Path(__file__).resolve().parents[2]
RECORD = re.compile(r"\bK[0-9A-F]{8}\b")


def synth_script(*, drafter: Callable[[str], str] | None = None) -> dict[str, Any]:
    """A fresh scripted run: the Questioner asks about each record token it has seen, in
    order of appearance, then stops; the Drafter and the frozen Answerer reply plainly."""
    asked: list[str] = []

    def inquirer(prompt: str) -> str:
        for tok in dict.fromkeys(RECORD.findall(prompt)):
            if tok not in asked:
                asked.append(tok)
                return ask(f"What does record {tok} say?")
        return STOP

    return {
        "inquirer": inquirer,
        "drafter": drafter or (lambda p: "Draft: the values read so far."),
        "answerer": lambda p: "The final values are V000 and V011.",
    }


class Factory:
    """An LLMFactory of scripted FakeLLMs, one fresh script per run."""

    def __init__(self, **script_kw: Any) -> None:
        self.script_kw = script_kw
        self.built: list[FakeLLM] = []

    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = FakeLLM(ledger, synth_script(**self.script_kw))
        self.built.append(llm)
        return llm


def refuse(ledger: BudgetLedger) -> Any:
    raise AssertionError("the dry run built a model client")


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    from pi_eval.build.synth_build import build  # test-side only: the gate never imports it

    root = tmp_path_factory.mktemp("gate1")
    corpus, _gold, _ = build(n_tasks=12, n_facets=2, depth=2, seed=11, root=root)
    return root, corpus.parent


def plan_for(synth: tuple[Path, Path], out: Path, **kw: Any) -> tuple[gate.GatePlan, Any]:
    root, corpus = synth
    kw.setdefault("n_tasks", 2)
    kw.setdefault("seeds", (0, 1))
    return gate.make_plan("synth", out=out, corpus=str(corpus), root=root, **kw)


def settings() -> Any:
    return gate.gate_settings("synth", questioner_model="fake-questioner")


def run(
    synth: tuple[Path, Path],
    out: Path,
    factory: Any = None,
    *,
    concurrency: int = 2,
    max_excluded: float = gate.MAX_EXCLUDED,
    **kw: Any,
) -> dict[str, Any]:
    plan, suite = plan_for(synth, out, **kw)
    return gate.run_gate(
        plan,
        suite,
        settings=settings(),
        llm_factory=factory or Factory(),
        concurrency=concurrency,
        allow_dirty=True,  # the tests run on whatever tree they are in; one test pins refusal
        max_excluded=max_excluded,
    )


def run_dirs(out: Path) -> list[Path]:
    return sorted(d for d in out.iterdir() if d.is_dir())


# ----------------------------------------------------------------- the plan


def test_dry_run_prints_the_unit_count_and_calls_no_model(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    rc = gate.main(
        [
            "--suite",
            "synth",
            "--n-tasks",
            "3",
            "--seeds",
            "0",
            "1",
            "--out",
            str(tmp_path / "out"),
            "--corpus-dir",
            str(corpus),
            "--root",
            str(root),
            "--split",
            "",
            "--dry-run",
        ],
        llm_factory=refuse,
    )
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True and plan["units"] == 6 and plan["n_tasks"] == 3
    assert (plan["k"], plan["budget_cap"], plan["deadline_ms"]) == (5, 8, 300_000)
    assert plan["answerer_mode"] == "frozen"
    assert not (tmp_path / "out").exists()


def test_the_plan_selects_test_split_tasks_as_pi_run_does(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    from pi_run.cli import _select_task_ids

    plan, suite = plan_for(synth, tmp_path, n_tasks=200)
    assert list(plan.task_ids) == _select_task_ids(suite, "synth", n=200, split="test", offset=0)
    assert plan.units() == [(t, s) for t in plan.task_ids for s in (0, 1)]


def test_the_parity_configuration_is_fixed() -> None:
    s = gate.gate_settings("musique", questioner_model="q", answerer_mode="frozen")
    assert (s.answerer_mode, s.k, s.default_max_questions, s.default_deadline_ms) == (
        "frozen",
        5,
        8,
        300_000,
    )
    assert gate.gate_settings("strategyqa", questioner_model="q").k == 2
    assert gate.gate_settings("wiki2", questioner_model="q").k == 3
    with pytest.raises(gate.GateError):
        gate.gate_settings("musique", answerer_mode="citing")
    with pytest.raises(gate.GateError):
        gate.gate_settings("tau2")


def test_the_request_carries_the_question_the_cap_and_the_view_s_word_cap(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    plan, suite = plan_for(synth, tmp_path)
    view = suite.view(plan.task_ids[0])
    req = gate.seek_request(view, plan)
    assert (req.need, req.context, req.want.max_words) == (view.question, "", view.word_cap)
    assert (req.limits.max_questions, req.limits.deadline_ms) == (8, 300_000)


def test_unit_status_admits_only_uncut_policy_or_cap_stops() -> None:
    assert [gate.unit_status(c, False) for c in ("done", "max_questions", "repeat_guard")] == [
        "ok"
    ] * 3
    for cause in ("deadline", "cost", "max_tool_calls", "degraded"):
        assert gate.unit_status(cause, False) == "error"
    assert gate.unit_status("done", True) == "error"


# ----------------------------------------------------------------- the run


def test_the_gate_writes_research_run_dirs_that_compact_accepts(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "runs"
    summary = run(synth, out)
    assert summary["ok"] is True and summary["units"] == 4
    assert summary["by_status"] == {"ok": 4}
    dirs = run_dirs(out)
    assert len(dirs) == 4
    # one summary per suite, so three suites can share one runs root
    assert json.loads((out / "_gate1_summary.synth.json").read_text())["units"] == 4
    for d in dirs:
        for f in (*RUN_FILES, "outcome.json", "status.json", gate.SIDECAR):
            assert (d / f).exists(), (d.name, f)
        status = json.loads((d / "status.json").read_text())
        manifest = json.loads((d / "manifest.json").read_text())
        assert status["status"] == "ok" and status["reconciled"] is True
        assert status["seek_stop_cause"] == "done" and status["stop_reason"] == "policy_stop"
        assert manifest["arm_id"] == gate.ARM_ID and manifest["suite_id"] == "synth"
        assert manifest["grid_name"] == gate.GRID_NAME and manifest["budget_cap"] == 8
        assert manifest["prompt_hashes"]["inquirer_prompted"]
        assert manifest["upstream_pins"]["seek_template"] == "research-view"

    from pi_run.compact import compact

    res = compact(out, tmp_path / "parquet")
    assert res.counts["runs"] == 4 and res.skipped == ()
    assert res.runs_with_turns_on_disk_but_none_compacted == ()
    assert res.counts["turns"] > 0 and res.counts["evidence"] > 0


def test_evidence_ids_are_the_suite_s_own_so_gold_matches_them(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "runs"
    run(synth, out, seeds=(0,))
    plan, suite = plan_for(synth, tmp_path, seeds=(0,))
    for d in run_dirs(out):
        task = json.loads((d / "manifest.json").read_text())["task_id"]
        pool = {u.uid: u for u in suite.retriever(task)._units}
        rows = [json.loads(x) for x in (d / "evidence.jsonl").read_text().splitlines()]
        assert rows and {r["uid"] for r in rows} <= set(pool)
        for r in rows:
            u = pool[r["uid"]]
            assert (r["corpus_id"], r["doc_id"], r["span"]) == (u.corpus_id, u.doc_id, u.span)


def test_a_parity_run_renders_what_the_research_loop_renders(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """The same task, seed and scripted models through `run_loop` as `pi run` wires it, and
    through the gate: byte-identical Questioner and Answerer prompts, the same Drafter
    prompts (the service memoizes a repeated draft), the same turns, evidence and answer."""
    from pi_run.worker import evidence_rows, outcome_dict, turn_rows

    plan, suite = plan_for(synth, tmp_path / "runs", seeds=(1,), n_tasks=1)
    (task,) = plan.task_ids

    ledger = BudgetLedger(cap=8)
    research_llm = FakeLLM(ledger, synth_script())
    comps = arm_table.build(arm_table.ARMS["inquirer_trained"], llm=research_llm, recorder=ledger)
    research = run_loop(
        view=suite.view(task),
        inquirer=comps.inquirer,
        retriever=suite.retriever(task),
        drafter=comps.drafter,
        answerer=comps.answerer,
        ledger=ledger,
        max_turns=16,
        k=5,
        seed=1,
    )

    assert research.n_asks >= 2 and len(research.evidence) >= 2  # the script reached hop 2

    factory = Factory()
    gate.run_gate(plan, suite, settings=settings(), llm_factory=factory, allow_dirty=True)
    seek_llm = factory.built[-1]  # [0] built the instrument's pins
    (d,) = run_dirs(tmp_path / "runs")

    for role in ("inquirer", "answerer"):
        assert seek_llm.prompts[role] == research_llm.prompts[role], role
    assert list(dict.fromkeys(seek_llm.prompts["drafter"])) == list(
        dict.fromkeys(research_llm.prompts["drafter"])
    )

    def seeds(llm: FakeLLM, role: str) -> list[int]:
        return [k["seed"] for k in llm.kwargs if k["role"] == role]

    for role in ("inquirer", "answerer"):
        assert seeds(seek_llm, role) == seeds(research_llm, role), role
    assert set(seeds(seek_llm, "drafter")) == set(seeds(research_llm, "drafter")) == {1}

    def strip_usage(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if not k.startswith("usage_")} for r in rows]

    written = [json.loads(x) for x in (d / "turns.jsonl").read_text().splitlines()]
    assert strip_usage(written) == strip_usage(json.loads(json.dumps(turn_rows(research))))
    ev = [json.loads(x) for x in (d / "evidence.jsonl").read_text().splitlines()]
    assert ev == json.loads(json.dumps(evidence_rows(research)))
    got = json.loads((d / "outcome.json").read_text())
    want = outcome_dict(research)
    assert got["answer"] == json.loads(json.dumps(want["answer"]))
    assert (got["subset_hash"], got["stop_reason"]) == (want["subset_hash"], "policy_stop")


def test_resume_skips_ok_units_and_reruns_nothing(synth: tuple[Path, Path], tmp_path: Path) -> None:
    out = tmp_path / "runs"
    first = run(synth, out)
    factory = Factory()
    second = run(synth, out, factory)
    assert first["by_status"] == second["by_status"] == {"ok": 4}
    assert second["resumed"] == 4
    assert len(factory.built) == 1  # the instrument's client; no unit called a model
    assert len(run_dirs(out)) == 4


def test_a_degraded_unit_is_written_in_full_as_an_error_and_rerun(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    calls = {"n": 0}

    def flaky(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("upstream 503")
        return "Draft: the values read so far."

    out = tmp_path / "runs"
    summary = run(synth, out, Factory(drafter=flaky), n_tasks=1, seeds=(0,))
    assert summary["ok"] is False and summary["by_status"] == {"error": 1}
    (d,) = run_dirs(out)
    status = json.loads((d / "status.json").read_text())
    assert status["seek_stop_cause"] == "degraded" and "not a parity measurement" in status["error"]
    assert json.loads((d / "outcome.json").read_text())["stop_reason"] == "error"
    again = run(synth, out, n_tasks=1, seeds=(0,))
    assert again["by_status"] == {"ok": 1} and again["resumed"] == 0


def test_a_unit_that_fails_before_asking_writes_manifest_and_status(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    def broken(prompt: str) -> str:
        raise RuntimeError("questioner down")

    class Broken(Factory):
        def __call__(self, ledger: BudgetLedger) -> FakeLLM:
            llm = super().__call__(ledger)
            llm.script["inquirer"] = broken
            return llm

    out = tmp_path / "runs"
    summary = run(synth, out, Broken(), n_tasks=1, seeds=(0,))
    assert summary["by_status"] == {"error": 1}
    (d,) = run_dirs(out)
    assert sorted(p.name for p in d.iterdir()) == ["manifest.json", "status.json"]
    assert "UpstreamUnavailable" in json.loads((d / "status.json").read_text())["error"]


# ----------------------------------------------------------------- the firewall


def test_the_gate_refuses_to_run_with_the_gold_root_set(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pi_run.worker import FirewallError

    monkeypatch.setenv("PI_GOLD_ROOT", str(tmp_path))
    with pytest.raises(FirewallError):
        run(synth, tmp_path / "runs")
    assert not (tmp_path / "runs").exists()


def test_a_prompt_overlay_is_refused(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "inquirer_prompted.txt").write_text("a candidate prompt {{question}}")
    monkeypatch.setenv("PI_PROMPT_OVERLAY", str(overlay))
    with pytest.raises(gate.GateError, match="PI_PROMPT_OVERLAY"):
        run(synth, tmp_path / "runs")


def test_the_harness_never_imports_pi_eval(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "import scripts.seek.gate\n"
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'pi_eval', 'pinq_train'}))\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "PI_GOLD_ROOT"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "[]"


def test_pi_score_in_a_separate_process_matches_the_gate_runs_to_gold(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """The release recipe end to end: gate (no gold), then `pi compact` and `pi score` in
    their own processes with the gold root. Gold matches the evidence (coverage > 0)."""
    import duckdb

    root, _ = synth
    out, parquet = tmp_path / "runs", tmp_path / "parquet"
    run(synth, out, seeds=(0,))
    env = {k: v for k, v in os.environ.items() if k != "PI_GOLD_ROOT"}
    env["PYTHONPATH"] = str(REPO / "src")
    base = [sys.executable, "-m", "pi_run.cli"]
    compact = subprocess.run(
        [*base, "compact", "--root", str(root), "--runs-root", str(out), "--out", str(parquet)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert compact.returncode == 0, compact.stderr[-2000:]
    score = subprocess.run(
        [
            *base,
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
        env=env,
        capture_output=True,
        text=True,
    )
    assert score.returncode == 0, score.stderr[-2000:]
    assert json.loads(score.stdout)["n_runs_scored"] == 2
    rows = dict(
        duckdb.sql(
            f"SELECT metric_name, avg(value) FROM '{parquet / 'scores.parquet'}' "
            "WHERE metric_name IN ('evidence_coverage', 'dwr') GROUP BY 1"
        ).fetchall()
    )
    assert rows["evidence_coverage"] > 0 and rows["dwr"] > 0


# ----------------------------------------------------------------- more gate cases


def test_a_dirty_tree_is_refused_unless_allowed(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pi_run.manifest import GitInfo

    monkeypatch.setattr(gate, "git_info", lambda root: GitInfo("abc", True, ("x.py",)))
    plan, suite = plan_for(synth, tmp_path / "runs")
    with pytest.raises(gate.GateError, match="dirty"):
        gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory())
    assert not (tmp_path / "runs").exists() or not run_dirs(tmp_path / "runs")
    monkeypatch.setattr(gate, "git_info", lambda root: GitInfo("abc", False, ()))
    summary = gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory())
    assert summary["ok"] is True and summary["dirty"] is False


def test_the_gate_runs_the_research_client_policy() -> None:
    from pinq_adapters.llm.litellm_client import DEFAULT_MAX_ATTEMPTS, DEFAULT_RETRY_INITIAL_WAIT

    s = gate.gate_settings("musique", questioner_model="q")
    assert (s.llm_timeout_s, s.llm_max_attempts, s.llm_retry_initial_wait_s) == (
        120.0,
        DEFAULT_MAX_ATTEMPTS,
        DEFAULT_RETRY_INITIAL_WAIT,
    )


def test_the_configuration_is_run_identity(synth: tuple[Path, Path], tmp_path: Path) -> None:
    """A change to the gate's configuration mints new run ids rather than resuming."""
    out = tmp_path / "runs"
    run(synth, out, n_tasks=1, seeds=(0,))
    (first,) = run_dirs(out)
    pins = json.loads((first / "manifest.json").read_text())["upstream_pins"]
    assert pins["seek_gate_config_sha"] and pins["seek_llm_max_attempts"] == "8"
    assert pins["seek_instructions"] == "suite" and pins["seek_llm_timeout_s"] == "120"
    plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,))
    shorter = gate.gate_settings("synth", questioner_model="fake-questioner", llm_timeout_s=60)
    gate.run_gate(plan, suite, settings=shorter, llm_factory=Factory(), allow_dirty=True)
    assert len(run_dirs(out)) == 2  # not resumed: a new run id


@pytest.mark.parametrize("mode", ["generic", "empty"])
def test_the_instruction_modes_change_only_the_instructions(
    synth: tuple[Path, Path], tmp_path: Path, mode: str
) -> None:
    from pinq_service import compiler

    plan, suite = plan_for(synth, tmp_path / mode, n_tasks=1, seeds=(0,), instructions=mode)
    (task,) = plan.task_ids
    research, view = suite.view(task), gate.view_for(plan, suite, task)
    want = compiler.GENERIC_INSTRUCTIONS if mode == "generic" else ""
    assert view.instructions == want != research.instructions
    assert dataclasses.replace(view, instructions=research.instructions) == research
    factory = Factory()
    gate.run_gate(plan, suite, settings=settings(), llm_factory=factory, allow_dirty=True)
    q_prompts = factory.built[-1].prompts["inquirer"]
    assert research.instructions not in q_prompts[0]
    assert all(want in p for p in q_prompts)
    (d,) = run_dirs(tmp_path / mode)
    assert (
        json.loads((d / "manifest.json").read_text())["upstream_pins"]["seek_instructions"] == mode
    )
    with pytest.raises(gate.GateError):
        plan_for(synth, tmp_path, instructions="caller")


def test_a_binding_cap_is_an_ok_unit_stopped_by_the_budget(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    n = {"i": 0}

    def endless(prompt: str) -> str:
        n["i"] += 1
        return ask(f"Fresh question number {n['i']} about record KZZZZZZZZ?")

    class Endless(Factory):
        def __call__(self, ledger: BudgetLedger) -> FakeLLM:
            llm = super().__call__(ledger)
            llm.script["inquirer"] = endless
            return llm

    out = tmp_path / "runs"
    summary = run(synth, out, Endless(), n_tasks=1, seeds=(0,))
    assert summary["by_status"] == {"ok": 1} and summary["by_seek_stop_cause"] == {
        "max_questions": 1
    }
    (d,) = run_dirs(out)
    status = json.loads((d / "status.json").read_text())
    assert status["n_asks"] == 8 and status["stop_reason"] == "budget"


def test_the_summary_reports_exclusions_and_the_readable_rule(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    def failing_once(prompt: str, calls: dict[str, int] = {"n": 0}) -> str:  # noqa: B006
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("upstream 503")
        return "Draft: the values read so far."

    out = tmp_path / "runs"
    summary = run(synth, out, Factory(drafter=failing_once), n_tasks=2, seeds=(0, 1), concurrency=1)
    ex = summary["excluded"]
    assert (ex["n"], ex["fraction"], ex["by_cause"]) == (1, 0.25, {"degraded": 1})
    assert summary["readable"] is False and summary["ok"] is False
    index = json.loads((out / "_gate1_units.synth.json").read_text())
    assert sorted(r["status"] for r in index) == ["error", "ok", "ok", "ok"]
    loose = run(synth, out, n_tasks=2, seeds=(0, 1), max_excluded=0.3)
    assert loose["readable"] is True and loose["ok"] is True  # the error unit re-ran ok


@pytest.mark.parametrize("concurrency", [1, 4])
def test_a_parity_failure_stops_the_gate(
    synth: tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    concurrency: int,
) -> None:
    """A parity failure on unit 3 of 50: no unit starts after the stop, the partial summary
    is written marked aborted, and the gate raises."""
    import threading

    started: list[int] = []
    lock = threading.Lock()
    real_build = gate.ResearchSourceFactory.build

    class Impostor(gate.ResearchPoolSource):
        """Returns plain items: what a wrong uid seam would hand the Resolver."""

        def call(self, call: Any, *, timeout_s: float) -> Any:
            res = super().call(call, timeout_s=timeout_s)
            plain = tuple(gate.ResultItem(text=i.text, doc_id=i.doc_id) for i in res.items)
            return dataclasses.replace(res, items=plain or (gate.ResultItem(text="x"),))

    def build(self: Any, spec: Any, **kw: Any) -> Any:
        with lock:
            started.append(len(started) + 1)
            nth = len(started)
        built = real_build(self, spec, **kw)
        if nth == 3:  # the Resolver contains the ParityError; the gate must not
            return gate.BuiltSource(Impostor(built.source.name, self._retriever), built.identity)
        return built

    monkeypatch.setattr(gate.ResearchSourceFactory, "build", build)
    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=10, seeds=(0, 1, 2, 3, 4), split=None)
    assert len(plan.units()) == 50
    with pytest.raises(gate.GateAborted, match="ParityError"):
        gate.run_gate(
            plan,
            suite,
            settings=settings(),
            llm_factory=Factory(),
            concurrency=concurrency,
            allow_dirty=True,
        )
    assert len(started) <= 3 + (concurrency - 1)
    summary = json.loads((tmp_path / "runs" / "_gate1_summary.synth.json").read_text())
    assert summary["aborted"].startswith("ParityError") and summary["readable"] is False
    assert summary["not_run"] >= 50 - len(started)


def test_no_gold_code_is_imported_while_a_unit_runs(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """At run time, not only at import: one fake unit through run_gate in a fresh process."""
    root, corpus = synth
    code = f"""
import sys
from pathlib import Path
from scripts.seek import gate
from tests.seek.test_gate_smoke import Factory
plan, suite = gate.make_plan("synth", out=Path({str(tmp_path / "runs")!r}),
    corpus={str(corpus)!r}, root=Path({str(root)!r}), n_tasks=1, seeds=(0,))
s = gate.run_gate(plan, suite, settings=gate.gate_settings("synth", questioner_model="q"),
    llm_factory=Factory(), allow_dirty=True)
assert s["by_status"] == {{"ok": 1}}, s
print(sorted({{m.split(".")[0] for m in sys.modules}} & {{"pi_eval", "pinq_train"}}))
"""
    env = {k: v for k, v in os.environ.items() if k != "PI_GOLD_ROOT"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"


# ----------------------------------------------------------------- E2E modes: answerer, plain RAG


def test_the_citing_answerer_mode_writes_scorable_answers(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """--answerer citing: the production CitingAnswerer; outcome.json carries the answer
    without its [E#] markers (the scored text) and the cited ids; the sidecar keeps the
    marked text and the citation map; the mode is run identity."""

    class Citing(Factory):
        def __call__(self, ledger: BudgetLedger) -> FakeLLM:
            llm = super().__call__(ledger)
            llm.script["answerer"] = lambda p: "The final values are V000 and V011 [E1]."
            return llm

    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,), answerer="citing")
    s = gate.gate_settings("synth", questioner_model="q", answerer="citing")
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=Citing(), allow_dirty=True)
    assert summary["by_status"] == {"ok": 1}
    (d,) = run_dirs(tmp_path / "runs")
    out = json.loads((d / "outcome.json").read_text())
    assert out["answer"]["text"] == "The final values are V000 and V011."
    assert len(out["answer"]["cited_unit_ids"]) == 1
    side = json.loads((d / gate.SIDECAR).read_text())
    assert side["answer_text"].endswith("[E1].") and list(side["citation_map"]) == ["E1"]
    manifest = json.loads((d / "manifest.json").read_text())
    assert manifest["upstream_pins"]["seek_answerer_mode"] == "citing"
    assert "seek_answer_citing" in manifest["prompt_hashes"]


@pytest.mark.parametrize("answerer", ["frozen", "citing"])
def test_plain_rag_retrieves_the_question_once_and_answers(
    synth: tuple[Path, Path], tmp_path: Path, answerer: str
) -> None:
    from pi_run.compact import compact

    out = tmp_path / "runs"
    plan, suite = plan_for(synth, out, n_tasks=2, seeds=(0, 1), mode="plain_rag", answerer=answerer)
    factory = Factory()
    s = gate.gate_settings("synth", questioner_model="q", answerer=answerer)
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=factory, allow_dirty=True)
    assert summary["by_status"] == {"ok": 4} and summary["plan"]["arm_id"] == "seek_plain_rag"
    for d in run_dirs(out):
        manifest = json.loads((d / "manifest.json").read_text())
        assert manifest["arm_id"] == "seek_plain_rag"
        assert manifest["upstream_pins"]["seek_mode"] == "plain_rag"
        (turn,) = [json.loads(x) for x in (d / "turns.jsonl").read_text().splitlines()]
        task = manifest["task_id"]
        assert turn["action_kind"] == "ask" and turn["question"] == suite.view(task).question
        assert turn["draft_sha"] == ""  # no drafter
        status = json.loads((d / "status.json").read_text())
        assert status["n_asks"] == 1 and status["reconciled"] is True
    # one retrieval, one answer call, no questioner, no drafter
    used = [llm for llm in factory.built if llm.kwargs]
    assert used and all({k["role"] for k in llm.kwargs} == {"answerer"} for llm in used)
    assert all("(no draft)" in p for llm in used for p in llm.prompts["answerer"])
    res = compact(out, tmp_path / "parquet")
    assert res.counts["runs"] == 4 and res.skipped == ()


def test_plain_rag_k_overrides_the_suite_k(synth: tuple[Path, Path], tmp_path: Path) -> None:
    plan, suite = plan_for(
        synth, tmp_path / "runs", n_tasks=1, seeds=(0,), mode="plain_rag", plain_rag_k=1
    )
    assert plan.retrieval_k == 1 and plan.describe()["plain_rag_k"] == 1
    gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    (d,) = run_dirs(tmp_path / "runs")
    rows = (d / "evidence.jsonl").read_text().splitlines()
    assert len(rows) <= 1
    assert json.loads((d / "manifest.json").read_text())["upstream_pins"]["seek_plain_rag_k"] == "1"
    with pytest.raises(gate.GateError):
        plan_for(synth, tmp_path / "x", mode="qd", plain_rag_k=3)  # only for plain_rag


def test_mode_and_answerer_mint_distinct_run_ids(synth: tuple[Path, Path], tmp_path: Path) -> None:
    ids = set()
    for mode, answerer in (("qd", "frozen"), ("qd", "citing"), ("plain_rag", "frozen")):
        out = tmp_path / f"{mode}-{answerer}"
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), mode=mode, answerer=answerer)
        s = gate.gate_settings("synth", questioner_model="q", answerer=answerer)
        gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
        ids |= {d.name for d in run_dirs(out)}
    assert len(ids) == 3


@pytest.mark.parametrize(
    ("text", "scored"),
    [
        ("Allen founded it [E1].", "Allen founded it."),
        ("Allen founded it【E1】.", "Allen founded it."),  # gpt-oss-120b's native form
        ("Allen ［E2］ founded it 〖E1, E3〗.", "Allen founded it."),
        ("Allen ⟦E1⟧, then 〘E2〙 and 〔E3〕 too.", "Allen, then and too."),
        ("Basis ⟨e1, e2⟩ [E1].", "Basis ⟨e1, e2⟩."),  # angles are content
        ("A [E1 see note] b.", "A b."),  # junk is not content either
        ("Area 10² km 【E1】.", "Area 10² km."),  # the rest is kept as written
    ],
)
def test_scored_text_strips_every_marker_form(text: str, scored: str) -> None:
    """`pi score` reads outcome.json's text: no citation marker, in any bracket the answerer
    reads, may stay in it (one marker module: the answerer's parser and this strip agree)."""
    assert gate.scored_text(text) == scored


@pytest.mark.parametrize(
    ("text", "scored"),
    [
        ("Allen is named (E1).", "Allen is named."),  # round brackets
        ("A (E1, E3) b.", "A b."),
        ("The (E2 receptor) is named [E1].", "The (E2 receptor) is named."),  # prose stays
    ],
)
def test_scored_text_strips_round_bracket_markers(text: str, scored: str) -> None:
    assert gate.scored_text(text) == scored


# ----------------------------------------------------------------- repeat allowance (guard v2)


class RepeatsOnce(Factory):
    """The Questioner asks one question, repeats it once, then stops."""

    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = super().__call__(ledger)
        llm.script["inquirer"] = [
            ask("What does the first record say?"),
            ask("what does the first record say"),
            STOP,
        ]
        return llm


def test_the_repeat_allowance_is_run_identity(synth: tuple[Path, Path], tmp_path: Path) -> None:
    out = tmp_path / "runs"
    run(synth, out, n_tasks=1, seeds=(0,))
    (first,) = run_dirs(out)
    assert json.loads((first / "manifest.json").read_text())["upstream_pins"][
        "seek_repeat_allowance"
    ] == str(settings().repeat_allowance)
    plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,))
    v2 = gate.gate_settings("synth", questioner_model="fake-questioner", repeat_allowance=1)
    assert plan.describe(v2)["repeat_allowance"] == 1
    gate.run_gate(plan, suite, settings=v2, llm_factory=Factory(), allow_dirty=True)
    assert len(run_dirs(out)) == 2  # not resumed: a new run id
    pins = {
        json.loads((d / "manifest.json").read_text())["upstream_pins"]["seek_repeat_allowance"]
        for d in run_dirs(out)
    }
    assert pins == {"1", str(settings().repeat_allowance)} == {"0", "1"}


@pytest.mark.parametrize(
    ("allowance", "asks", "cause", "executed"), [(1, 2, "done", 1), (0, 1, "repeat_guard", 0)]
)
def test_an_executed_repeat_is_recorded_per_unit_and_in_the_summary(
    synth: tuple[Path, Path], tmp_path: Path, allowance: int, asks: int, cause: str, executed: int
) -> None:
    plan, suite = plan_for(synth, tmp_path, n_tasks=1, seeds=(0,))
    s = gate.gate_settings("synth", questioner_model="q", repeat_allowance=allowance)
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=RepeatsOnce(), allow_dirty=True)
    (d,) = run_dirs(tmp_path)
    status = json.loads((d / "status.json").read_text())
    sidecar = json.loads((d / gate.SIDECAR).read_text())
    assert (status["n_asks"], status["seek_stop_cause"]) == (asks, cause)
    assert status["seek_repeats_executed"] == sidecar["seek_repeats_executed"] == executed
    assert summary["repeats_executed"] == {"total": executed, "units": min(executed, 1)}


def test_the_cli_takes_the_repeat_allowance(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    base = ["--suite", "synth", "--out", str(tmp_path / "o"), "--corpus-dir", str(corpus)]
    base += ["--root", str(root), "--split", "", "--dry-run"]
    assert gate.main(base, llm_factory=refuse) == 0
    assert json.loads(capsys.readouterr().out)["repeat_allowance"] == 0  # the Settings default
    assert gate.main([*base, "--repeat-allowance", "1"], llm_factory=refuse) == 0
    assert json.loads(capsys.readouterr().out)["repeat_allowance"] == 1


@pytest.mark.parametrize(
    ("reply", "raw", "unhedged"),
    [
        ("The evidence shows V000 [E1].", True, True),
        ("The evidence does not settle it; the second value is missing [E1].", True, False),
    ],
)
@pytest.mark.parametrize("mode", ["qd", "plain_rag"])
def test_meta_openings_are_recorded_per_unit_and_counted(
    synth: tuple[Path, Path], tmp_path: Path, mode: str, reply: str, raw: bool, unhedged: bool
) -> None:
    """Raw meta openings and the measure (a meta opening that is not a hedge), on the
    finalized answer text, as the driver counts them (qd: the driver's own flags)."""

    class Meta(Factory):
        def __call__(self, ledger: BudgetLedger) -> FakeLLM:
            llm = super().__call__(ledger)
            llm.script["answerer"] = lambda p: reply
            return llm

    plan, suite = plan_for(
        synth, tmp_path / "runs", n_tasks=1, seeds=(0, 1), answerer="citing", mode=mode
    )
    s = gate.gate_settings("synth", questioner_model="q", answerer="citing")
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=Meta(), allow_dirty=True)
    assert summary["meta_openings"] == 2 * raw
    assert summary["meta_openings_unhedged"] == 2 * unhedged
    for d in run_dirs(tmp_path / "runs"):
        status = json.loads((d / "status.json").read_text())
        side = json.loads((d / gate.SIDECAR).read_text())
        assert status["seek_meta_opening"] is side["meta_opening"] is raw
        assert status["seek_meta_opening_unhedged"] is side["meta_opening_unhedged"] is unhedged
    direct = run(synth, tmp_path / "direct", n_tasks=1, seeds=(0,))
    assert direct["meta_openings"] == direct["meta_openings_unhedged"] == 0


def test_the_generic_instructions_template_is_run_identity(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    from pinq_service import compiler

    for mode in ("suite", "generic"):
        plan, suite = plan_for(synth, tmp_path / mode, n_tasks=1, seeds=(0,), instructions=mode)
        gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
        (d,) = run_dirs(tmp_path / mode)
        pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
        want = compiler.TEMPLATE_SHA if mode == "generic" else ""
        assert pins["seek_instructions_template_sha"] == want


# ----------------------------------------------------------------- reasoning effort per role


def test_reasoning_efforts_are_run_identity(synth: tuple[Path, Path], tmp_path: Path) -> None:
    out = tmp_path / "runs"
    run(synth, out, n_tasks=1, seeds=(0,))
    (first,) = run_dirs(out)
    pins = json.loads((first / "manifest.json").read_text())["upstream_pins"]
    assert {k: pins[k] for k in pins if k.endswith("_reasoning_effort")} == {
        "seek_drafter_reasoning_effort": "none",
        "seek_answerer_reasoning_effort": "none",
        "seek_router_reasoning_effort": "none",
        "seek_attributor_reasoning_effort": "low",  # no research counterpart: the default
        # "fake-questioner" is not in self_hosted_models: a gateway Questioner, whose
        # default (auto) effort is low; the self-hosted one's is none (a test below)
        "seek_questioner_reasoning_effort": "low",
    }
    plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,))
    low = gate.gate_settings("synth", questioner_model="q", drafter_reasoning_effort="low")
    assert plan.describe(low)["reasoning_effort"]["drafter"] == "low"
    gate.run_gate(plan, suite, settings=low, llm_factory=Factory(), allow_dirty=True)
    assert len(run_dirs(out)) == 2  # not resumed: a new run id
    efforts = {
        json.loads((d / "manifest.json").read_text())["upstream_pins"][
            "seek_drafter_reasoning_effort"
        ]
        for d in run_dirs(out)
    }
    assert efforts == {"none", "low"}


def test_the_cli_takes_each_role_s_reasoning_effort(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    base = ["--suite", "synth", "--out", str(tmp_path / "o"), "--corpus-dir", str(corpus)]
    base += ["--root", str(root), "--split", "", "--dry-run"]
    flags = ["--drafter-reasoning-effort", "low", "--answerer-reasoning-effort", "medium"]
    flags += ["--router-reasoning-effort", "high", "--attributor-reasoning-effort", "medium"]
    assert gate.main([*base, *flags], llm_factory=refuse) == 0
    got = json.loads(capsys.readouterr().out)["reasoning_effort"]
    assert got == {
        "drafter": "low",
        "answerer": "medium",
        "router": "high",
        "attributor": "medium",
        "questioner": "low",
    }
    with pytest.raises(SystemExit):
        gate.main([*base, "--drafter-reasoning-effort", "max"], llm_factory=refuse)


def test_the_gate_runs_the_research_reasoning_effort_unless_told() -> None:
    """Production defaults to low effort for the drafter and the answerer (measured);
    the gate pins the provider's default, which the research recipe ran (and which identity
    replays of earlier roots need), unless a --<role>-reasoning-effort says otherwise."""
    s = gate.gate_settings("musique", questioner_model="q")
    assert (s.drafter_reasoning_effort, s.answerer_reasoning_effort) == ("none", "none")
    low = gate.gate_settings("musique", questioner_model="q", answerer_reasoning_effort="low")
    assert low.answerer_reasoning_effort == "low"


# ----------------------------------------------------------------- the attributed answerer


def attribute_first(prompt: str) -> str:
    """Claim 1 cited by E1 (a verbatim quote); the others left unresolved, then declared
    unsupported when the one re-ask lists them."""
    n = attr.claim_numbers(prompt)
    if "These claims are not resolved yet" in prompt:
        return attr.reply(*(attr.row(j, unsupported=True) for j in n))
    first = attr.overlapping_quote(prompt, "E1", attr.claim_text(prompt, 1))
    rows = [attr.row(j, ("E1", first or "")) if j == 1 else attr.row(j) for j in n]
    return attr.reply(*rows)


class Attributing(Factory):
    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = super().__call__(ledger)
        llm.script["answerer"] = lambda p: "The final values are V000. And V011."
        llm.script["attributor"] = attribute_first
        return llm


@pytest.mark.parametrize("mode", ["qd", "plain_rag"])
def test_the_attributed_mode_scores_the_frozen_text_and_records_the_attribution(
    synth: tuple[Path, Path], tmp_path: Path, mode: str
) -> None:
    """outcome.json carries the frozen answer's text exactly (answer_correct cannot move);
    seek.json the marked text, the citation map and the coverage; the summary their means."""
    plan, suite = plan_for(
        synth, tmp_path / "runs", n_tasks=1, seeds=(0, 1), answerer="attributed", mode=mode
    )
    s = gate.gate_settings("synth", questioner_model="q", answerer="attributed")
    assert s.answerer_mode == "attributed"
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=Attributing(), allow_dirty=True)
    assert summary["by_status"] == {"ok": 2}
    assert summary["attribution"] == {
        "version": ATTRIBUTION_VERSION,
        "units": 2,
        "failed": 0,
        "mean_coverage": 0.5,
        "mean_claim_coverage": 0.5,  # both sentences are claims ("And V011." has a number)
        "mean_claim_coverage_verified": 0.5,  # over world claims
        "mean_claim_supported_or_disclosed": 1.0,
        "mean_claim_coverage_verified_all_sentences": 0.5,
        "mean_claim_supported_or_disclosed_all_sentences": 1.0,
        "pooled_claim_coverage_verified": 0.5,
        "pooled_claim_supported_or_disclosed": 1.0,
        "mean_abstention_share": 0.0,
        "mean_verified_before_reask": 0.5,
        "citation_precision_proxy": 1.0,  # pooled: verified / labelled supports
        "labelled": 2,
        "verified": 2,
        "claims": {
            "total": 4,
            "world": 4,
            "cited": 2,
            "unsupported": 2,
            "unresolved": 0,
            "abstention": 0,
        },
        "units_all_abstentions": 0,
        "reasks": {"sent": 2, "skipped": 0, "failed": 0},
        "json_mode_units": 0,
        "units_without_claims": 0,
        "verdicts_inherited": 0,
        "labels_dropped": 0,
    }
    for d in run_dirs(tmp_path / "runs"):
        out = json.loads((d / "outcome.json").read_text())
        assert out["answer"]["text"] == "The final values are V000. And V011."
        assert len(out["answer"]["cited_unit_ids"]) == 1
        side = json.loads((d / gate.SIDECAR).read_text())
        assert side["answer_text"] == "The final values are V000 [E1]. And V011 [unsupported]."
        assert list(side["citation_map"]) == ["E1"] and side["attribution_coverage"] == 0.5
        assert side["attribution_claim_coverage"] == 0.5 and side["attribution_inherited"] == 0
        assert side["attribution_claim_coverage_verified"] == 0.5
        assert [c["status"] for c in side["attribution_claims"]] == ["cited", "unsupported"]
        # every offered support and every reply is stored with the unit
        assert [c["verdict"] for c in side["attribution_checks"]] == ["verified"]
        assert [r["call"] for r in side["attribution_replies"]] == ["first", "reask"]
        status = json.loads((d / "status.json").read_text())
        assert status["seek_attribution_claim_coverage"] == 0.5
        assert status["seek_attribution_claim_supported_or_disclosed"] == 1.0
        assert status["seek_attribution_reask_sent"] == 1
        manifest = json.loads((d / "manifest.json").read_text())
        pins = manifest["upstream_pins"]
        assert pins["seek_answerer_mode"] == "attributed"
        assert pins["seek_attribution_version"] == ATTRIBUTION_VERSION
        assert (pins["seek_attribution_reask"], pins["seek_attribution_json_mode"]) == ("on", "off")
        assert {"answerer_frozen", "seek_attribute", "seek_attribute_reask"} <= set(
            manifest["prompt_hashes"]
        )
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
        assert [c["actor"] for c in calls[-3:]] == ["answerer", "attributor", "attributor"]


def test_the_attribution_policy_is_run_identity_for_attributed_runs_only(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    plan, _ = plan_for(synth, tmp_path, answerer="attributed")
    on = gate.gate_settings("synth", questioner_model="q", answerer="attributed")
    off = gate.gate_settings(
        "synth", questioner_model="q", answerer="attributed", attribution_reask=False
    )
    assert plan.describe(on)["attribution"] == {
        "version": ATTRIBUTION_VERSION,
        "reask": True,
        "json_mode": False,
        "quote_min_chars": 12,
        "max_tokens": 600,
    }
    assert plan.config_sha(on) != plan.config_sha(off)
    citing, _ = plan_for(synth, tmp_path, answerer="citing")
    assert "attribution" not in citing.describe(
        gate.gate_settings("synth", questioner_model="q", answerer="citing")
    )


def test_the_cli_takes_the_attribution_policy(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    base = ["--suite", "synth", "--out", str(tmp_path / "o"), "--corpus-dir", str(corpus)]
    base += ["--root", str(root), "--split", "", "--dry-run", "--answerer", "attributed"]
    flags = ["--attribution-reask", "off", "--attribution-json-mode", "on"]
    assert gate.main([*base, *flags], llm_factory=refuse) == 0
    got = json.loads(capsys.readouterr().out)["attribution"]
    assert (got["reask"], got["json_mode"]) == (False, True)


# ----------------------------------------------------------------- model choices (Haiku)

HAIKU = "openai/aws/claude-haiku-5-5"


def test_a_gateway_questioner_drops_the_vllm_route_it_does_not_use(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--questioner-model with a model not in self_hosted_models: the gateway route; the
    environment's vLLM base URL and adapter sha (the trained Questioner's) are cleared, so
    neither the client nor the probe nor run identity names them."""
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_BASE_URL", "http://127.0.0.1:8100/v1")
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_ADAPTER_SHA", "c33d3e6e")
    monkeypatch.setenv("PINQ_SEEK_SELF_HOSTED_MODELS", '["qwen3-8b-dpo"]')
    hosted = gate.gate_settings("synth", questioner_model="qwen3-8b-dpo")
    assert hosted.questioner_base_url and hosted.questioner_adapter_sha == "c33d3e6e"
    s = gate.gate_settings("synth", questioner_model=HAIKU, questioner_reasoning_effort="low")
    assert s.questioner_on_gateway
    assert (s.questioner_base_url, s.questioner_adapter_sha) == ("", "")
    assert s.questioner_reasoning_effort == "low"


def test_the_questioner_arm_is_explicit_run_identity(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    out = tmp_path / "runs"
    ids = {}
    for arm in ("trained", "prompted"):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), questioner_arm=arm)
        gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
        (d,) = [d for d in run_dirs(out) if d.name not in ids.values()]
        ids[arm] = d.name
        m = json.loads((d / "manifest.json").read_text())
        assert m["upstream_pins"]["seek_questioner_arm"] == arm
        assert m["arm_id"] == f"seek_inquirer_{arm}"
        assert m["prompt_hashes"]["inquirer_prompted"]  # the same prompt either way
    assert ids["trained"] != ids["prompted"]
    with pytest.raises(gate.GateError):
        plan_for(synth, tmp_path / "x", mode="plain_rag", questioner_arm="prompted")
    with pytest.raises(gate.GateError):
        plan_for(synth, tmp_path / "x", questioner_arm="tuned")


def test_model_choices_are_run_identity(synth: tuple[Path, Path], tmp_path: Path) -> None:
    plan, suite = plan_for(synth, tmp_path, n_tasks=1, seeds=(0,), answerer="attributed")
    s = gate.gate_settings(
        "synth",
        questioner_model=HAIKU,
        questioner_reasoning_effort="medium",
        answerer="attributed",
        answerer_model=HAIKU,
        attribution_model=HAIKU,
    )
    gate.run_gate(plan, suite, settings=s, llm_factory=Attributing(), allow_dirty=True)
    (d,) = run_dirs(tmp_path)
    pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
    assert pins["seek_answerer_model"] == pins["seek_attribution_model"] == HAIKU
    assert pins["seek_questioner_reasoning_effort"] == "medium"
    assert plan.describe(s)["models"]["attribution"] == HAIKU


def test_the_cli_takes_the_model_choices(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    base = ["--suite", "synth", "--out", str(tmp_path / "o"), "--corpus-dir", str(corpus)]
    base += ["--root", str(root), "--split", "", "--dry-run"]
    flags = ["--questioner-model", HAIKU, "--questioner-reasoning-effort", "low"]
    flags += ["--questioner-arm", "prompted", "--answerer", "attributed"]
    flags += ["--answerer-model", HAIKU, "--attribution-model", HAIKU]
    assert gate.main([*base, *flags], llm_factory=refuse) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["models"] == {
        "questioner": HAIKU,
        "questioner_adapter_sha": "",
        "drafter": "openai/aws/gpt-oss-120b",
        "answerer": HAIKU,
        "attribution": HAIKU,
    }
    assert got["questioner_arm"] == "prompted" and got["arm_id"] == "seek_inquirer_prompted"
    assert got["reasoning_effort"]["questioner"] == "low"


# ----------------------------------------------------------------- the citing template


def test_the_citing_template_is_run_identity(synth: tuple[Path, Path], tmp_path: Path) -> None:
    from pinq_service.answerer import TEMPLATES

    out = tmp_path / "runs"
    for name in ("citing_v1", "citing_v2"):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), answerer="citing")
        s = gate.gate_settings(
            "synth", questioner_model="fake-questioner", answerer="citing", answer_template=name
        )
        gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
    by = {}
    for d in run_dirs(out):
        m = json.loads((d / "manifest.json").read_text())
        by[m["upstream_pins"]["seek_answer_template"]] = m
    assert set(by) == {"citing_v1", "citing_v2"}
    for name, m in by.items():
        assert m["prompt_hashes"]["answerer"] == TEMPLATES[name].sha
        assert m["prompt_hashes"]["seek_answer_citing"] == TEMPLATES[name].sha


def test_a_frozen_gate_records_no_citing_template(synth: tuple[Path, Path], tmp_path: Path) -> None:
    run(synth, tmp_path / "runs", n_tasks=1, seeds=(0,))
    (d,) = run_dirs(tmp_path / "runs")
    pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
    assert pins["seek_answer_template"] == "n/a"


def test_the_gate_cli_takes_the_answer_template(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    argv = ["--suite", "synth", "--n-tasks", "1", "--seeds", "0", "--out", str(tmp_path / "o")]
    argv += ["--corpus-dir", str(corpus), "--root", str(root), "--dry-run", "--answerer", "citing"]
    assert gate.main([*argv, "--answer-template", "citing_v1"], llm_factory=refuse) == 0
    assert json.loads(capsys.readouterr().out)["answer_template"] == "citing_v1"
    assert gate.main(argv, llm_factory=refuse) == 0
    assert json.loads(capsys.readouterr().out)["answer_template"] == "citing_v2"


class AbstainingAnswer(Factory):
    """A frozen answer that is one world claim and one abstention."""

    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = super().__call__(ledger)
        llm.script["answerer"] = lambda p: (
            "The final value is V000. The evidence does not state the other value."
        )
        llm.script["attributor"] = attr.cite_all("E1")
        return llm


def test_abstentions_are_counted_and_left_out_of_the_world_claim_coverage(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,), answerer="attributed")
    s = gate.gate_settings("synth", questioner_model="q", answerer="attributed")
    summary = gate.run_gate(
        plan, suite, settings=s, llm_factory=AbstainingAnswer(), allow_dirty=True
    )
    att = summary["attribution"]
    assert att["claims"] == {
        "total": 2,
        "world": 1,
        "cited": 1,
        "unsupported": 0,
        "unresolved": 0,
        "abstention": 1,
    }
    assert att["mean_claim_coverage_verified"] == 1.0 and att["mean_abstention_share"] == 0.5
    assert att["mean_claim_coverage_verified_all_sentences"] == 0.5
    (d,) = run_dirs(tmp_path / "runs")
    side = json.loads((d / gate.SIDECAR).read_text())
    assert side["answer_text"] == (
        "The final value is V000 [E1]. The evidence does not state the other value."
    )
    assert [c["status"] for c in side["attribution_claims"]] == ["cited", "abstention"]
    status = json.loads((d / "status.json").read_text())
    assert status["seek_attribution_n_abstentions"] == 1


class VerdictFirst(Factory):
    """StrategyQA's shape: a bare verdict, then the claim, which alone is attributed."""

    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = super().__call__(ledger)
        llm.script["answerer"] = lambda p: "No. The final value is V000."
        llm.script["attributor"] = attr.cite_all("E1")
        return llm


def test_claim_coverage_leaves_out_the_bare_verdict(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,), answerer="attributed")
    s = gate.gate_settings("synth", questioner_model="q", answerer="attributed")
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=VerdictFirst(), allow_dirty=True)
    att = summary["attribution"]
    assert att["mean_coverage"] == 0.5 and att["mean_claim_coverage"] == 1.0
    assert att["verdicts_inherited"] == 1
    (d,) = run_dirs(tmp_path / "runs")
    side = json.loads((d / gate.SIDECAR).read_text())
    assert side["answer_text"] == "No [E1]. The final value is V000 [E1]."
    out = json.loads((d / "outcome.json").read_text())
    assert out["answer"]["text"] == "No. The final value is V000."  # scored text: the frozen


class VerdictOnly(Factory):
    def __call__(self, ledger: BudgetLedger) -> FakeLLM:
        llm = super().__call__(ledger)
        llm.script["answerer"] = lambda p: "No."
        llm.script["attributor"] = lambda p: json.dumps(
            {"attributions": [{"sentence": 1, "labels": []}]}
        )
        return llm


def test_an_answer_without_a_claim_is_counted_not_averaged(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,), answerer="attributed")
    s = gate.gate_settings("synth", questioner_model="q", answerer="attributed")
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=VerdictOnly(), allow_dirty=True)
    att = summary["attribution"]
    assert att["mean_coverage"] == 0.0 and att["mean_claim_coverage"] is None
    assert att["units_without_claims"] == 1 and att["failed"] == 0


# ----------------------------------------------------------------- a gateway Questioner's policy


def test_the_questioner_policy_is_run_identity_and_re_asks_are_recorded(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    class Prose(Factory):
        """A gateway Questioner that opens with prose once per unit (then the script)."""

        def __call__(self, ledger: BudgetLedger) -> FakeLLM:
            llm = super().__call__(ledger)
            script = llm.script["inquirer"]
            first = [True]

            def inquirer(p: str) -> str:
                if first[0]:
                    first[0] = False
                    return "The final value is V000."
                return script(p) if callable(script) else script.pop(0)

            llm.script["inquirer"] = inquirer
            return llm

    out = tmp_path / "runs"
    for mode in ("on", "off"):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), questioner_arm="prompted")
        s = gate.gate_settings(
            "synth",
            questioner_model=HAIKU,
            questioner_json_mode=mode,
            questioner_reask=mode == "on",
        )
        summary = gate.run_gate(plan, suite, settings=s, llm_factory=Prose(), allow_dirty=True)
        assert summary["questioner_reasks"]["total"] == (1 if mode == "on" else 0)
        assert summary["questioner_reasks"]["skipped"] == 0
    by = {}
    for d in run_dirs(out):
        pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
        by[pins["seek_questioner_json_mode"]] = (d, pins)
    assert set(by) == {"on", "off"}
    d, pins = by["on"]
    assert pins["seek_questioner_reask"] == "on"
    assert pins["seek_questioner_reasoning_effort"] == "low"  # auto, on the gateway
    status = json.loads((d / "status.json").read_text())
    assert status["seek_questioner_reasks"] == 1 and status["spent"]["questioner_reasks"] == 1
    assert status["seek_questioner_reasks_skipped"] == 0
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines()]
    assert sum(c["actor"] == "inquirer" for c in calls) >= 2  # the re-ask is a recorded call
    off, off_pins = by["off"]
    assert off_pins["seek_questioner_reask"] == "off"
    assert json.loads((off / "status.json").read_text())["seek_questioner_reasks"] == 0


def test_the_trained_questioner_records_no_json_mode(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    s = gate.gate_settings(
        "synth", questioner_model="q8b", self_hosted_models=("q8b",), questioner_base_url="http://v"
    )
    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,))
    gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
    (d,) = run_dirs(tmp_path / "runs")
    pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
    assert pins["seek_questioner_json_mode"] == "off" and pins["seek_questioner_reask"] == "off"
    assert pins["seek_questioner_reasoning_effort"] == "none"


def test_a_profile_is_in_run_identity_and_custom_adds_no_pin(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """PINQ_SEEK_PROFILE shapes every role's defaults, so a run under a profile carries it
    (`seek_profile`, and the config sha); with no profile (custom) the pins are those of
    every earlier gate run, so their run ids do not move."""
    out = tmp_path / "runs"
    for profile in ("custom", "gateway"):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), questioner_arm="prompted")
        s = gate.gate_settings("synth", profile=profile, questioner_model=HAIKU)
        gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
        assert ("profile" in plan.describe(s)) is (profile != "custom")
    pins = [json.loads((d / "manifest.json").read_text())["upstream_pins"] for d in run_dirs(out)]
    assert sorted(p.get("seek_profile", "-") for p in pins) == ["-", "gateway"]


CUSTOM_PIN_KEYS = {
    # every upstream pin of a custom (no-profile) qd run, as before profiles existed
    "seek_answer_template",
    "seek_answerer_mode",
    "seek_answerer_model",
    "seek_answerer_reasoning_effort",
    "seek_attribution_model",
    "seek_attributor_reasoning_effort",
    "seek_context_grounding",
    "seek_context_grounding_max_asks",
    "seek_context_sha",
    "seek_context_variant",
    "seek_corpus",
    "seek_deadline_ms",
    "seek_drafter_reasoning_effort",
    "seek_gate_config_sha",
    "seek_grounding_version",
    "seek_harness",
    "seek_instructions",
    "seek_instructions_template_sha",
    "seek_llm_max_attempts",
    "seek_llm_retry_initial_wait_s",
    "seek_llm_timeout_s",
    "seek_mode",
    "seek_plain_rag_k",
    "seek_questioner_arm",
    "seek_questioner_json_mode",
    "seek_questioner_reask",
    "seek_questioner_reasoning_effort",
    "seek_repeat_allowance",
    "seek_router_reasoning_effort",
    "seek_template",
    "seek_union_sha",
    "suite_version",
}


def _clean_profile_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(k)


def test_custom_gate_runs_keep_the_pins_and_efforts_they_had(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No profile: the gate fixes drafter/answerer/router effort none (the recipe's) and its
    pins are exactly the pre-profile set, so no earlier run id moves."""
    _clean_profile_env(monkeypatch)
    s = gate.gate_settings("synth", questioner_model="fake-questioner")
    assert (s.drafter_reasoning_effort, s.answerer_reasoning_effort) == ("none", "none")
    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,))
    gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
    (d,) = run_dirs(tmp_path / "runs")
    pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
    assert set(pins) == CUSTOM_PIN_KEYS
    assert not {"profile", "profile_overrides"} & set(plan.describe(s))


def test_a_profile_supplies_the_efforts_the_gate_would_otherwise_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review A: under PINQ_SEEK_PROFILE=gateway the gate's own effort none must not win over
    the profile; the environment's vLLM route (the trained Questioner's) is dropped."""
    _clean_profile_env(monkeypatch)
    monkeypatch.setenv("PINQ_SEEK_PROFILE", "gateway")
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_BASE_URL", "http://127.0.0.1:8100/v1")
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_ADAPTER_SHA", "c33d3e6e")
    s = gate.gate_settings("synth", answerer="citing")
    assert s.profile == "gateway" and s.questioner_model == HAIKU
    assert (s.drafter_reasoning_effort, s.answerer_reasoning_effort) == ("low", "low")
    assert s.router_reasoning_effort == "none" and s.questioner_effort == "low"
    assert s.questioner_json and not s.questioner_base_url and not s.questioner_adapter_sha
    assert s.profile_overrides() == {}
    # an explicit flag still wins, and says so
    s = gate.gate_settings("synth", drafter_reasoning_effort="none")
    assert s.drafter_reasoning_effort == "none"
    assert s.profile_overrides() == {"drafter_reasoning_effort": "none"}


def test_a_profile_run_records_what_differs_from_the_profile(
    synth: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clean_profile_env(monkeypatch)
    out = tmp_path / "runs"
    for effort in ("low", "none"):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), questioner_arm="prompted")
        s = gate.gate_settings("synth", profile="gateway", drafter_reasoning_effort=effort)
        gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
    by = {}
    for d in run_dirs(out):
        pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
        by[pins["seek_drafter_reasoning_effort"]] = pins
    assert by["low"]["seek_profile_overrides"] == ""
    assert by["none"]["seek_profile_overrides"] == "drafter_reasoning_effort=none"


def test_the_gate_cli_runs_a_profile_and_says_what_resolved(
    synth: tuple[Path, Path],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clean_profile_env(monkeypatch)
    root, corpus = synth
    argv = ["--suite", "synth", "--n-tasks", "1", "--seeds", "0", "--out", str(tmp_path / "o")]
    argv += ["--corpus-dir", str(corpus), "--root", str(root), "--dry-run", "--profile", "gateway"]
    argv += ["--answerer", "citing", "--instructions", "generic"]
    assert gate.main(argv, llm_factory=refuse) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["profile"] == "gateway" and got["profile_overrides"] == {}
    assert got["models"]["questioner"] == HAIKU
    assert got["questioner_arm"] == "prompted"  # a gateway Questioner is the prompted arm
    assert got["reasoning_effort"]["drafter"] == got["reasoning_effort"]["answerer"] == "low"
    assert got["reasoning_effort"]["questioner"] == "low"
    assert got["questioner_policy"] == {"json_mode": True, "reask": True}
    assert got["deadline_ms"] == 300000  # the gate's, comparable with every earlier gate
    # the trained arm with a gateway Questioner would mislabel the run: refused
    assert gate.main([*argv, "--questioner-arm", "trained"], llm_factory=refuse) == 2
    assert "prompted" in capsys.readouterr().err
    # plain_rag has no Questioner: the RAG baseline keeps its arm id under the profile
    assert gate.main([*argv, "--mode", "plain_rag"], llm_factory=refuse) == 0
    rag = json.loads(capsys.readouterr().out)
    assert rag["questioner_arm"] == "trained" and rag["profile"] == "gateway"


def test_the_gate_cli_takes_the_questioner_json_mode(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    argv = ["--suite", "synth", "--n-tasks", "1", "--seeds", "0", "--out", str(tmp_path / "o")]
    argv += ["--corpus-dir", str(corpus), "--root", str(root), "--dry-run"]
    argv += ["--questioner-model", HAIKU, "--questioner-arm", "prompted"]
    for mode, want in (("off", False), ("on", True), ("auto", True)):
        assert gate.main([*argv, "--questioner-json-mode", mode], llm_factory=refuse) == 0
        got = json.loads(capsys.readouterr().out)
        assert got["questioner_policy"]["json_mode"] is want
    assert gate.main(argv, llm_factory=refuse) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["questioner_policy"] == {"json_mode": True, "reask": True}
    assert got["reasoning_effort"]["questioner"] == "low"


# ----------------------------------------------------------------- review fix: plain_rag identity


def test_grounding_and_the_questioner_policy_never_re_key_plain_rag(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """plain_rag never grounds and has no Questioner: toggling either setting leaves its
    upstream pins and config sha, hence its run ids, unchanged."""
    out = tmp_path / "runs"
    for grounding, json_mode in ((True, "auto"), (False, "off")):
        plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), mode="plain_rag")
        s = gate.gate_settings(
            "synth",
            questioner_model="fake-questioner",
            context_grounding=grounding,
            questioner_json_mode=json_mode,
        )
        gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
    (d,) = run_dirs(out)  # one run id: the second invocation resumed the first
    pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
    assert not any("grounding" in k or "json_mode" in k or "reask" in k for k in pins)


def test_pooled_coverages_count_failed_attributions_as_zero() -> None:
    """Review C: a failed attribution has no coverage, so it leaves the MEANS; the pooled
    ratios keep its world claims (known from the sentence split) with 0 verified and 0
    disclosed, so failures cannot raise the number a rule reads."""

    def row(failed: bool, world: int, cited: int, unsupported: int) -> dict[str, Any]:
        cov = None if failed else 1.0
        return {
            "seek_attribution_failed": failed,
            "seek_attribution_coverage": cov,
            "seek_attribution_claim_coverage": cov,
            "seek_attribution_claim_coverage_verified": None if failed else cited / world,
            "seek_attribution_claim_supported_or_disclosed": (
                None if failed else (cited + unsupported) / world
            ),
            "seek_attribution_claims_total": world,
            "seek_attribution_claims_world": world,
            "seek_attribution_claims_cited": cited,
            "seek_attribution_claims_unsupported": unsupported,
            "seek_attribution_claims_unresolved": world - cited - unsupported,
        }

    summary = gate._attribution_summary(
        [row(False, 2, 2, 0), row(False, 2, 1, 1), row(True, 4, 0, 0)]
    )
    assert summary["mean_claim_coverage_verified"] == 0.75  # failures leave the mean
    assert summary["mean_claim_supported_or_disclosed"] == 1.0
    assert summary["pooled_claim_coverage_verified"] == 0.375  # 3 / 8
    assert summary["pooled_claim_supported_or_disclosed"] == 0.5  # 4 / 8
    assert summary["failed"] == 1


def test_a_failed_attribution_still_records_its_world_claims(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    class Failing(Factory):
        def __call__(self, ledger: BudgetLedger) -> FakeLLM:
            llm = super().__call__(ledger)
            llm.script["answerer"] = lambda p: "The final values are V000. And V011."
            llm.script["attributor"] = lambda p: "no json here"
            return llm

    plan, suite = plan_for(synth, tmp_path / "runs", n_tasks=1, seeds=(0,), answerer="attributed")
    s = gate.gate_settings("synth", questioner_model="q", answerer="attributed")
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=Failing(), allow_dirty=True)
    att = summary["attribution"]
    assert att["failed"] == 1 and att["mean_claim_coverage_verified"] is None
    assert att["claims"]["world"] == 2 and att["pooled_claim_coverage_verified"] == 0.0
    assert att["pooled_claim_supported_or_disclosed"] == 0.0


def test_plain_rag_bounds_the_attribution_re_ask_as_the_driver_does(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """Review D: the plain_rag answerer gets the unit's own time left (deadline +
    answer_grace_s from the unit's start) and the turn estimate, so a re-ask with no time
    left is skipped there too."""
    plan, suite = plan_for(
        synth, tmp_path / "runs", n_tasks=1, seeds=(0,), answerer="attributed", mode="plain_rag"
    )
    plan = dataclasses.replace(plan, deadline_ms=1)  # all the time is gone before the answer
    s = gate.gate_settings("synth", questioner_model="q", answerer="attributed", answer_grace_s=0.0)
    summary = gate.run_gate(plan, suite, settings=s, llm_factory=Attributing(), allow_dirty=True)
    assert summary["attribution"]["reasks"] == {"sent": 0, "skipped": 1, "failed": 0}
