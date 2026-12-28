"""Gate 2 (gate.py --context-file): the GATE-SIDE half. It reads only the file the gold-side
builder wrote (scripts/seek/build_contexts.py) and renders each task's context exactly as
production renders a request's context.

What is pinned: the file is refused unless every line is exactly {suite, task_id, context,
variant}, one variant, one row per task, every planned task covered, no canary prefix; the
context reaches the Questioner, the Drafter's draft prompt and the Answerer through `compiler.render_instructions`
(the seek-instr template), identical to `compiler.compile` for the same request; the request
carries it; the variant and the unit's context sha256 are run identity; the gate never
imports the builder or pi_eval while running with a context file.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from scripts.seek import gate
from tests.seek.test_gate_smoke import Factory, plan_for, run_dirs, settings

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def synth(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    from pi_eval.build.synth_build import build  # test-side only: the gate never imports it

    root = tmp_path_factory.mktemp("gate2ctx")
    corpus, _gold, _ = build(n_tasks=12, n_facets=2, depth=2, seed=11, root=root)
    return root, corpus.parent


def write_contexts(
    path: Path, tasks: Any, variant: str = "helpful", suite: str = "synth", **extra: Any
) -> Path:
    rows = [
        {
            "suite": suite,
            "task_id": t,
            "context": f"I read that record {t} matters.",
            "variant": variant,
            **extra,
        }
        for t in tasks
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def tasks_of(synth: tuple[Path, Path], tmp_path: Path, n: int = 2) -> tuple[str, ...]:
    plan, _ = plan_for(synth, tmp_path, n_tasks=n, seeds=(0,))
    return plan.task_ids


def test_a_context_file_is_read_with_its_variant_and_sha(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    tasks = tasks_of(synth, tmp_path)
    f = write_contexts(tmp_path / "c.jsonl", tasks)
    plan, _ = plan_for(
        synth, tmp_path, n_tasks=2, seeds=(0,), instructions="generic", context_file=f
    )
    assert plan.contexts is not None and plan.contexts.variant == "helpful"
    assert plan.context_of(tasks[0]) == f"I read that record {tasks[0]} matters."
    d = plan.describe()["context"]
    import hashlib

    assert d == {
        "variant": "helpful",
        "file_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
        "rows": 2,
    }


@pytest.mark.parametrize(
    "bad, match",
    [
        ("extra_key", "exactly the keys"),
        ("two_variants", "one variant"),
        ("unknown_variant", "one variant"),
        ("duplicate", "two contexts"),
        ("missing_task", "no context for 1 planned"),
        ("canary", "canary"),
        ("empty", "non-empty"),
        ("too_long", "non-empty"),
        ("not_json", "not JSON"),
        ("suite_instructions", "--instructions generic"),
    ],
)
def test_a_bad_context_file_is_refused(
    synth: tuple[Path, Path], tmp_path: Path, bad: str, match: str
) -> None:
    tasks = tasks_of(synth, tmp_path)
    f = tmp_path / "c.jsonl"
    instructions = "generic"
    if bad == "extra_key":
        write_contexts(f, tasks, gold_uid="x")
    elif bad == "two_variants":
        write_contexts(f, tasks)
        with f.open("a") as h:
            h.write(
                json.dumps(
                    {"suite": "other", "task_id": "z", "context": "c", "variant": "misleading"}
                )
                + "\n"
            )
    elif bad == "unknown_variant":
        write_contexts(f, tasks, variant="sarcastic")
    elif bad == "duplicate":
        write_contexts(f, (*tasks, tasks[0]))
    elif bad == "missing_task":
        write_contexts(f, tasks[:1])
    elif bad in ("canary", "empty", "too_long"):
        text = {
            "canary": "see PINQCANARY_0123456789ABCDEF",
            "empty": "  ",
            "too_long": "x" * 16001,
        }[bad]
        f.write_text(
            "".join(
                json.dumps({"suite": "synth", "task_id": t, "context": text, "variant": "helpful"})
                + "\n"
                for t in tasks
            )
        )
    elif bad == "not_json":
        f.write_text("{not json\n")
    else:
        write_contexts(f, tasks)
        instructions = "suite"
    with pytest.raises(gate.GateError, match=match):
        plan_for(synth, tmp_path, n_tasks=2, seeds=(0,), instructions=instructions, context_file=f)


def test_the_context_renders_as_production_renders_it(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    from pinq_service import compiler

    tasks = tasks_of(synth, tmp_path, n=1)
    f = write_contexts(tmp_path / "c.jsonl", tasks)
    out = tmp_path / "runs"
    plan, suite = plan_for(
        synth, out, n_tasks=1, seeds=(0,), instructions="generic", context_file=f
    )
    (task,) = plan.task_ids
    view = gate.view_for(plan, suite, task)
    req = gate.seek_request(view, plan, plan.context_of(task))
    assert req.context == f"I read that record {task} matters."
    prod, version = compiler.compile(
        req,
        settings=settings(),
        run_id="r",
        corpus_id=view.corpus_id,
        corpus_hash=view.corpus_hash,
    )
    assert view.instructions == prod.instructions and version == "seek-instr-v4"
    assert "<<<CALLER_CONTEXT" in view.instructions and req.context in view.instructions
    # only the instructions differ from the research view
    import dataclasses

    assert dataclasses.replace(view, instructions="") == dataclasses.replace(
        suite.view(task), instructions=""
    )
    factory = Factory()
    summary = gate.run_gate(plan, suite, settings=settings(), llm_factory=factory, allow_dirty=True)
    assert summary["by_status"] == {"ok": 1}
    llm = factory.built[-1]
    for role in ("inquirer", "answerer"):
        assert llm.prompts[role] and all(req.context in p for p in llm.prompts[role]), role
    # the Drafter's draft prompt renders the instructions; its per-question prompt does not
    assert any(req.context in p for p in llm.prompts["drafter"])
    (d,) = run_dirs(out)
    side = json.loads((d / gate.SIDECAR).read_text())
    assert side["request_context_sha256"] == hashlib.sha256(req.context.encode()).hexdigest()


def test_the_variant_and_the_unit_s_context_are_run_identity(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    import hashlib

    tasks = tasks_of(synth, tmp_path, n=1)
    out = tmp_path / "runs"
    files = {
        "helpful": write_contexts(tmp_path / "h.jsonl", tasks),
        "misleading": write_contexts(tmp_path / "m.jsonl", tasks, variant="misleading"),
    }
    plan, suite = plan_for(synth, out, n_tasks=1, seeds=(0,), instructions="generic")
    gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    for f in files.values():
        plan, suite = plan_for(
            synth, out, n_tasks=1, seeds=(0,), instructions="generic", context_file=f
        )
        gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    # a changed context text, same variant: a new run too
    other = tmp_path / "h2.jsonl"
    other.write_text(f.read_text().replace("matters", "is key"))
    plan, suite = plan_for(
        synth, out, n_tasks=1, seeds=(0,), instructions="generic", context_file=other
    )
    gate.run_gate(plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    pins = [json.loads((d / "manifest.json").read_text())["upstream_pins"] for d in run_dirs(out)]
    assert len(pins) == 4
    assert sorted(p["seek_context_variant"] for p in pins) == sorted(
        ["none", "helpful", "misleading", "misleading"]
    )
    by_variant: dict[str, set[str]] = {}
    for p in pins:
        by_variant.setdefault(p["seek_context_variant"], set()).add(p["seek_context_sha"])
    assert by_variant["none"] == {""}
    want = hashlib.sha256(f"I read that record {tasks[0]} matters.".encode()).hexdigest()
    assert want in by_variant["helpful"]
    assert len(by_variant["misleading"]) == 2  # the same variant, two texts: two shas


def test_the_dry_run_shows_the_context_file(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    tasks = tasks_of(synth, tmp_path)
    f = write_contexts(tmp_path / "c.jsonl", tasks, variant="irrelevant")
    argv = ["--suite", "synth", "--n-tasks", "2", "--seeds", "0", "--out", str(tmp_path / "o")]
    argv += ["--corpus-dir", str(corpus), "--root", str(root), "--dry-run"]
    argv += ["--instructions", "generic", "--context-file", str(f)]
    assert gate.main(argv, llm_factory=lambda ledger: None) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["context"]["variant"] == "irrelevant" and plan["context"]["rows"] == 2
    assert gate.main([*argv[:-4], "--context-file", str(f)], llm_factory=lambda ledger: None) == 2


def test_the_gate_reads_a_built_file_without_gold_or_the_builder(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    """The builder runs in its own gold-side process; the gate, in a process without
    PI_GOLD_ROOT, runs a unit on the built file and never imports pi_eval or the builder."""
    root, corpus = synth
    env = {k: v for k, v in os.environ.items() if k != "PI_GOLD_ROOT"}
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    ctx = tmp_path / "ctx"
    built = subprocess.run(
        [
            sys.executable,
            str(REPO / "scripts" / "seek" / "build_contexts.py"),
            "--suite",
            "synth",
            "--out-dir",
            str(ctx),
            "--n-tasks",
            "1",
            "--root",
            str(root),
            "--corpus-dir",
            str(corpus),
            "--gold-root",
            str(root / "data" / "gold"),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr[-2000:]
    code = f"""
import sys
from pathlib import Path
from scripts.seek import gate
from tests.seek.test_gate_smoke import Factory
plan, suite = gate.make_plan("synth", out=Path({str(tmp_path / "runs")!r}),
    corpus={str(corpus)!r}, root=Path({str(root)!r}), n_tasks=1, seeds=(0,),
    instructions="generic", context_file=Path({str(ctx / "synth.misleading.jsonl")!r}))
s = gate.run_gate(plan, suite, settings=gate.gate_settings("synth", questioner_model="q"),
    llm_factory=Factory(), allow_dirty=True)
assert s["by_status"] == {{"ok": 1}}, s
mods = {{m.split(".")[0] for m in sys.modules}} & {{"pi_eval", "pinq_train"}}
print(sorted(mods | ({{"builder"}} if "scripts.seek.build_contexts" in sys.modules else set())))
"""
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr[-3000:]
    assert out.stdout.strip().splitlines()[-1] == "[]"


# ----------------------------------------------------------------- --exclude-task (gate 2)


def _built_record(path: Path, excluded: list[str], suite: str = "synth") -> None:
    """The sibling build.json the builder writes, reduced to the key the gate reads."""
    (path.parent / f"{suite}.build.json").write_text(json.dumps({"excluded_tasks": excluded}))


def test_exclude_task_drops_the_task_on_every_arm_and_is_run_identity(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    full = tasks_of(synth, tmp_path, n=3)
    drop = full[1]
    plain, _ = plan_for(synth, tmp_path, n_tasks=3, seeds=(0,), exclude_tasks=[drop])
    assert plain.task_ids == (full[0], full[2]) and plain.excluded_tasks == (drop,)
    assert plain.describe()["excluded_tasks"] == [drop]
    ctx = write_contexts(tmp_path / "c.jsonl", plain.task_ids)
    _built_record(ctx, [drop])
    withctx, suite = plan_for(
        synth,
        tmp_path / "runs",
        n_tasks=3,
        seeds=(0,),
        instructions="generic",
        context_file=ctx,
        exclude_tasks=[drop],
    )
    assert withctx.task_ids == plain.task_ids  # identical task set, with and without a context
    assert withctx.contexts is not None and drop not in withctx.contexts.by_task
    summary = gate.run_gate(
        withctx, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True
    )
    assert summary["excluded_tasks"] == [drop]
    assert summary["plan"]["excluded_tasks"] == [drop] and summary["units"] == 2
    pins = [
        json.loads((d / "manifest.json").read_text())["upstream_pins"]
        for d in run_dirs(tmp_path / "runs")
    ]
    assert pins and all(p["seek_excluded_tasks"] == drop for p in pins)
    # no exclusion, no pin: existing run identities are unmoved
    base, suite = plan_for(synth, tmp_path / "base", n_tasks=1, seeds=(0,))
    gate.run_gate(base, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True)
    (d,) = run_dirs(tmp_path / "base")
    assert (
        "seek_excluded_tasks" not in json.loads((d / "manifest.json").read_text())["upstream_pins"]
    )


def test_exclude_task_must_name_a_selected_task(synth: tuple[Path, Path], tmp_path: Path) -> None:
    with pytest.raises(gate.GateError, match="not among the 2 selected"):
        plan_for(synth, tmp_path, n_tasks=2, seeds=(0,), exclude_tasks=["nope"])


@pytest.mark.parametrize(
    "built_with, gate_with",
    [([], ["drop"]), (["drop"], []), (["drop"], ["other"])],
)
def test_a_context_file_built_with_other_exclusions_is_refused(
    synth: tuple[Path, Path], tmp_path: Path, built_with: list[str], gate_with: list[str]
) -> None:
    tasks = tasks_of(synth, tmp_path, n=3)
    names = {"drop": tasks[1], "other": tasks[2]}
    built = [names[n] for n in built_with]
    gated = [names[n] for n in gate_with]
    f = write_contexts(tmp_path / "c.jsonl", [t for t in tasks if t not in built])
    _built_record(f, built)
    with pytest.raises(gate.GateError):
        plan_for(
            synth,
            tmp_path,
            n_tasks=3,
            seeds=(0,),
            instructions="generic",
            context_file=f,
            exclude_tasks=gated,
        )


def test_the_exclusion_mismatch_names_both_sets(synth: tuple[Path, Path], tmp_path: Path) -> None:
    tasks = tasks_of(synth, tmp_path, n=3)
    f = write_contexts(tmp_path / "c.jsonl", [tasks[0], tasks[1]])
    _built_record(f, [tasks[1]])
    with pytest.raises(gate.GateError, match="built with --exclude-task") as e:
        plan_for(
            synth,
            tmp_path,
            n_tasks=3,
            seeds=(0,),
            instructions="generic",
            context_file=f,
            exclude_tasks=[tasks[2]],
        )
    assert tasks[1] in str(e.value) and tasks[2] in str(e.value)


def test_a_row_for_an_excluded_task_is_refused_even_without_a_build_record(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    tasks = tasks_of(synth, tmp_path, n=3)
    f = write_contexts(tmp_path / "c.jsonl", tasks)  # no build.json beside it
    with pytest.raises(gate.GateError, match="row for excluded task"):
        plan_for(
            synth,
            tmp_path,
            n_tasks=3,
            seeds=(0,),
            instructions="generic",
            context_file=f,
            exclude_tasks=[tasks[1]],
        )


def test_the_gate_cli_takes_exclude_task_repeatably() -> None:
    a = gate.parser().parse_args(
        ["--suite", "synth", "--out", "o", "--exclude-task", "a", "--exclude-task", "b"]
    )
    assert a.exclude_task == ["a", "b"]


# ----------------------------------------------------------------- context grounding


def _titled_contexts(path: Path, tasks: Any) -> Path:
    rows = [
        {
            "suite": "synth",
            "task_id": t,
            "context": f"Record {t}\nI read that record {t} matters.",
            "variant": "helpful",
        }
        for t in tasks
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_with_context_the_gate_runs_the_grounding_ask_and_records_it(
    synth: tuple[Path, Path], tmp_path: Path
) -> None:
    from pinq_service.grounding import GROUNDING_RATIONALE, GROUNDING_VERSION

    tasks = tasks_of(synth, tmp_path, n=1)
    f = _titled_contexts(tmp_path / "c.jsonl", tasks)
    out = tmp_path / "runs"
    plan, suite = plan_for(
        synth, out, n_tasks=1, seeds=(0,), instructions="generic", context_file=f
    )
    summary = gate.run_gate(
        plan, suite, settings=settings(), llm_factory=Factory(), allow_dirty=True
    )
    assert summary["by_status"] == {"ok": 1}
    assert summary["grounding_asks"] == {"total": 1, "units": 1}
    assert summary["plan"]["context_grounding"] == {
        "enabled": True,
        "max_asks": 1,
        "version": GROUNDING_VERSION,
    }
    (d,) = run_dirs(out)
    pins = json.loads((d / "manifest.json").read_text())["upstream_pins"]
    assert pins["seek_context_grounding"] == "on"
    assert pins["seek_context_grounding_max_asks"] == "1"
    assert pins["seek_grounding_version"] == GROUNDING_VERSION
    status = json.loads((d / "status.json").read_text())
    assert status["seek_grounding_asks"] == 1
    first = json.loads((d / "turns.jsonl").read_text().splitlines()[0])
    assert first["question"] == f"Record {tasks[0]}"
    assert first["rationale"] == GROUNDING_RATIONALE
    side = json.loads((d / gate.SIDECAR).read_text())
    assert side["seek_grounding"]["asks"] == 1


def test_context_grounding_off_is_another_run(synth: tuple[Path, Path], tmp_path: Path) -> None:
    tasks = tasks_of(synth, tmp_path, n=1)
    f = _titled_contexts(tmp_path / "c.jsonl", tasks)
    out = tmp_path / "runs"
    for grounding in (True, False):
        plan, suite = plan_for(
            synth, out, n_tasks=1, seeds=(0,), instructions="generic", context_file=f
        )
        s = gate.gate_settings(
            "synth", questioner_model="fake-questioner", context_grounding=grounding
        )
        gate.run_gate(plan, suite, settings=s, llm_factory=Factory(), allow_dirty=True)
    by = {
        json.loads((d / "manifest.json").read_text())["upstream_pins"]["seek_context_grounding"]: d
        for d in run_dirs(out)
    }
    assert set(by) == {"on", "off"}
    assert json.loads((by["off"] / "status.json").read_text())["seek_grounding_asks"] == 0
    first = json.loads((by["off"] / "turns.jsonl").read_text().splitlines()[0])
    assert first["question"] != f"Record {tasks[0]}"


def test_the_gate_cli_takes_context_grounding(
    synth: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, corpus = synth
    argv = ["--suite", "synth", "--n-tasks", "1", "--seeds", "0", "--out", str(tmp_path / "o")]
    argv += ["--corpus-dir", str(corpus), "--root", str(root), "--dry-run"]
    for flag, want in (("off", False), ("on", True)):
        assert gate.main([*argv, "--context-grounding", flag], llm_factory=lambda ledger: None) == 0
        assert json.loads(capsys.readouterr().out)["context_grounding"]["enabled"] is want
    assert gate.main(argv, llm_factory=lambda ledger: None) == 0  # default: the Settings value
    assert json.loads(capsys.readouterr().out)["context_grounding"]["enabled"] is True
    with pytest.raises(SystemExit):
        gate.parser().parse_args([*argv, "--context-grounding", "maybe"])
