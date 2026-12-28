"""scripts/seek/compare.py: gate 1 is compared with the recipe on the identical units, with a
sensitivity row for the exclusions and a row without the repeat guard's units."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from scripts.seek import compare

duckdb = pytest.importorskip("duckdb")


def index(statuses: dict[tuple[str, int], tuple[str, str]]) -> list[dict[str, Any]]:
    return [
        {"task_id": t, "seed": s, "status": st, "seek_stop_cause": cause, "run_id": f"{t}-{s}"}
        for (t, s), (st, cause) in sorted(statuses.items())
    ]


UNITS = {(f"t{i}", s): ("ok", "done") for i in range(10) for s in (0, 1)}


def test_the_primary_row_uses_only_the_gate_s_ok_units() -> None:
    statuses = dict(UNITS) | {("t0", 0): ("error", "deadline"), ("t1", 1): ("ok", "repeat_guard")}
    gate = {u: {"dwr": 1.0} for u, (st, _) in statuses.items() if st == "ok"}
    # The recipe scores 1.0 everywhere but on t0/0, the unit the gate excluded: on the
    # identical set the recipe's mean is 1.0, on its full set it would be lower.
    recipe = {u: {"dwr": 1.0} for u in statuses} | {("t0", 0): {"dwr": 0.0}}
    out = compare.compare_suite("musique", index(statuses), gate, recipe)
    m = out["metrics"]["dwr"]
    assert (out["units"], out["ok"], out["excluded"], out["repeat_guard"]) == (20, 19, 1, 1)
    assert m["primary"]["n"] == 19 and m["primary"]["recipe"] == 1.0 and m["primary"]["within"]
    assert m["sensitivity"]["n"] == 20 and m["sensitivity"]["gate"] == 0.95
    assert m["no_repeat"]["n"] == 18
    assert out["passes"] is True


def test_a_gate_mean_outside_the_recipe_interval_fails() -> None:
    gate = {u: {"task_success": 0.0} for u in UNITS}
    recipe = {u: {"task_success": 1.0 if u[0] < "t8" else 0.0} for u in UNITS}
    out = compare.compare_suite("wiki2", index(UNITS), gate, recipe)
    primary = out["metrics"]["task_success"]["primary"]
    assert primary["gate"] == 0.0 and primary["within"] is False and out["passes"] is False


def test_a_unit_the_recipe_never_ran_is_refused() -> None:
    gate = {u: {"dwr": 1.0} for u in UNITS}
    recipe = {u: {"dwr": 1.0} for u in UNITS if u != ("t3", 1)}
    with pytest.raises(compare.CompareError, match="no run"):
        compare.compare_suite("musique", index(UNITS), gate, recipe)


def test_the_interval_resamples_tasks() -> None:
    values = {(f"t{i}", s): float(i % 2) for i in range(10) for s in (0, 1)}
    lo, hi = compare.bootstrap_ci(values) or (None, None)
    assert lo is not None and hi is not None and 0.1 <= lo < 0.5 < hi <= 0.9
    assert compare.bootstrap_ci({}) is None


def _write_side(root: Path, *, arm: str, scorer: str, value: float, model: str) -> None:
    root.mkdir(parents=True)
    con = duckdb.connect()
    rows = [(f"{arm}-{t}-{s}", arm, "musique", t, s) for t, s in UNITS]
    con.execute(
        "CREATE TABLE runs AS SELECT * FROM (VALUES "
        + ", ".join(
            f"('{r}', '{a}', '{su}', '{t}', {s}, 'ok', 'test', FALSE, FALSE, 'g')"
            for r, a, su, t, s in rows
        )
        + ") v(run_id, arm_id, suite_id, task_id, seed, status, split, dirty, is_dev_run, "
        "grid_name)"
    )
    con.execute(
        "CREATE TABLE calls AS SELECT * FROM (VALUES "
        + ", ".join(f"('{r[0]}', 'inquirer', '{model}')" for r in rows)
        + ") v(run_id, actor, model)"
    )
    con.execute(
        "CREATE TABLE scores AS SELECT * FROM (VALUES "
        + ", ".join(f"('{r[0]}', 'dwr', {value}, '{scorer}', 'v1')" for r in rows)
        + ") v(run_id, metric_name, value, scorer_hash, graph_version)"
    )
    for t in ("runs", "calls", "scores"):
        con.execute(f"COPY {t} TO '{root / (t + '.parquet')}' (FORMAT PARQUET)")


def test_main_compares_parquet_sides_and_refuses_two_scorers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "gate_runs"
    runs.mkdir()
    (runs / "_gate1_units.musique.json").write_text(json.dumps(index(UNITS)))
    (runs / "_gate1_summary.musique.json").write_text(json.dumps({"readable": True}))
    _write_side(tmp_path / "g", arm=compare.GATE_ARM, scorer="S", value=0.8, model="q")
    _write_side(tmp_path / "r", arm=compare.RECIPE_ARM, scorer="S", value=0.8, model="q")
    _write_side(tmp_path / "r2", arm=compare.RECIPE_ARM, scorer="OLD", value=0.8, model="q")
    args = ["--gate-runs", str(runs), "--gate-parquet", str(tmp_path / "g")]
    args += ["--recipe-inquirer", "q"]
    assert compare.main([*args, "--recipe-parquet", str(tmp_path / "r")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passes"] is True
    assert report["suites"]["musique"]["metrics"]["dwr"]["primary"]["n"] == 20
    assert compare.main([*args, "--recipe-parquet", str(tmp_path / "r2")]) == 2
    assert "scorer" in capsys.readouterr().err
    (runs / "_gate1_summary.musique.json").write_text(json.dumps({"readable": False}))
    assert compare.main([*args, "--recipe-parquet", str(tmp_path / "r")]) == 2


# ----------------------------------------------------------------- A vs B (two gate roots)


def _root(
    tmp_path: Path,
    name: str,
    values: dict[tuple[str, int], float],
    *,
    excluded: frozenset[tuple[str, int]] = frozenset(),
    scorer: str = "S",
    metrics: tuple[str, ...] = ("dwr",),
) -> tuple[Path, Path]:
    runs, parquet = tmp_path / name / "runs", tmp_path / name / "parquet"
    runs.mkdir(parents=True)
    parquet.mkdir(parents=True)
    index = [
        {
            "task_id": t,
            "seed": s,
            "status": "error" if (t, s) in excluded else "ok",
            "seek_stop_cause": "deadline" if (t, s) in excluded else "done",
            "run_id": f"{name}-{t}-{s}",
        }
        for (t, s) in sorted(values)
    ]
    (runs / "_gate1_units.musique.json").write_text(json.dumps(index))
    (runs / "_gate1_summary.musique.json").write_text(json.dumps({"readable": True}))
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE scores AS SELECT * FROM (VALUES "
        + ", ".join(
            f"('{name}-{t}-{s}', '{m}', {v}, '{scorer}', 'v1')"
            for (t, s), v in values.items()
            for m in metrics
        )
        + ") v(run_id, metric_name, value, scorer_hash, graph_version)"
    )
    con.execute(f"COPY scores TO '{parquet / 'scores.parquet'}' (FORMAT PARQUET)")
    return runs, parquet


def _contrast(tmp_path: Path, a: tuple[Path, Path], b: tuple[Path, Path]) -> dict[str, Any]:
    return compare.contrast(
        a_runs=a[0],
        a_parquet=a[1],
        b_runs=b[0],
        b_parquet=b[1],
        primary=(400, 0),
        stability=((800, 101), (800, 202), (800, 303)),
    )


UNITS30 = [(f"t{i}", s) for i in range(30) for s in (0, 1)]


def test_a_clear_difference_is_decided_on_the_identical_units(tmp_path: Path) -> None:
    import random

    rng = random.Random(0)
    a_vals = {u: 0.7 + rng.uniform(-0.1, 0.1) for u in UNITS30}
    b_vals = {u: 0.4 + rng.uniform(-0.1, 0.1) for u in UNITS30}
    a = _root(tmp_path, "a", a_vals, excluded=frozenset({("t0", 0)}))
    b = _root(tmp_path, "b", b_vals, excluded=frozenset({("t1", 1)}))
    out = _contrast(tmp_path, a, b)["suites"]["musique"]
    assert (out["units_a_ok"], out["units_b_ok"], out["units_both_ok"]) == (59, 59, 58)
    dwr = out["metrics"]["dwr"]
    assert dwr["n_units"] == 58 and 0.25 < dwr["delta"] < 0.35
    assert dwr["ci95"][0] > 0 and dwr["decided"] is True
    assert [s["n_boot"] for s in dwr["stability"]] == [800, 800, 800]


def test_no_difference_is_not_decided(tmp_path: Path) -> None:
    import random

    rng = random.Random(1)
    vals = {u: rng.uniform(0, 1) for u in UNITS30}
    noisy = {u: v + rng.uniform(-0.2, 0.2) for u, v in vals.items()}
    out = _contrast(tmp_path, _root(tmp_path, "a", vals), _root(tmp_path, "b", noisy))
    dwr = out["suites"]["musique"]["metrics"]["dwr"]
    assert dwr["ci95"][0] < 0 < dwr["ci95"][1] and dwr["decided"] is False


def test_the_contrast_reports_answer_hedged_beside_answer_correct(tmp_path: Path) -> None:
    """A contrast row for answer_hedged (scored by `pi score`, read by the agent eval); parity
    and the recipe comparison keep METRICS as declared."""
    vals = {u: float(u[1]) for u in UNITS30}
    metrics = ("answer_correct", "answer_hedged")
    a = _root(tmp_path, "a", vals, metrics=metrics)
    b = _root(tmp_path, "b", {u: 0.0 for u in UNITS30}, metrics=metrics)
    out = _contrast(tmp_path, a, b)["suites"]["musique"]["metrics"]
    assert set(out) == {"answer_correct", "answer_hedged"}
    assert out["answer_hedged"]["n_units"] == 60 and out["answer_hedged"]["delta"] == 0.5
    assert "answer_hedged" not in compare.METRICS


def test_sensitivity_counts_excluded_and_unrun_units_as_wrong(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review A: per arm, the metric over its ok units and over every PLANNED unit with the
    excluded (status error) and never-run units counted as 0."""
    vals = {u: 1.0 for u in UNITS30}
    runs, parquet = _root(
        tmp_path,
        "a",
        vals,
        excluded=frozenset({("t0", 0), ("t1", 1)}),
        metrics=("answer_correct",),
    )
    (runs / "_gate1_summary.musique.json").write_text(json.dumps({"units": 61}))
    out = compare.sensitivity(runs=runs, parquet=parquet)["suites"]["musique"]
    row = out["answer_correct"]
    assert (out["planned"], out["ok"], out["excluded"], out["not_run"]) == (61, 58, 2, 1)
    assert row["mean_ok"] == 1.0 and row["n_ok"] == 58
    assert row["mean_excluded_as_wrong"] == round(58 / 61, 6)
    rc = compare.main(["sensitivity", "--runs", str(runs), "--parquet", str(parquet)])
    assert rc == 0
    cli = json.loads(capsys.readouterr().out)["suites"]["musique"]["answer_correct"]
    assert cli == row


def test_sensitivity_refuses_an_ok_unit_the_store_did_not_score(tmp_path: Path) -> None:
    vals = {u: 1.0 for u in UNITS30}
    runs, parquet = _root(tmp_path, "a", vals, metrics=("dwr",))
    with pytest.raises(compare.CompareError, match="not scored"):
        compare.sensitivity(runs=runs, parquet=parquet, metrics=("answer_correct",))


def test_the_contrast_refuses_two_scorers(tmp_path: Path) -> None:
    vals = {u: 0.5 for u in UNITS30}
    with pytest.raises(compare.CompareError, match="scorer"):
        _contrast(tmp_path, _root(tmp_path, "a", vals), _root(tmp_path, "b", vals, scorer="OLD"))


def test_the_contrast_uses_the_repo_s_estimator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pi_eval.stats import inference

    calls: list[tuple[int, int]] = []

    def spy(*args: Any, **kw: Any) -> Any:
        calls.append((kw["n_boot"], kw["seed"]))
        return inference.Estimate(0.0, -1.0, 1.0, 0.5, len(args[0]), "spy")

    monkeypatch.setattr(inference, "paired_difference", spy)
    vals = {u: 0.5 + (0.01 if u[1] else 0.0) for u in UNITS30}
    compare.main(
        [
            "contrast",
            "--a-runs",
            str(_root(tmp_path, "a", vals)[0]),
            "--a-parquet",
            str(tmp_path / "a" / "parquet"),
            "--b-runs",
            str(_root(tmp_path, "b", vals)[0]),
            "--b-parquet",
            str(tmp_path / "b" / "parquet"),
        ]
    )
    assert calls == [(10_000, 0), (50_000, 101), (50_000, 202), (50_000, 303)]


def test_decided_needs_every_stability_interval_to_exclude_zero_on_one_side() -> None:
    assert compare.decided([(0.1, 0.3), (0.05, 0.2), (0.01, 0.4)])
    assert compare.decided([(-0.3, -0.1)] * 3)
    assert not compare.decided([(0.1, 0.3), (-0.01, 0.2), (0.01, 0.4)])
    assert not compare.decided([(0.1, 0.3), (-0.3, -0.1), (0.01, 0.4)])  # sides disagree
    assert not compare.decided([])


# ----------------------------------------------------------------- parity


def _recipe_parquet(
    root: Path,
    values: dict[tuple[str, int], float],
    *,
    arm: str = "inquirer_trained",
    model: str = "q",
    scorer: str = "S",
    distractors: bool = True,
    metrics: tuple[str, ...] = compare.METRICS,
    extra: tuple[tuple[str, str, int, float, str], ...] = (),
) -> Path:
    """A recipe's scored parquet: the arm's ok test runs under `model`, plus runs that must be
    filtered out (another arm, another Questioner, the train split, an error status), each
    on the same units with a different value."""
    root.mkdir(parents=True)
    rows = [(f"r-{t}-{s}", arm, t, s, "ok", "test", model, v) for (t, s), v in values.items()]
    if distractors:
        for (t, s), _ in values.items():
            rows += [
                (f"xa-{t}-{s}", "other_arm", t, s, "ok", "test", model, 9.0),
                (f"xm-{t}-{s}", arm, t, s, "ok", "test", "other-model", 9.0),
                (f"xs-{t}-{s}", arm, t, s, "ok", "train", model, 9.0),
                (f"xe-{t}-{s}", arm, t, s, "error", "test", model, 9.0),
            ]
    # (run_id, task, seed, value, scorer): further runs of the arm, e.g. on unpaired units
    extra_scorer = {r: sc for r, _, _, _, sc in extra}
    rows += [(r, arm, t, s, "ok", "test", model, v) for r, t, s, v, _ in extra]
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE runs AS SELECT * FROM (VALUES "
        + ", ".join(
            f"('{r}', '{a}', 'musique', '{t}', {s}, '{st}', '{sp}', FALSE, FALSE, 'g')"
            for r, a, t, s, st, sp, _, _ in rows
        )
        + ") v(run_id, arm_id, suite_id, task_id, seed, status, split, dirty, is_dev_run, "
        "grid_name)"
    )
    con.execute(
        "CREATE TABLE calls AS SELECT * FROM (VALUES "
        + ", ".join(f"('{r[0]}', 'inquirer', '{r[6]}')" for r in rows)
        + ") v(run_id, actor, model)"
    )
    con.execute(
        "CREATE TABLE scores AS SELECT * FROM (VALUES "
        + ", ".join(
            f"('{r[0]}', '{m}', {r[7]}, '{extra_scorer.get(r[0], scorer)}', 'v1')"
            for r in rows
            for m in metrics
        )
        + ") v(run_id, metric_name, value, scorer_hash, graph_version)"
    )
    for t in ("runs", "calls", "scores"):
        con.execute(f"COPY {t} TO '{root / (t + '.parquet')}' (FORMAT PARQUET)")
    return root


def _gate_root(
    tmp_path: Path,
    values: dict[tuple[str, int], float],
    *,
    excluded: frozenset[tuple[str, int]] = frozenset(),
    repeat: frozenset[tuple[str, int]] = frozenset(),
    metrics: tuple[str, ...] = compare.METRICS,
) -> tuple[Path, Path]:
    runs, parquet = _root(tmp_path, "gate", values, excluded=excluded, metrics=metrics)
    index = json.loads((runs / "_gate1_units.musique.json").read_text())
    for r in index:
        if (r["task_id"], r["seed"]) in repeat:
            r["seek_stop_cause"] = "repeat_guard"
    (runs / "_gate1_units.musique.json").write_text(json.dumps(index))
    return runs, parquet


def _parity(gate: tuple[Path, Path], recipe: Path, **kw: Any) -> dict[str, Any]:
    return compare.parity(
        gate_runs=gate[0],
        gate_parquet=gate[1],
        recipe_parquet=recipe,
        recipe_arm="inquirer_trained",
        recipe_model="q",
        primary=(400, 0),
        stability=((800, 101), (800, 202), (800, 303)),
        **kw,
    )


def test_parity_pairs_the_gate_s_ok_units_with_the_filtered_recipe_runs(tmp_path: Path) -> None:
    import random

    rng = random.Random(3)
    vals = {u: rng.uniform(0, 1) for u in UNITS30}
    noisy = {u: v + rng.uniform(-0.05, 0.05) for u, v in vals.items()}
    gate = _gate_root(
        tmp_path, vals, excluded=frozenset({("t0", 0)}), repeat=frozenset({("t1", 1), ("t2", 0)})
    )
    out = _parity(gate, _recipe_parquet(tmp_path / "recipe", noisy))
    s = out["suites"]["musique"]
    assert (s["units_ok"], s["units_paired"], s["scorer_hash"], s["graph_version"]) == (
        59,
        59,
        "S",
        "v1",
    )
    dwr = s["metrics"]["dwr"]
    p, nr = dwr["primary"], dwr["no_repeat"]
    assert p["n_units"] == 59 and nr["n_units"] == 57
    # The distractors (value 9.0) were filtered out: the recipe mean is the arm's own.
    assert abs(p["recipe"] - sum(noisy[u] for u in UNITS30 if u != ("t0", 0)) / 59) < 1e-6
    assert p["ci95"][0] <= 0 <= p["ci95"][1] and p["contains_zero"] is True
    assert out["passes"] is True


def test_a_paired_difference_whose_interval_excludes_zero_fails(tmp_path: Path) -> None:
    import random

    rng = random.Random(4)
    vals = {u: 0.4 + rng.uniform(-0.1, 0.1) for u in UNITS30}
    recipe = {u: v + 0.2 for u, v in vals.items()}
    out = _parity(_gate_root(tmp_path, vals), _recipe_parquet(tmp_path / "recipe", recipe))
    p = out["suites"]["musique"]["metrics"]["dwr"]["primary"]
    assert abs(p["delta"] + 0.2) < 1e-6 and p["contains_zero"] is False
    assert p["decided"] is True and out["passes"] is False


def test_parity_refuses_another_scorer_and_a_missing_recipe_unit(tmp_path: Path) -> None:
    vals = {u: 0.5 for u in UNITS30}
    gate = _gate_root(tmp_path, vals)
    with pytest.raises(compare.CompareError, match="scorer"):
        _parity(gate, _recipe_parquet(tmp_path / "old", vals, scorer="OLD"))
    partial = {u: v for u, v in vals.items() if u != ("t5", 1)}
    with pytest.raises(compare.CompareError, match="no ok test run"):
        _parity(gate, _recipe_parquet(tmp_path / "partial", partial))


def test_parity_cli_exit_codes_and_the_repo_estimator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from pi_eval.stats import inference

    calls: list[tuple[int, int]] = []
    real = inference.paired_difference

    def spy(*args: Any, **kw: Any) -> Any:
        calls.append((kw["n_boot"], kw["seed"]))
        return real(*args, **{**kw, "n_boot": 300, "n_perm": 300})

    monkeypatch.setattr(inference, "paired_difference", spy)
    vals = {u: 0.5 + (0.01 if u[1] else 0.0) for u in UNITS30}
    gate = _gate_root(tmp_path, vals)
    args = [
        "parity",
        "--gate-runs",
        str(gate[0]),
        "--gate-parquet",
        str(gate[1]),
        "--recipe-arm",
        "inquirer_trained",
        "--recipe-model",
        "q",
        "--recipe-parquet",
    ]
    assert compare.main([*args, str(_recipe_parquet(tmp_path / "r", vals))]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["passes"] is True and report["rule"].startswith("every gate - recipe")
    per_row = [(10_000, 0), (50_000, 101), (50_000, 202), (50_000, 303)]
    assert calls == per_row * 2 * len(compare.METRICS)  # primary and no_repeat, every metric
    shifted = {u: v + 0.3 for u, v in vals.items()}
    assert compare.main([*args, str(_recipe_parquet(tmp_path / "r2", shifted))]) == 1
    capsys.readouterr()
    assert compare.main([*args, str(_recipe_parquet(tmp_path / "r3", vals, scorer="X"))]) == 2
    assert "scorer" in capsys.readouterr().err
    (gate[0] / "_gate1_summary.musique.json").write_text(json.dumps({"readable": False}))
    assert compare.main([*args, str(_recipe_parquet(tmp_path / "r4", vals))]) == 2


def test_parity_requires_every_declared_metric_on_both_sides(tmp_path: Path) -> None:
    vals = {u: 0.5 for u in UNITS30}
    gate = _gate_root(tmp_path, vals)
    no_ts = tuple(m for m in compare.METRICS if m != "task_success")
    with pytest.raises(compare.CompareError, match="task_success"):
        _parity(gate, _recipe_parquet(tmp_path / "r", vals, metrics=no_ts))
    gate2 = _gate_root(tmp_path / "g2", vals, metrics=no_ts)
    with pytest.raises(compare.CompareError, match="task_success"):
        _parity(gate2, _recipe_parquet(tmp_path / "r2", vals))
    with pytest.raises(compare.CompareError, match="task_success"):  # missing on both
        _parity(gate2, _recipe_parquet(tmp_path / "r3", vals, metrics=no_ts))


def test_a_decided_difference_fails_even_if_the_primary_interval_contains_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The pass rule needs both: the 10k interval contains zero AND the difference is not
    decided by the 50k stability intervals (which could all exclude zero)."""
    from pi_eval.stats import inference

    def fake(a: Any, b: Any, *, clusters: Any, n_boot: int, n_perm: int, seed: int) -> Any:
        if seed == 0:
            return inference.Estimate(0.01, -0.001, 0.02, 0.2, len(a), "fake")
        return inference.Estimate(0.01, 0.001, 0.02, 0.01, len(a), "fake")

    monkeypatch.setattr(inference, "paired_difference", fake)
    vals = {u: 0.5 for u in UNITS30}
    out = _parity(_gate_root(tmp_path, vals), _recipe_parquet(tmp_path / "r", vals))
    p = out["suites"]["musique"]["metrics"]["dwr"]["primary"]
    assert p["contains_zero"] is True and p["decided"] is True
    assert out["suites"]["musique"]["passes"] is False and out["passes"] is False


def test_duplicate_and_scorer_checks_look_only_at_the_paired_units(tmp_path: Path) -> None:
    """A second run, or an old-scorer run, of a unit the gate did not keep (excluded, or never
    planned) does not block the paired test; on a paired unit it does."""
    vals = {u: 0.5 for u in UNITS30}
    gate = _gate_root(tmp_path, vals, excluded=frozenset({("t0", 0)}))
    unpaired = (("dup-t0-0", "t0", 0, 0.1, "S"), ("old-t99-0", "t99", 0, 0.1, "OLD"))
    out = _parity(gate, _recipe_parquet(tmp_path / "r", vals, extra=unpaired))
    assert out["suites"]["musique"]["units_paired"] == 59
    with pytest.raises(compare.CompareError, match="two runs"):
        _parity(gate, _recipe_parquet(tmp_path / "r2", vals, extra=(("dup", "t3", 1, 0.1, "S"),)))
    without = {u: v for u, v in vals.items() if u != ("t3", 1)}
    old_scored = (("o", "t3", 1, 0.5, "OLD"),)  # the paired unit's only run, old scorer
    with pytest.raises(compare.CompareError, match="scorer"):
        _parity(gate, _recipe_parquet(tmp_path / "r3", without, extra=old_scored))


def test_an_unexpected_error_is_exit_2_with_a_redacted_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Exit 1 means "parity failed"; anything that is not a verdict (an unreadable parquet, a
    bug) must be 2, never a traceback that reads as a crash or leaks a credential."""
    vals = {u: 0.5 for u in UNITS30}
    gate = _gate_root(tmp_path, vals)
    args = ["parity", "--gate-runs", str(gate[0]), "--gate-parquet", str(gate[1])]
    args += ["--recipe-arm", "inquirer_trained", "--recipe-model", "q", "--recipe-parquet"]
    assert compare.main([*args, str(tmp_path / "nowhere")]) == 2  # no such parquet
    assert "IOException" in capsys.readouterr().err

    def boom(**kw: Any) -> Any:
        raise RuntimeError(
            "GET https://user:pw-1234@db.example/x?token=abc failed"  # pragma: allowlist secret
        )

    monkeypatch.setattr(compare, "parity", boom)
    assert compare.main([*args, str(tmp_path / "r")]) == 2
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "db.example" in err
    assert "pw-1234" not in err and "token=abc" not in err and "Traceback" not in err
    # A non-parity run of main gets the same treatment.
    monkeypatch.setattr(compare, "gate_units", lambda p: (_ for _ in ()).throw(KeyError("x")))
    rest = ["--gate-runs", str(gate[0]), "--gate-parquet", str(gate[1])]
    rest += ["--recipe-parquet", str(tmp_path / "r"), "--recipe-inquirer", "q"]
    assert compare.main(rest) == 2
    assert (
        compare.main(
            ["contrast", "--a-runs", "a", "--a-parquet", "a"]
            + ["--b-runs", "b", "--b-parquet", "b"]
        )
        == 2
    )


def _source_health(runs: Path, share: float) -> None:
    (runs / "_gate1_summary.musique.json").write_text(
        json.dumps(
            {
                "readable": share <= 0.05,
                "source_health": {
                    "seek_calls": 100,
                    "with_problems": round(share * 100),
                    "share": share,
                    "max_share": 0.05,
                },
            }
        )
    )


def test_the_contrast_refuses_a_root_whose_seek_calls_lost_their_sources(
    tmp_path: Path,
) -> None:
    """Measured on frames: every unit ok, yet most seek calls had no sources; the contrast was
    computed and reported as if it measured Seek. Now it is refused unless asked for."""
    vals = {u: 0.5 for u in UNITS30}
    a, b = _root(tmp_path, "a", vals), _root(tmp_path, "b", vals)
    _source_health(a[0], 0.958)
    with pytest.raises(compare.CompareError, match="source"):
        _contrast(tmp_path, a, b)
    with pytest.raises(compare.CompareError, match="source"):
        _contrast(tmp_path, b, a)  # either side
    out = compare.contrast(
        a_runs=a[0],
        a_parquet=a[1],
        b_runs=b[0],
        b_parquet=b[1],
        primary=(400, 0),
        stability=((800, 101), (800, 202), (800, 303)),
        allow_source_problems=True,
    )
    assert out["suites"]["musique"]["source_health"]["a"]["share"] == 0.958
    _source_health(a[0], 0.05)  # at the bound: contrasted, and the health is reported
    ok = _contrast(tmp_path, a, b)["suites"]["musique"]
    assert ok["source_health"] == {"a": {**ok["source_health"]["a"]}, "b": None}
    assert ok["source_health"]["a"]["share"] == 0.05
