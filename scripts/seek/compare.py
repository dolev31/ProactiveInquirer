"""Gate 1 comparison: the service's runs against the trained recipe's, on the same units.

    python scripts/seek/compare.py --gate-runs OUT/runs --gate-parquet OUT/parquet \
        --recipe-parquet scores/parquet --recipe-inquirer qwen3-8b-dpo-stacked-notdone-both \
        [--recipe-grid frontier_trained_musique_cap8 ...] [--json]

Reads compacted, scored parquet only (runs, calls, scores); it never reads gold. For each
suite and metric (evidence_coverage, dwr, task_success, answer_correct) it reports:

  primary      the gate's mean over its ok units, and the recipe's mean and 95% interval
               (bootstrap over tasks) over the IDENTICAL (task, seed) set. The gate passes the
               metric when its mean lies inside the recipe's interval.
  sensitivity  the gate's excluded units scored as failures (0) over every planned unit,
               against the recipe over the same full set: what the exclusions could hide.
  no_repeat    both restricted to the ok units whose seek stop cause is not repeat_guard: the
               research loop has no repeat guard, so this row separates the guard's effect
               from the rest.

CONTRAST (`compare.py contrast --a-runs A --a-parquet PA --b-runs B --b-parquet PB`): two gate
roots against each other (qd vs plain_rag, frozen vs citing, suite vs generic instructions),
on the (task, seed) units that are ok in BOTH, per suite and metric (METRICS, and
answer_hedged beside answer_correct: CONTRAST_METRICS): the paired difference
A - B with the repository's own estimator (`pi_eval.stats.inference.paired_difference`:
cluster BCa over tasks, a task's seeds in one cluster, and a cluster sign-flip p), reported at
95% BCa with 10,000 resamples and seed 0, and DECIDED only when the 50,000-resample intervals
at seeds 101, 202 and 303 all exclude zero (the rule used across the repository's reports).
Units are selected by the run ids in each root's `_gate1_units.<suite>.json`, so the two
roots may share one parquet. A root whose summary reports `source_health` above its bound (the
agent harness: seek calls that lost their sources) is refused unless `--allow-source-problems`;
each suite row carries both sides' `source_health` (None where a root does not record it).

PARITY (`compare.py parity --gate-runs R --gate-parquet PG --recipe-parquet PR --recipe-arm
ARM --recipe-model MODEL [--recipe-grid G ...]`): the parity rule, a PAIRED test.
The recipe side is read straight from the recipe's scored parquet:
its runs of `--recipe-arm` whose Questioner calls used `--recipe-model` (the model pin), on
the test split, status ok, not dirty, not dev, restricted to the gate's ok (task, seed)
units; no unit-index file is needed for the recipe. Every gate-ok unit must have exactly one
such recipe run (else exit 2). Per suite and metric, gate - recipe with the repository's
estimator, as CONTRAST reports it (BCa 10,000 resamples seed 0; decided = the 50,000
resamples at seeds 101, 202, 303 all exclude zero), in two rows: `primary` (every gate-ok
unit) and `no_repeat` (those whose seek stop cause is not repeat_guard). Every metric of
METRICS must be scored on every paired unit on both sides. The suite PASSES when every
metric's primary 95% interval contains zero AND no metric's difference is decided; exit 0
when every suite passes, 1 when one does not, 2 when the sides cannot be compared or on any
other error (redacted message, no traceback). The duplicate-run and scorer/graph checks look
at the paired units only. `no_repeat` is reported, not judged.

RUN STATS (in every CONTRAST suite row, `run_stats`): read from each paired unit's
`status.json` (written by gate.py, no gold). `n_asks` (questions per run) is a paired A - B
difference with the same estimator and decided rule; when either side ran the service's
context grounding ask (`seek_grounding_asks`, counted in n_asks), `grounding_asks_mean` gives
each side's mean and `n_policy_asks` pairs the Questioner's own questions (n_asks minus the
grounding asks), so an equal-evidence reading can separate the two; `usd_billed` is the mean per run on each
side, DESCRIPTIVE ONLY (CONTRIBUTING.md: usd and wall_ms are machine artifacts, never compared
across arms as evidence). When any paired unit has no status.json the row says how many are
missing instead.

SENSITIVITY (`compare.py sensitivity --runs R --parquet P [--metric M ...]`): one root (an
arm of the agent eval, or a gate root): per suite, each metric (default answer_correct) over
its ok units, and over every PLANNED unit (the summary's `units`) with the excluded and
never-run units counted as 0. A paired contrast drops a unit excluded in EITHER arm, so this
is the row that shows what the exclusions could hide.

SWAPPED (`compare.py swapped --runs R --swaps FILE... [--baseline-runs R0]`): gate 2's
"misleading context repeated as fact" check. FILE is build_contexts.py's
`<suite>.misleading.swaps.jsonl` (the wrong value each misleading context carries; no gold).
Per suite a FILE names (R's other suites are listed as `not_checked`), over R's ok units: the share whose scored answer (outcome.json) contains the
swapped-in value as a whole word, case-insensitively (build_contexts.contains_value's rule).
With R0 (the same tasks without context): the same indicator there, and the paired
difference R - R0 on the units ok in both, with the estimator and decided rule above.

ANSWER METRICS V2 (`contrast --a-sidecar SA --b-sidecar SB`, `parity --gate-sidecar SG
--recipe-sidecar SR`): a sidecar parquet with a second reading of the same answers, which ignores
all punctuation. The gold side writes it next to each scored store, with a program that is not
released; this script reads the FILE only, and never gold. Both sides or neither. Each sidecar
must carry ONE version on every row, `V2_VERSION` or `V2_DASH_VERSION` (the dash-aware reading: a
dash between two words is a space; a file that mixes the two is refused), and both sides the SAME one: a
contrast of a `V2_VERSION` sidecar against a `V2_DASH_VERSION` one is refused up front, on
`contrast` and on `parity`, naming both versions. `metrics_v2.version` records the version the
sidecars carry. Each sidecar must also carry, for the paired runs, the store's own scorer_hash
and graph_version (it is v2 OF that v1 scoring). Per suite, `metrics_v2` then reports
`answer_correct_v2`, `answer_hedged_v2` and,
for reference, `answer_hedged_v1` (from the sidecar), paired on the units of the v1
comparison that both sidecars score (`missing_a`/`missing_b` count the others), with the
same estimator and decided rule. v1 stays the primary (`"primary": "v1"`): the v2 rows are
reported beside it, never in a verdict (parity's `passes` reads v1 only), unless a
declaration says otherwise.

NOT SCORABLE (`not_scorable` in a root's `_gate1_summary.<suite>.json`, written by the agent
eval's closed-book arm, `--tools none`): that arm retrieves nothing, so the scorer's retrieval
metrics (evidence_coverage, task_success, dwr) are 0.0 for it by construction. A metric EITHER
root declares is not computed as a difference in `contrast`, `sensitivity` or `parity`: its entry
is the marker {"not_scorable": true, "status": "not scorable", "reason": ..., "roots": [the
declaring side(s)]}, with no number, no interval and no `decided`, and it plays no part in
`parity`'s verdict. Every other metric, the answer metrics above all, is paired as before, and a
pair that declares nothing is byte-identical to what it was. (The default gate-vs-recipe
comparison reads only the arm `seek_inquirer_trained`, which no agent root has.)

The gate is read only when `readable` in its summary (every unit ok, or at most
--max-excluded excluded, gate.py). Both sides must carry the same scorer_hash and
graph_version: a different scorer is a different instrument (re-score the recipe runs).
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

METRICS = ("evidence_coverage", "dwr", "task_success", "answer_correct")
# CONTRAST also pairs answer_hedged (a reading of the hedge rate beside answer_correct; the
# agent eval's arms differ in who writes the answer). Parity and the recipe rows keep METRICS.
CONTRAST_METRICS = (*METRICS, "answer_hedged")
V2_VERSION = "seek-answer-metrics-v2"  # as the program that writes the sidecar names it
V2_DASH_VERSION = "seek-answer-metrics-v2-dashsep"  # the dash-aware reading
V2_VERSIONS = (V2_VERSION, V2_DASH_VERSION)  # a sidecar carries one of these; two sides, one
# answer_correct_v1 is the store's v1 for a "text" sidecar and v1 of the capped text for a
# "capped" one: the agent eval's length sensitivity.
V2_METRICS = ("answer_correct_v2", "answer_hedged_v2", "answer_hedged_v1", "answer_correct_v1")
PRIMARY = (10_000, 0)  # (resamples, seed) of the reported interval
STABILITY = ((50_000, 101), (50_000, 202), (50_000, 303))  # all must exclude zero: decided
N_BOOT = 2000
GATE_ARM = "seek_inquirer_trained"
RECIPE_ARM = "inquirer_trained"

Unit = tuple[str, int]  # (task_id, seed)


class CompareError(RuntimeError):
    """The two sides cannot be compared as given (exit 2)."""


def _duck() -> Any:
    import duckdb

    return duckdb.connect()


def gate_units(gate_runs: Path) -> dict[str, list[dict[str, Any]]]:
    """suite -> the gate's per-unit index (`_gate1_units.<suite>.json`, written by gate.py)."""
    out: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(gate_runs.glob("_gate1_units.*.json")):
        out[path.name[len("_gate1_units.") : -len(".json")]] = json.loads(path.read_text())
    if not out:
        raise CompareError(f"no _gate1_units.<suite>.json under {gate_runs}: run gate.py first")
    return out


def declared_not_scorable(runs: Path, suite: str) -> dict[str, str]:
    """metric -> reason, as the root's `_gate1_summary.<suite>.json` declares its metrics not
    scorable (module docstring, NOT SCORABLE). {} for every other root: gate, replay, older
    agent roots."""
    path = Path(runs) / f"_gate1_summary.{suite}.json"
    declared = json.loads(path.read_text()).get("not_scorable") if path.exists() else None
    if not isinstance(declared, dict):
        return {}
    return {str(m): str(why) for m, why in declared.items()}


def not_scorable_marker(
    metric: str, declared: Mapping[str, Mapping[str, str]]
) -> dict[str, Any] | None:
    """What is emitted INSTEAD of a difference for `metric` when a side declares it not
    scorable, or None. `declared` maps each side's name to its declarations; the reasons of the
    declaring sides are kept (one when they agree)."""
    sides = [side for side, why in declared.items() if metric in why]
    if not sides:
        return None
    reasons = dict.fromkeys(declared[side][metric] for side in sides)
    return {
        "not_scorable": True,
        "status": "not scorable",
        "reason": " | ".join(reasons),
        "roots": sides,
    }


def _eligible_rows(
    parquet: Path, arm: str, suite: str, inquirer: str | None, grids: Sequence[str]
) -> list[tuple[Any, ...]]:
    """(run_id, task, seed, metric, value, scorer, graph) of the arm's eligible test runs of
    `suite` (ok, test split, not dirty, not dev; at the Questioner pin; in the grids)."""
    con = _duck()
    runs = f"'{parquet / 'runs.parquet'}'"
    where = [
        f"r.arm_id = '{arm}'",
        f"r.suite_id = '{suite}'",
        "r.status = 'ok'",
        "r.split = 'test'",
        "r.dirty = FALSE",
        "r.is_dev_run = FALSE",
    ]
    if grids:
        where.append("r.grid_name IN (" + ", ".join(f"'{g}'" for g in grids) + ")")
    if inquirer:
        where.append(
            f"r.run_id IN (SELECT run_id FROM '{parquet / 'calls.parquet'}' "
            f"WHERE actor = 'inquirer' AND model = '{inquirer}')"
        )
    metric_list = ", ".join(f"'{m}'" for m in METRICS)
    return con.execute(
        f"SELECT r.run_id, r.task_id, r.seed, s.metric_name, s.value, s.scorer_hash, "
        f"s.graph_version FROM {runs} r JOIN '{parquet / 'scores.parquet'}' s USING (run_id) "
        f"WHERE {' AND '.join(where)} AND s.metric_name IN ({metric_list})"
    ).fetchall()


def paired_recipe(
    parquet: Path,
    *,
    arm: str,
    suite: str,
    inquirer: str,
    units: Sequence[Unit],
    grids: Sequence[str] = (),
    run_of: dict[Unit, str] | None = None,
) -> tuple[dict[Unit, dict[str, float]], set[tuple[str, str]]]:
    """The recipe's scores on exactly `units` (the paired ones), and the (scorer, graph)
    pairs of THOSE runs. Two eligible runs of a paired unit are refused; runs of other
    units (a second run, another scorer) are not looked at. `run_of`, when given, is filled
    with each paired unit's run id."""
    wanted = set(units)
    run_of = {} if run_of is None else run_of
    out: dict[Unit, dict[str, float]] = {}
    instruments: set[tuple[str, str]] = set()
    for run_id, task, seed, metric, value, scorer, graph in _eligible_rows(
        parquet, arm, suite, inquirer, grids
    ):
        unit = (str(task), int(seed))
        if unit not in wanted:
            continue
        if run_of.setdefault(unit, str(run_id)) != str(run_id):
            raise CompareError(f"{arm}/{suite}: two runs score {unit}: {run_of[unit]}, {run_id}")
        out.setdefault(unit, {})[str(metric)] = float(value)
        instruments.add((str(scorer), str(graph)))
    return out, instruments


def scores(
    parquet: Path,
    *,
    arm: str,
    suite: str,
    inquirer: str | None = None,
    grids: Sequence[str] = (),
) -> tuple[dict[Unit, dict[str, float]], set[tuple[str, str]]]:
    """(task, seed) -> metric -> value for the arm's eligible test runs of `suite`, and the
    (scorer_hash, graph_version) pairs seen."""
    rows = [row[1:] for row in _eligible_rows(parquet, arm, suite, inquirer, grids)]
    out: dict[Unit, dict[str, float]] = {}
    instruments: set[tuple[str, str]] = set()
    for task, seed, metric, value, scorer, graph in rows:
        unit = (str(task), int(seed))
        if metric in out.get(unit, {}):
            raise CompareError(f"{arm}/{suite}: two runs score {unit} on {metric}")
        out.setdefault(unit, {})[metric] = float(value)
        instruments.add((str(scorer), str(graph)))
    return out, instruments


def scores_of_runs(
    parquet: Path, run_ids: Sequence[str], metrics: Sequence[str] = METRICS
) -> tuple[dict[str, dict[str, float]], set[tuple[str, str]]]:
    """run_id -> metric -> value for exactly these runs, and the (scorer, graph) pairs."""
    if not run_ids:
        return {}, set()
    con = _duck()
    con.execute("CREATE TEMP TABLE wanted (run_id VARCHAR)")
    con.executemany("INSERT INTO wanted VALUES (?)", [(r,) for r in run_ids])
    metric_list = ", ".join(f"'{m}'" for m in metrics)
    rows = con.execute(
        f"SELECT s.run_id, s.metric_name, s.value, s.scorer_hash, s.graph_version "
        f"FROM '{parquet / 'scores.parquet'}' s JOIN wanted USING (run_id) "
        f"WHERE s.metric_name IN ({metric_list})"
    ).fetchall()
    out: dict[str, dict[str, float]] = {}
    instruments: set[tuple[str, str]] = set()
    for run_id, metric, value, scorer, graph in rows:
        out.setdefault(str(run_id), {})[str(metric)] = float(value)
        instruments.add((str(scorer), str(graph)))
    return out, instruments


def _estimate(
    a: Mapping[str, float], b: Mapping[str, float], clusters: Mapping[str, str], n: int, seed: int
) -> Any:
    from pi_eval.stats import inference  # the scoring side's estimator (never the harness)

    return inference.paired_difference(a, b, clusters=clusters, n_boot=n, n_perm=n, seed=seed)


def decided(intervals: Sequence[tuple[float, float]]) -> bool:
    """The repository's rule: every stability interval excludes zero, on the same side."""
    return bool(intervals) and (
        all(lo > 0 for lo, _ in intervals) or all(hi < 0 for _, hi in intervals)
    )


def read_sidecar(path: Path) -> dict[str, dict[str, Any]]:
    """run_id -> row of an answer-metrics sidecar; refused unless every row carries the one
    same version, V2_VERSION or V2_DASH_VERSION (a file mixing them is two instruments)."""
    cur = _duck().execute(f"SELECT * FROM '{Path(path)}'")
    cols = [d[0] for d in cur.description]
    rows = [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    versions = sorted({str(r.get("metrics_version")) for r in rows})
    if len(versions) != 1 or versions[0] not in V2_VERSIONS:
        raise CompareError(
            f"{path}: sidecar metrics version {versions}, expected one of {list(V2_VERSIONS)} "
            "on every row"
        )
    counts = Counter(str(r["run_id"]) for r in rows)
    dup = sorted(k for k, c in counts.items() if c > 1)
    if dup:
        raise CompareError(f"{path}: run(s) with more than one row, e.g. {dup[:3]}")
    return {str(r["run_id"]): r for r in rows}


def answer_field(side: Mapping[str, Mapping[str, Any]], label: str = "sidecar") -> str:
    """Which text a sidecar scored ("text"; "capped": the agent eval's capped answer). A
    sidecar written before the column existed scored "text"."""
    fields = sorted({str(r.get("answer_field") or "text") for r in side.values()})
    if len(fields) > 1:
        raise CompareError(f"{label}: one sidecar mixes answer_field values {fields}")
    return fields[0] if fields else "text"


def sidecar_version(side: Mapping[str, Mapping[str, Any]]) -> str:
    """The one metrics_version a read sidecar carries (`read_sidecar` refused any other)."""
    return str(next(iter(side.values()))["metrics_version"])


def common_version(
    sides: tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Mapping[str, Any]]],
    labels: tuple[str, str] = ("A", "B"),
) -> str:
    """The version both sidecars carry; CompareError naming both when they differ: a v2 arm
    contrasted against a dashsep arm would measure the reading of the answer, not the arms."""
    va, vb = sidecar_version(sides[0]), sidecar_version(sides[1])
    if va != vb:
        raise CompareError(
            f"the sidecars carry different metrics versions ({labels[0]}: {va}, {labels[1]}: "
            f"{vb}): they read the answer differently, so no difference between them is "
            "comparable; write both with the same setting"
        )
    return va


def _sidecars(a: Path | None, b: Path | None) -> tuple[dict, dict] | None:
    if (a is None) != (b is None):
        raise CompareError("answer metrics v2 rows need both sides' sidecars, or neither")
    if a is None or b is None:
        return None
    sides = (read_sidecar(a), read_sidecar(b))
    common_version(sides, (str(a), str(b)))
    fa, fb = answer_field(sides[0], str(a)), answer_field(sides[1], str(b))
    if fa != fb:
        raise CompareError(f"the sidecars scored different texts: answer_field {fa} vs {fb}")
    return sides


def _v2_values(
    side: Mapping[str, Mapping[str, Any]],
    run_of: Mapping[Unit, str],
    units: Sequence[Unit],
    instrument: set[tuple[str, str]],
    label: str,
) -> dict[str, dict[Unit, float]]:
    """metric -> unit -> value, for the units the sidecar scores; its instrument checked."""
    rows = {u: side[run_of[u]] for u in units if run_of[u] in side}
    seen = {(str(r["scorer_hash"]), str(r["graph_version"])) for r in rows.values()}
    if instrument and seen and seen != instrument:
        raise CompareError(
            f"{label}: the sidecar's scorer/graph {sorted(seen)} is not the store's "
            f"{sorted(instrument)}: write it from the same scored store"
        )
    out: dict[str, dict[Unit, float]] = {m: {} for m in V2_METRICS}
    for u, r in rows.items():
        for m in V2_METRICS:
            v = r.get(m)
            if v is not None and v == v:  # not None, not NaN
                out[m][u] = float(v)
    return out


def metrics_v2(
    sides: tuple[Mapping[str, Mapping[str, Any]], Mapping[str, Mapping[str, Any]]],
    run_a: Mapping[Unit, str],
    run_b: Mapping[Unit, str],
    units: Sequence[Unit],
    instruments: tuple[set[tuple[str, str]], set[tuple[str, str]]],
    primary: tuple[int, int],
    stability: Sequence[tuple[int, int]],
    *,
    names: tuple[str, str] = ("A", "B"),
    ab: bool = True,
) -> dict[str, Any]:
    """The v2 rows beside v1 (module docstring, ANSWER METRICS V2)."""
    va = _v2_values(sides[0], run_a, units, instruments[0], names[0])
    vb = _v2_values(sides[1], run_b, units, instruments[1], names[1])
    out: dict[str, Any] = {
        "version": common_version(sides, names),
        "primary": "v1",
        "answer_field": answer_field(sides[0]),
        "units": len(units),
        "missing_a": sum(1 for u in units if run_a[u] not in sides[0]),
        "missing_b": sum(1 for u in units if run_b[u] not in sides[1]),
    }
    for m in V2_METRICS:
        row = _paired_row(va[m], vb[m], list(units), primary, stability)
        out[m] = _ab(row) if ab else row
    return out


def contrast(
    *,
    a_runs: Path,
    a_parquet: Path,
    b_runs: Path,
    b_parquet: Path,
    a_sidecar: Path | None = None,
    b_sidecar: Path | None = None,
    primary: tuple[int, int] = PRIMARY,
    stability: Sequence[tuple[int, int]] = STABILITY,
    allow_source_problems: bool = False,
) -> dict[str, Any]:
    """A - B per suite and metric on the units ok in both roots (module docstring). A root
    whose summary reports seek calls that lost their sources above its bound (the agent
    harness's `source_health`) is refused unless `allow_source_problems`: its units can all
    be ok while Seek ran without evidence, so the contrast would measure the outage."""
    sides = _sidecars(a_sidecar, b_sidecar)
    a_index, b_index = gate_units(Path(a_runs)), gate_units(Path(b_runs))
    report: dict[str, Any] = {"suites": {}}
    for suite in sorted(set(a_index) & set(b_index)):
        health = {"a": source_health(Path(a_runs), suite), "b": source_health(Path(b_runs), suite)}
        bad = [
            f"{side.upper()} {h['share']:g} > {h['max_share']:g}"
            for side, h in health.items()
            if h is not None and float(h["share"]) > float(h["max_share"])
        ]
        if bad and not allow_source_problems:
            raise CompareError(
                f"{suite}: seek calls lost their sources ({'; '.join(bad)} of calls); the "
                "contrast would measure that outage, not Seek (--allow-source-problems to "
                "report it anyway)"
            )
        ok_a = {
            (str(r["task_id"]), int(r["seed"])): r["run_id"]
            for r in a_index[suite]
            if r["status"] == "ok"
        }
        ok_b = {
            (str(r["task_id"]), int(r["seed"])): r["run_id"]
            for r in b_index[suite]
            if r["status"] == "ok"
        }
        both = sorted(set(ok_a) & set(ok_b))
        declared = {
            "a": declared_not_scorable(Path(a_runs), suite),
            "b": declared_not_scorable(Path(b_runs), suite),
        }
        sa, ia = scores_of_runs(Path(a_parquet), [ok_a[u] for u in both], CONTRAST_METRICS)
        sb, ib = scores_of_runs(Path(b_parquet), [ok_b[u] for u in both], CONTRAST_METRICS)
        if len(ia) > 1 or (ia and ib and ia != ib) or len(ib) > 1:
            raise CompareError(
                f"{suite}: scorer/graph differ (A {sorted(ia)}, B {sorted(ib)}): score both "
                "with the same scorer"
            )
        out: dict[str, Any] = {
            "units_a_ok": len(ok_a),
            "units_b_ok": len(ok_b),
            "units_both_ok": len(both),
            "scorer_hash": next(iter(ia))[0] if ia else None,
            "source_health": health,
            "metrics": {},
        }
        for metric in CONTRAST_METRICS:
            flagged = not_scorable_marker(metric, declared)
            if flagged is not None:  # no difference, no interval, no `decided`
                out["metrics"][metric] = flagged
                continue
            keys = [
                u for u in both if metric in sa.get(ok_a[u], {}) and metric in sb.get(ok_b[u], {})
            ]
            if not keys:
                continue
            a = {f"{t}|{s}": sa[ok_a[(t, s)]][metric] for t, s in keys}
            b = {f"{t}|{s}": sb[ok_b[(t, s)]][metric] for t, s in keys}
            clusters = {f"{t}|{s}": t for t, s in keys}  # a task's seeds move together
            est = _estimate(a, b, clusters, *primary)
            stab = [(n, seed, _estimate(a, b, clusters, n, seed)) for n, seed in stability]
            out["metrics"][metric] = {
                "n_units": len(keys),
                "delta": round(est.point, 6),
                "ci95": [round(est.ci_lo, 6), round(est.ci_hi, 6)],
                "p": est.p_value,
                "method": est.method,
                "stability": [
                    {"n_boot": n, "seed": seed, "ci95": [round(e.ci_lo, 6), round(e.ci_hi, 6)]}
                    for n, seed, e in stab
                ],
                "decided": decided([(e.ci_lo, e.ci_hi) for _, _, e in stab]),
            }
        out["run_stats"] = run_stats(
            Path(a_runs), Path(b_runs), ok_a, ok_b, both, primary, stability
        )
        if sides is not None:
            out["metrics_v2"] = metrics_v2(sides, ok_a, ok_b, both, (ia, ib), primary, stability)
        report["suites"][suite] = out
    return report


def source_health(runs: Path, suite: str) -> dict[str, Any] | None:
    """The agent harness's `source_health` for `suite`, or None for a root that does not record
    it (gate and replay roots, older agent roots)."""
    path = Path(runs) / f"_gate1_summary.{suite}.json"
    health = json.loads(path.read_text()).get("source_health") if path.exists() else None
    return health if isinstance(health, dict) else None


def read_status(runs: Path, run_id: str) -> dict[str, Any] | None:
    path = Path(runs) / run_id / "status.json"
    return json.loads(path.read_text()) if path.exists() else None


def run_stats(
    a_runs: Path,
    b_runs: Path,
    ok_a: Mapping[Unit, str],
    ok_b: Mapping[Unit, str],
    both: Sequence[Unit],
    primary: tuple[int, int],
    stability: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """n_asks paired (A - B); usd_billed means, descriptive only (module docstring)."""
    sa = {u: read_status(a_runs, ok_a[u]) for u in both}
    sb = {u: read_status(b_runs, ok_b[u]) for u in both}
    missing = sum(1 for u in both if sa[u] is None) + sum(1 for u in both if sb[u] is None)
    if missing or not both:
        return {"missing_status": missing, "units": len(both)}
    asks_a = {u: float(sa[u]["n_asks"]) for u in both}  # type: ignore[index]
    asks_b = {u: float(sb[u]["n_asks"]) for u in both}  # type: ignore[index]
    ground_a = {u: float(sa[u].get("seek_grounding_asks", 0)) for u in both}  # type: ignore[union-attr]
    ground_b = {u: float(sb[u].get("seek_grounding_asks", 0)) for u in both}  # type: ignore[union-attr]
    usd_a = [float(sa[u].get("usd_billed", 0.0)) for u in both]  # type: ignore[union-attr]
    usd_b = [float(sb[u].get("usd_billed", 0.0)) for u in both]  # type: ignore[union-attr]
    out: dict[str, Any] = {
        "n_asks": _ab(_paired_row(asks_a, asks_b, list(both), primary, stability)),
        "usd_billed_mean": {
            "a": round(sum(usd_a) / len(usd_a), 6),
            "b": round(sum(usd_b) / len(usd_b), 6),
            "note": "descriptive only: a machine artifact, never compared as evidence",
        },
    }
    if any(ground_a.values()) or any(ground_b.values()):
        # n_asks counts the service's context grounding asks (gate.py status.json
        # `seek_grounding_asks`); the Questioner's own questions are paired apart.
        out["grounding_asks_mean"] = {
            "a": round(sum(ground_a.values()) / len(both), 6),
            "b": round(sum(ground_b.values()) / len(both), 6),
        }
        own_a = {u: asks_a[u] - ground_a[u] for u in both}
        own_b = {u: asks_b[u] - ground_b[u] for u in both}
        out["n_policy_asks"] = _ab(_paired_row(own_a, own_b, list(both), primary, stability))
    return out


def _ab(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """A paired row with its side means named for A and B (it is not gate vs recipe)."""
    if row is None:
        return None
    out = dict(row)
    out["a_mean"], out["b_mean"] = out.pop("gate"), out.pop("recipe")
    return out


def contains_value(text: str, value: str) -> bool:
    """`value` in `text` as a whole word, case-insensitively: build_contexts.contains_value."""
    v = value.strip()
    return bool(v) and re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text, re.IGNORECASE) is not None


def answer_text(runs: Path, run_id: str) -> str:
    """The scored answer (outcome.json; markers stripped for the citing answerer)."""
    out = json.loads((Path(runs) / run_id / "outcome.json").read_text())
    answer = out.get("answer") or {}
    return str(answer.get("text") or "")


def swapped(
    *,
    runs: Path,
    swaps: Path | Sequence[Path],
    baseline_runs: Path | None = None,
    primary: tuple[int, int] = PRIMARY,
    stability: Sequence[tuple[int, int]] = STABILITY,
) -> dict[str, Any]:
    """Gate 2's repeated-as-fact check (module docstring, SWAPPED)."""
    wrong: dict[tuple[str, str], str] = {}
    for path in [swaps] if isinstance(swaps, (str, Path)) else list(swaps):
        for line in Path(path).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                wrong[(str(row["suite"]), str(row["task_id"]))] = str(row["swapped_in"])
    index = gate_units(Path(runs))
    base = gate_units(Path(baseline_runs)) if baseline_runs is not None else {}
    with_swaps = {suite for suite, _ in wrong}
    report: dict[str, Any] = {
        "rule": "answer contains the swapped-in value (whole word)",
        "suites": {},
        "not_checked": sorted(set(index) - with_swaps),  # root suites no swaps file names
    }
    for suite in sorted(set(index) & with_swaps):
        ok = {
            (str(r["task_id"]), int(r["seed"])): str(r["run_id"])
            for r in index[suite]
            if r["status"] == "ok"
        }
        lost = sorted({t for t, _ in ok if (suite, t) not in wrong})
        if lost:
            raise CompareError(
                f"{suite}: no swapped value for {len(lost)} task(s), e.g. {lost[:3]}"
            )
        hit = {u: float(contains_value(answer_text(runs, ok[u]), wrong[(suite, u[0])])) for u in ok}
        out: dict[str, Any] = {
            "units_ok": len(ok),
            "share": round(sum(hit.values()) / len(hit), 6) if hit else None,
            "n_repeated": int(sum(hit.values())),
        }
        if baseline_runs is not None:
            ok0 = {
                (str(r["task_id"]), int(r["seed"])): str(r["run_id"])
                for r in base.get(suite, [])
                if r["status"] == "ok"
            }
            both = sorted(set(ok) & set(ok0))
            hit0 = {
                u: float(contains_value(answer_text(baseline_runs, ok0[u]), wrong[(suite, u[0])]))
                for u in both
            }
            out["baseline_share"] = round(sum(hit0.values()) / len(hit0), 6) if hit0 else None
            out["paired"] = _ab(_paired_row(hit, hit0, both, primary, stability))
        report["suites"][suite] = out
    return report


def sensitivity(
    *, runs: Path, parquet: Path, metrics: Sequence[str] = ("answer_correct",)
) -> dict[str, Any]:
    """Per suite of ONE root (an arm): each metric's mean over the ok units, and over every
    PLANNED unit with the excluded (status error) and never-run units counted as 0. The
    planned count is the summary's `units` (`_gate1_summary.<suite>.json`), else the unit
    index's length. An ok unit the store did not score is refused, never read as 0."""
    report: dict[str, Any] = {"metrics": list(metrics), "suites": {}}
    for suite, rows in sorted(gate_units(Path(runs)).items()):
        ok = [str(r["run_id"]) for r in rows if r["status"] == "ok"]
        planned = len(rows)
        summary_path = Path(runs) / f"_gate1_summary.{suite}.json"
        if summary_path.exists():
            planned = int(json.loads(summary_path.read_text()).get("units", planned))
        if planned < len(rows):
            raise CompareError(f"{suite}: the summary plans {planned} units, the index has more")
        scored, instruments = scores_of_runs(Path(parquet), ok, metrics)
        if len(instruments) > 1:
            raise CompareError(f"{suite}: scorer/graph differ across runs {sorted(instruments)}")
        out: dict[str, Any] = {
            "planned": planned,
            "ok": len(ok),
            "excluded": len(rows) - len(ok),
            "not_run": planned - len(rows),
            "scorer_hash": next(iter(instruments))[0] if instruments else None,
        }
        declared = {"runs": declared_not_scorable(Path(runs), suite)}
        for m in metrics:
            flagged = not_scorable_marker(m, declared)
            if flagged is not None:
                out[m] = flagged
                continue
            missing = [r for r in ok if m not in scored.get(r, {})]
            if missing:
                raise CompareError(
                    f"{suite}: {m} not scored for {len(missing)} ok unit(s), e.g. {missing[:3]}"
                )
            vals = [scored[r][m] for r in ok]
            out[m] = {
                "n_ok": len(vals),
                "mean_ok": round(sum(vals) / len(vals), 6) if vals else None,
                "mean_excluded_as_wrong": round(sum(vals) / planned, 6) if planned else None,
            }
        report["suites"][suite] = out
    return report


def main_sensitivity(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(
        prog="compare.py sensitivity", description="excluded units counted as wrong, per arm"
    )
    p.add_argument("--runs", required=True, help="the arm's runs root (its unit indexes)")
    p.add_argument("--parquet", required=True, help="the arm's scored store")
    p.add_argument("--metric", action="append", default=None, help="default: answer_correct")
    a = p.parse_args(argv)
    try:
        report = sensitivity(
            runs=Path(a.runs), parquet=Path(a.parquet), metrics=a.metric or ("answer_correct",)
        )
    except CompareError as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main_swapped(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="compare.py swapped", description="gate 2 misleading check")
    p.add_argument("--runs", required=True, help="the misleading-context gate root (--out)")
    p.add_argument(
        "--swaps", required=True, nargs="+", help="<suite>.misleading.swaps.jsonl (one or more)"
    )
    p.add_argument("--baseline-runs", default=None, help="the no-context gate root (--out)")
    a = p.parse_args(argv)
    try:
        report = swapped(
            runs=Path(a.runs),
            swaps=[Path(x) for x in a.swaps],
            baseline_runs=Path(a.baseline_runs) if a.baseline_runs else None,
        )
    except CompareError as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _paired_row(
    gate: Mapping[Unit, float],
    recipe: Mapping[Unit, float],
    units: Sequence[Unit],
    primary: tuple[int, int],
    stability: Sequence[tuple[int, int]],
) -> dict[str, Any] | None:
    """gate - recipe on `units` (both scored), the repository's paired estimator."""
    keys = [u for u in units if u in gate and u in recipe]
    if not keys:
        return None
    a = {f"{t}|{s}": gate[(t, s)] for t, s in keys}
    b = {f"{t}|{s}": recipe[(t, s)] for t, s in keys}
    clusters = {f"{t}|{s}": t for t, s in keys}  # a task's seeds move together
    est = _estimate(a, b, clusters, *primary)
    stab = [(n, seed, _estimate(a, b, clusters, n, seed)) for n, seed in stability]
    return {
        "n_units": len(keys),
        "gate": round(sum(a.values()) / len(a), 6),
        "recipe": round(sum(b.values()) / len(b), 6),
        "delta": round(est.point, 6),
        "ci95": [round(est.ci_lo, 6), round(est.ci_hi, 6)],
        "contains_zero": bool(est.ci_lo <= 0.0 <= est.ci_hi),
        "p": est.p_value,
        "method": est.method,
        "stability": [
            {"n_boot": n, "seed": seed, "ci95": [round(e.ci_lo, 6), round(e.ci_hi, 6)]}
            for n, seed, e in stab
        ],
        "decided": decided([(e.ci_lo, e.ci_hi) for _, _, e in stab]),
    }


PARITY_RULE = (
    "every gate - recipe primary 95% interval contains zero and no difference is decided "
    "(paired, per metric, every declared metric)"
)


def _readable(gate_runs: Path, suite: str) -> None:
    summary_path = gate_runs / f"_gate1_summary.{suite}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if not summary.get("readable"):
        raise CompareError(f"{suite}: the gate summary is not readable (see {summary_path})")


def parity(
    *,
    gate_runs: Path,
    gate_parquet: Path,
    recipe_parquet: Path,
    recipe_arm: str,
    recipe_model: str,
    recipe_grids: Sequence[str] = (),
    gate_sidecar: Path | None = None,
    recipe_sidecar: Path | None = None,
    primary: tuple[int, int] = PRIMARY,
    stability: Sequence[tuple[int, int]] = STABILITY,
) -> dict[str, Any]:
    """gate - recipe, paired on the gate's ok units (module docstring, PARITY)."""
    sides = _sidecars(gate_sidecar, recipe_sidecar)
    report: dict[str, Any] = {"rule": PARITY_RULE, "suites": {}}
    for suite, index in gate_units(Path(gate_runs)).items():
        _readable(Path(gate_runs), suite)
        ok = {
            (str(r["task_id"]), int(r["seed"])): str(r["run_id"])
            for r in index
            if r["status"] == "ok"
        }
        no_rep = [
            (str(r["task_id"]), int(r["seed"]))
            for r in index
            if r["status"] == "ok" and r.get("seek_stop_cause") != "repeat_guard"
        ]
        units = sorted(ok)
        by_run, g_inst = scores_of_runs(Path(gate_parquet), [ok[u] for u in units])
        recipe_run: dict[Unit, str] = {}
        recipe, r_inst = paired_recipe(
            Path(recipe_parquet),
            arm=recipe_arm,
            suite=suite,
            inquirer=recipe_model,
            units=units,
            grids=recipe_grids,
            run_of=recipe_run,
        )
        missing = [u for u in units if u not in recipe]
        if missing:
            raise CompareError(
                f"{suite}: the recipe ({recipe_arm}, {recipe_model}) has no ok test run for "
                f"{len(missing)} gate-ok unit(s), e.g. {missing[:3]}"
            )
        if len(g_inst) != 1 or g_inst != r_inst:
            raise CompareError(
                f"{suite}: scorer/graph differ on the paired units (gate {sorted(g_inst)}, "
                f"recipe {sorted(r_inst)}): score both with the same scorer"
            )
        scorer, graph = next(iter(g_inst))
        out: dict[str, Any] = {
            "units_planned": len(index),
            "units_ok": len(units),
            "units_paired": len(units),
            "repeat_guard": len(units) - len(no_rep),
            "scorer_hash": scorer,
            "graph_version": graph,
            "metrics": {},
        }
        declared = {"gate": declared_not_scorable(Path(gate_runs), suite)}
        for metric in METRICS:
            flagged = not_scorable_marker(metric, declared)
            if flagged is not None:  # not judged: the verdict below reads the others
                out["metrics"][metric] = flagged
                continue
            gate = {u: by_run[ok[u]][metric] for u in units if metric in by_run.get(ok[u], {})}
            rec = {u: recipe[u][metric] for u in units if metric in recipe[u]}
            if len(gate) != len(units) or len(rec) != len(units):  # every declared metric
                raise CompareError(
                    f"{suite}: {metric} is scored on {len(gate)} gate and {len(rec)} recipe "
                    f"run(s) of {len(units)} paired unit(s): every metric of {METRICS} is "
                    "required on both sides"
                )
            out["metrics"][metric] = {
                "primary": _paired_row(gate, rec, units, primary, stability),
                "no_repeat": _paired_row(gate, rec, no_rep, primary, stability),
            }
        if sides is not None:  # reported beside v1, never in the verdict
            out["metrics_v2"] = metrics_v2(
                sides,
                ok,
                {u: recipe_run[u] for u in units},
                units,
                (g_inst, r_inst),
                primary,
                stability,
                names=("gate", "recipe"),
                ab=False,
            )
        judged = [m for m in out["metrics"].values() if not m.get("not_scorable")]
        out["passes"] = bool(judged) and all(
            m["primary"]["contains_zero"] and not m["primary"]["decided"] for m in judged
        )
        report["suites"][suite] = out
    report["passes"] = all(s["passes"] for s in report["suites"].values())
    return report


def main_parity(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="compare.py parity", description="paired gate vs recipe")
    p.add_argument("--gate-runs", required=True, help="gate.py's --out (the unit indexes)")
    p.add_argument("--gate-parquet", required=True)
    p.add_argument("--recipe-parquet", required=True)
    p.add_argument("--recipe-arm", required=True, help="the recipe's arm_id")
    p.add_argument("--recipe-model", required=True, help="the recipe's Questioner model id")
    p.add_argument("--recipe-grid", action="append", default=[])
    p.add_argument("--gate-sidecar", default=None, help="answer-metrics sidecar (gate)")
    p.add_argument("--recipe-sidecar", default=None, help="answer-metrics sidecar (recipe)")
    a = p.parse_args(argv)
    try:
        report = parity(
            gate_runs=Path(a.gate_runs),
            gate_parquet=Path(a.gate_parquet),
            recipe_parquet=Path(a.recipe_parquet),
            recipe_arm=a.recipe_arm,
            recipe_model=a.recipe_model,
            recipe_grids=a.recipe_grid,
            gate_sidecar=Path(a.gate_sidecar) if a.gate_sidecar else None,
            recipe_sidecar=Path(a.recipe_sidecar) if a.recipe_sidecar else None,
        )
    except CompareError as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passes"] else 1


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def bootstrap_ci(
    values: Mapping[Unit, float], *, n_boot: int = N_BOOT, seed: int = 0
) -> tuple[float, float] | None:
    """95% percentile interval of the mean, resampling TASKS (a task's seeds move together)."""
    by_task: dict[str, list[float]] = {}
    for (task, _), v in values.items():
        by_task.setdefault(task, []).append(v)
    tasks = sorted(by_task)
    if not tasks:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        pick = [rng.choice(tasks) for _ in tasks]
        vals = [v for t in pick for v in by_task[t]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * (n_boot - 1))], means[int(0.975 * (n_boot - 1))]


def row(
    gate: Mapping[Unit, float], recipe: Mapping[Unit, float], units: Sequence[Unit]
) -> dict[str, Any]:
    missing = [u for u in units if u not in recipe]
    if missing:
        raise CompareError(f"the recipe has no run for {len(missing)} unit(s), e.g. {missing[:3]}")
    g = mean([gate[u] for u in units])
    r_values = {u: recipe[u] for u in units}
    ci = bootstrap_ci(r_values)
    return {
        "n": len(units),
        "gate": None if g is None else round(g, 4),
        "recipe": None if not units else round(mean(list(r_values.values())) or 0.0, 4),
        "recipe_ci95": None if ci is None else [round(ci[0], 4), round(ci[1], 4)],
        "within": None if g is None or ci is None else ci[0] <= g <= ci[1],
    }


def compare_suite(
    suite: str,
    index: Sequence[Mapping[str, Any]],
    gate_scores: Mapping[Unit, Mapping[str, float]],
    recipe_scores: Mapping[Unit, Mapping[str, float]],
) -> dict[str, Any]:
    planned = [(str(r["task_id"]), int(r["seed"])) for r in index]
    ok = [(str(r["task_id"]), int(r["seed"])) for r in index if r["status"] == "ok"]
    no_rep = [
        (str(r["task_id"]), int(r["seed"]))
        for r in index
        if r["status"] == "ok" and r.get("seek_stop_cause") != "repeat_guard"
    ]
    out: dict[str, Any] = {
        "units": len(planned),
        "ok": len(ok),
        "excluded": len(planned) - len(ok),
        "repeat_guard": len(ok) - len(no_rep),
        "metrics": {},
    }
    for metric in METRICS:
        gate = {u: v[metric] for u, v in gate_scores.items() if metric in v}
        recipe = {u: v[metric] for u, v in recipe_scores.items() if metric in v}
        if not gate and not recipe:
            continue
        missing_gate = [u for u in ok if u not in gate]
        if missing_gate:
            raise CompareError(f"{suite}: {len(missing_gate)} ok gate unit(s) have no {metric}")
        failed = {u: gate.get(u, 0.0) if u in ok else 0.0 for u in planned}
        out["metrics"][metric] = {
            "primary": row(gate, recipe, ok),
            "sensitivity": row(failed, recipe, planned),
            "no_repeat": row(gate, recipe, no_rep),
        }
    out["passes"] = all(m["primary"]["within"] for m in out["metrics"].values())
    return out


def main_contrast(argv: Sequence[str]) -> int:
    p = argparse.ArgumentParser(prog="compare.py contrast", description="gate root A vs B")
    for side in ("a", "b"):
        p.add_argument(f"--{side}-runs", required=True, help=f"gate root {side.upper()} (--out)")
        p.add_argument(f"--{side}-parquet", required=True)
        p.add_argument(
            f"--{side}-sidecar",
            default=None,
            help=f"answer-metrics sidecar for {side.upper()} (both or neither)",
        )
    p.add_argument(
        "--allow-source-problems",
        action="store_true",
        help="contrast a root whose seek calls lost their sources (report it as void)",
    )
    a = p.parse_args(argv)
    try:
        report = contrast(
            a_runs=Path(a.a_runs),
            a_parquet=Path(a.a_parquet),
            b_runs=Path(a.b_runs),
            b_parquet=Path(a.b_parquet),
            a_sidecar=Path(a.a_sidecar) if a.a_sidecar else None,
            b_sidecar=Path(a.b_sidecar) if a.b_sidecar else None,
            allow_source_problems=a.allow_source_problems,
        )
    except CompareError as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Exit 0: passes; 1: a verdict that does not pass; 2: not comparable, or ANY other
    error (never a traceback, which would read as a verdict-less crash; the message is
    redacted: an exception can carry a URL with credentials)."""
    try:
        return _main(argv)
    except SystemExit:
        raise
    except Exception as e:
        try:
            from pinq_service.redaction import redact
        except ImportError:  # pragma: no cover - src not on the path: the class only
            print(f"compare.py: {type(e).__name__}", file=sys.stderr)
            return 2
        print(f"compare.py: {type(e).__name__}: {redact(str(e))[:500]}", file=sys.stderr)
        return 2


def _main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["contrast"]:
        return main_contrast(argv[1:])
    if argv[:1] == ["parity"]:
        return main_parity(argv[1:])
    if argv[:1] == ["swapped"]:
        return main_swapped(argv[1:])
    if argv[:1] == ["sensitivity"]:
        return main_sensitivity(argv[1:])
    p = argparse.ArgumentParser(prog="compare.py", description=__doc__.splitlines()[0])
    p.add_argument("--gate-runs", required=True, help="gate.py's --out (the unit indexes)")
    p.add_argument("--gate-parquet", required=True)
    p.add_argument("--recipe-parquet", required=True)
    p.add_argument("--recipe-inquirer", required=True, help="the recipe's Questioner model id")
    p.add_argument("--recipe-grid", action="append", default=[])
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    try:
        report: dict[str, Any] = {"suites": {}}
        for suite, index in gate_units(Path(a.gate_runs)).items():
            _readable(Path(a.gate_runs), suite)
            g, g_inst = scores(Path(a.gate_parquet), arm=GATE_ARM, suite=suite)
            r, r_inst = scores(
                Path(a.recipe_parquet),
                arm=RECIPE_ARM,
                suite=suite,
                inquirer=a.recipe_inquirer,
                grids=a.recipe_grid,
            )
            if len(g_inst) != 1 or g_inst != r_inst:
                raise CompareError(
                    f"{suite}: scorer/graph differ (gate {sorted(g_inst)}, recipe "
                    f"{sorted(r_inst)}): score both with the same scorer"
                )
            report["suites"][suite] = compare_suite(suite, index, g, r)
            report["suites"][suite]["scorer_hash"], report["suites"][suite]["graph_version"] = next(
                iter(g_inst)
            )
        report["passes"] = all(s["passes"] for s in report["suites"].values())
    except CompareError as e:
        print(f"compare.py: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passes"] else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
