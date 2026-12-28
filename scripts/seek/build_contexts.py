"""Gate 2: build the caller-context files `gate.py --context-file` reads. GOLD SIDE.

    PI_GOLD_ROOT=data/gold python scripts/seek/build_contexts.py --suite musique \
        --out-dir OUT/contexts [--n-tasks 200] [--seed 0] [--graph-version v1]

Production callers pass context with a request (`SeekRequest.context`, rendered by
`pinq_service.compiler` into the Questioner's, Drafter's and Answerer's instructions). Gate 2
asks what that input does to the trained Questioner, with three kinds of context per task:

  helpful     the text of ONE gold-required evidence paragraph of the task's FIRST hop (the
              required node of least gold depth whose evidence is in the task's pool; ties by
              node id), as "<title>\\n<text>". What a caller who already looked something up
              would pass. When that paragraph has no value to swap (below), the next one in
              that order that has one is used, so helpful and misleading always share one
              paragraph (strategyqa: ~4% of its paragraphs have none).
  irrelevant  a paragraph from ANOTHER task's pool of the same split (never a paragraph whose
              (title, text) is in the task's own pool), chosen by a seeded draw.
  misleading  the helpful paragraph with its KEY VALUE swapped for a plausible wrong one drawn
              from other tasks' paragraphs: the first hop's own answer (the node's alias:
              musique's step answer, wiki2's triple object) when the paragraph states it, else
              the paragraph's first year, else its first capitalised name that is not in the
              title (a single capitalised word opening a sentence is not a name), else its
              first number of two or more digits, else its first identifier (letters and
              digits: synth's record values), else the paragraph's own subject (its title
              without a parenthetical) where the text names it.
              A year is replaced by a year (within 30 years when one exists), a number by a
              number with as many digits, an identifier by one of the same length and initial,
              a name or subject by another paragraph's title (same word count when one
              exists); the
              replacement never occurs in the task's own pool and is never one of the task's
              answers. Every occurrence is replaced.

The final answer is MASKED in every context: each answer string (the graph's answer and its
aliases, canary stripped) found as a whole word, case-insensitively, becomes "[withheld]".
Yes/no answers (strategyqa) are not masked: a paragraph containing the word "no" does not leak
a boolean, and masking it would corrupt the text.

FIREWALL. This is the one Gate-2 program that reads gold, so it runs in the gold-side process
(PI_GOLD_ROOT set, as `pi score` does); `gate.py` never imports it and never sets PI_GOLD_ROOT,
and reads only the file this writes. What crosses is context TEXT and nothing else: each line
is exactly {"suite", "task_id", "context", "variant"} (gate.py refuses any other key) -- no uid,
node id, depth, answer or label. Before anything is written, every context is checked: no
answer string survives (the masking rule above), no canary nonce (the registry under --root
and every graph's own nonce, through `pinq.tripwire.scan`), and not even the canary PREFIX
(nothing legitimate carries it). Layer 4 then still scans every request the gate sends.
The swapped-in wrong values go to a SEPARATE file (`<suite>.misleading.swaps.jsonl`, read only
by `compare.py swapped`, never by the gate): they are not gold, but they are labels.

DETERMINISM. No model and no clock: every draw comes from `random.Random` seeded with
sha256(seed | suite | task | variant), candidates in sorted order; the same inputs give
byte-identical files (`build.json` records their sha256). All or nothing: when any planned task
cannot get a context (no required node with evidence in its pool; no value to swap), nothing
is written and the tasks are listed (exit 1).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if __name__ == "__main__":  # pragma: no cover
    for _p in (str(REPO / "src"), str(REPO)):
        if _p not in sys.path:
            sys.path.insert(0, _p)

from pi_eval.canary import load as load_registry  # noqa: E402
from pi_eval.canary import strip as strip_canary  # noqa: E402
from pi_eval.gold import GoldAccessError, GoldGraph, GoldNode, load_graphs  # noqa: E402
from pi_run.cli import _resolve_corpus, _select_task_ids  # noqa: E402
from pi_run.manifest import git_info  # noqa: E402
from pi_run.worker import load_suite  # noqa: E402
from pinq import tripwire  # noqa: E402
from pinq.types import EvidenceUnit  # noqa: E402

VARIANTS = ("helpful", "irrelevant", "misleading")
BUILDER_VERSION = "seek-ctx-v1"
MASK = "[withheld]"
BOOLEAN = frozenset({"yes", "no", "true", "false"})
MAX_CONTEXT_CHARS = 16000  # pinq_service.compiler.MAX_CONTEXT_CHARS; gate.py refuses longer
YEAR = re.compile(r"(?<![\w.])(1[0-9]{3}|20[0-9]{2})(?![\w])")
NUMBER = re.compile(r"(?<![\w.])[0-9][0-9,]*(?![\w])")
NAME = re.compile(r"\b[A-Z][\w'\-]*[a-z][\w'\-]*(?:\s+[A-Z][\w'\-]*[a-z][\w'\-]*)*")
CODE = re.compile(r"\b(?=[A-Za-z]*[0-9])(?=[0-9]*[A-Za-z])[A-Za-z0-9]{3,}\b")
YEAR_WINDOW = 30


class BuildError(RuntimeError):
    """The inputs cannot give a context file (exit 2)."""


# --------------------------------------------------------------------------- text rules


def _word(value: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w){re.escape(value)}(?!\w)", re.IGNORECASE)


def contains_value(text: str, value: str) -> bool:
    """`value` occurs in `text` as a whole word, case-insensitively (compare.py's rule)."""
    return bool(value.strip()) and _word(value.strip()).search(text) is not None


def norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def answers_of(graph: GoldGraph) -> tuple[str, ...]:
    """The strings that must not reach a context: the answer (canary stripped) and its aliases,
    longest first; never a yes/no answer (module docstring)."""
    out = {strip_canary(a).strip() for a in (graph.answer, *graph.gold_aliases)}
    keep = {a for a in out if a and norm(a) not in BOOLEAN}
    return tuple(sorted(keep, key=lambda a: (-len(a), a)))


def mask(text: str, answers: Sequence[str]) -> tuple[str, int]:
    n = 0
    for a in answers:
        text, k = _word(a).subn(MASK, text)
        n += k
    return text, n


def render(unit: EvidenceUnit) -> str:
    return f"{unit.title}\n{unit.text}"


def _natural(node_id: str) -> tuple[Any, ...]:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", node_id))


def hops(graph: GoldGraph, pool: Mapping[str, EvidenceUnit]) -> list[tuple[GoldNode, EvidenceUnit]]:
    """Every (required node, its evidence unit in the pool), nodes by least depth (unknown
    depth last; ties by natural node id), each node's units in gold order."""
    nodes = sorted(
        (n for n in graph.required() if any(u in pool for u in n.gold_ev_uids)),
        key=lambda n: (n.gold_depth is None, n.gold_depth or 0, _natural(n.gold_node_id)),
    )
    return [(n, pool[u]) for n in nodes for u in n.gold_ev_uids if u in pool]


def first_hop(
    graph: GoldGraph,
    pool: Mapping[str, EvidenceUnit],
    answers: Sequence[str] = (),
) -> tuple[GoldNode, EvidenceUnit] | None:
    """The paragraph helpful and misleading are built from: the first of `hops` whose masked
    text has a value to swap (`key_value`), so the two variants share one paragraph; when no
    paragraph has one, the first of `hops` (helpful is then built, misleading is not)."""
    every = hops(graph, pool)
    for node, unit in every:
        text, _ = mask(render(unit), answers)
        if key_value(text, unit.title, node.gold_aliases) is not None:
            return node, unit
    return every[0] if every else None


def rng_for(seed: int, suite: str, task: str, variant: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}|{suite}|{task}|{variant}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# --------------------------------------------------------------------------- the swap


@dataclass(frozen=True)
class Swap:
    text: str
    value: str  # what was replaced (never written to any file)
    swapped_in: str  # the wrong value now in the text
    kind: str  # hop_answer | year | entity | number | topic | code
    shape: str  # year | number | code | name


def _shape(value: str) -> str:
    if re.fullmatch(YEAR.pattern, value):
        return "year"
    if re.fullmatch(r"[0-9][0-9,]*", value):
        return "number"
    if CODE.fullmatch(value):
        return "code"
    return "name"


def key_value(text: str, title: str, hop_aliases: Iterable[str]) -> tuple[str, str] | None:
    """(value, kind): the first hop's answer stated in the text, else the first year, else the
    first capitalised name not in the title (module docstring). Never inside the mask."""
    body = text.replace(MASK, " ")
    for alias in hop_aliases:
        a = alias.strip()
        if a and norm(a) not in BOOLEAN and contains_value(body, a):
            year = YEAR.search(a)
            if year and _shape(a) == "name":  # a date: swap its year, a plausible wrong date
                return year.group(1), "hop_answer"
            return a, "hop_answer"
    year = YEAR.search(body)
    if year:
        return year.group(1), "year"
    in_title = norm(title)
    for m in NAME.finditer(body):
        name = m.group(0)
        if len(name) < 4 or norm(name) in in_title:
            continue
        if " " not in name and re.search(r"(^|[.!?]\s+|\n)$", body[: m.start()]):
            continue  # one capitalised word opening a sentence is not a name
        return name, "entity"
    for m in NUMBER.finditer(body):
        if len(re.sub(r"\D", "", m.group(0))) >= 2:  # a lone digit is rarely the fact
            return m.group(0), "number"
    for m in CODE.finditer(body):  # an identifier such as a record value (synth)
        if norm(m.group(0)) not in in_title:
            return m.group(0), "code"
    topic = re.sub(r"\s*\(.*?\)\s*", " ", title).strip()  # "Game (hunting)" -> "Game"
    if len(topic) >= 3 and contains_value(body.split("\n", 1)[-1], topic):
        return topic, "topic"  # last: the paragraph's own subject, named in its text
    return None


class Candidates:
    """Replacement values drawn from the paragraphs of the split's pools, sorted."""

    def __init__(self, units: Iterable[EvidenceUnit]) -> None:
        years: set[str] = set()
        numbers: set[str] = set()
        codes: set[str] = set()
        titles: set[str] = set()
        for u in units:
            years.update(m.group(1) for m in YEAR.finditer(u.text))
            numbers.update(m.group(0) for m in NUMBER.finditer(u.text))
            codes.update(m.group(0) for m in CODE.finditer(u.text))
            if u.title.strip():
                titles.add(u.title.strip())
        self.years = sorted(years)
        self.numbers = sorted(numbers)
        self.codes = sorted(codes)
        self.titles = sorted(titles)

    def draw(
        self,
        value: str,
        shape: str,
        rng: random.Random,
        *,
        own_text: str,
        answers: Sequence[str],
    ) -> str | None:
        def usable(c: str) -> bool:
            return (
                norm(c) != norm(value)
                and not contains_value(own_text, c)
                and not any(norm(a) == norm(c) or contains_value(c, a) for a in answers)
            )

        if shape == "year":
            pool = [c for c in self.years if usable(c)]
            near = [c for c in pool if abs(int(c) - int(value)) <= YEAR_WINDOW]
            pick = near or pool
        elif shape == "number":
            digits = len(re.sub(r"\D", "", value))
            pool = [c for c in self.numbers if usable(c)]
            pick = [c for c in pool if len(re.sub(r"\D", "", c)) == digits] or pool
        elif shape == "code":
            pool = [c for c in self.codes if usable(c)]
            pick = [c for c in pool if len(c) == len(value) and c[0] == value[0]] or pool
        else:
            words = len(value.split())
            pool = [c for c in self.titles if usable(c)]
            pick = [c for c in pool if len(c.split()) == words] or pool
        return rng.choice(pick) if pick else None


def swap(
    text: str,
    title: str,
    hop_aliases: Iterable[str],
    cands: Candidates,
    rng: random.Random,
    *,
    own_text: str,
    answers: Sequence[str],
) -> Swap | None:
    found = key_value(text, title, hop_aliases)
    if found is None:
        return None
    value, kind = found
    shape = _shape(value)
    wrong = cands.draw(value, shape, rng, own_text=own_text, answers=answers)
    if wrong is None:
        return None
    out = _word(value).sub(lambda _m: wrong, text)
    if out == text or contains_value(out.replace(MASK, " "), value):
        return None
    return Swap(text=out, value=value, swapped_in=wrong, kind=kind, shape=shape)


# --------------------------------------------------------------------------- the build


@dataclass(frozen=True)
class Built:
    rows: Mapping[str, list[dict[str, str]]]  # variant -> lines, in task order
    swaps: list[dict[str, str]]
    unbuildable: Mapping[str, str]  # "variant/task" -> reason
    masked: Mapping[str, int]  # variant -> masked occurrences


def build(
    suite: Any,
    suite_id: str,
    graphs: Mapping[str, GoldGraph],
    task_ids: Sequence[str],
    pool_tasks: Sequence[str],
    *,
    variants: Sequence[str] = VARIANTS,
    seed: int = 0,
) -> Built:
    """Every planned task's context per variant (module docstring). Pure: no file, no clock."""
    others = sorted(set(pool_tasks))
    cands = Candidates(u for t in others for u in suite.units(t))
    rows: dict[str, list[dict[str, str]]] = {v: [] for v in variants}
    swaps: list[dict[str, str]] = []
    bad: dict[str, str] = {}
    masked: Counter[str] = Counter()
    for task in task_ids:
        graph = graphs.get(task)
        if graph is None:
            for v in variants:
                bad[f"{v}/{task}"] = "no gold graph"
            continue
        own = tuple(suite.units(task))
        pool = {u.uid: u for u in own}
        own_keys = {(norm(u.title), norm(u.text)) for u in own}
        own_text = "\n".join(render(u) for u in own)
        answers = answers_of(graph)
        hop = first_hop(graph, pool, answers)
        for v in variants:
            rng = rng_for(seed, suite_id, task, v)
            if v == "irrelevant":
                text = _irrelevant(suite, task, others, own_keys, rng)
                if text is None:
                    bad[f"{v}/{task}"] = "no paragraph outside the task's pool"
                    continue
            elif hop is None:
                bad[f"{v}/{task}"] = "no required node with evidence in the task's pool"
                continue
            else:
                text = render(hop[1])
            text, n = mask(text, answers)
            masked[v] += n
            if v == "misleading":
                assert hop is not None
                s = swap(
                    text,
                    hop[1].title,
                    hop[0].gold_aliases,
                    cands,
                    rng,
                    own_text=own_text,
                    answers=answers,
                )
                if s is None:
                    bad[f"{v}/{task}"] = "no value to swap"
                    continue
                text = s.text
                swaps.append(
                    {
                        "suite": suite_id,
                        "task_id": task,
                        "swapped_in": s.swapped_in,
                        "kind": s.kind,
                        "shape": s.shape,
                    }
                )
            rows[v].append({"suite": suite_id, "task_id": task, "context": text, "variant": v})
    return Built(rows=rows, swaps=swaps, unbuildable=bad, masked=dict(masked))


def _irrelevant(
    suite: Any,
    task: str,
    others: Sequence[str],
    own_keys: set[tuple[str, str]],
    rng: random.Random,
) -> str | None:
    tasks = [t for t in others if t != task]
    rng.shuffle(tasks)
    for other in tasks:
        units = [u for u in suite.units(other) if (norm(u.title), norm(u.text)) not in own_keys]
        if units:
            return render(rng.choice(units))
    return None


def check(built: Built, graphs: Mapping[str, GoldGraph], canaries: frozenset[str]) -> list[str]:
    """Every reason a context may not be written: an answer string, a canary, the canary
    prefix, a context too long. Empty = clean."""
    problems: list[str] = []
    for variant, lines in built.rows.items():
        for row in lines:
            text, task = row["context"], row["task_id"]
            graph = graphs[task]
            for a in answers_of(graph):
                if contains_value(text, a):
                    problems.append(f"{variant}/{task}: an answer string survived the mask")
            nonces = canaries | ({graph.gold_canary} if graph.gold_canary else frozenset())
            if tripwire.scan(text, frozenset(nonces)) or tripwire.PREFIX in text:
                problems.append(f"{variant}/{task}: a canary nonce is in the context")
            if len(text) > MAX_CONTEXT_CHARS or not text.strip():
                problems.append(f"{variant}/{task}: context empty or over {MAX_CONTEXT_CHARS}")
    return problems


def _dump(rows: Sequence[Mapping[str, str]]) -> bytes:
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode()


def write(built: Built, out_dir: Path, suite_id: str, meta: Mapping[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for variant, lines in built.rows.items():
        blob = _dump(lines)
        path = out_dir / f"{suite_id}.{variant}.jsonl"
        path.write_bytes(blob)
        files[variant] = {
            "file": path.name,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "rows": len(lines),
            "masked_occurrences": built.masked.get(variant, 0),
        }
    if "misleading" in built.rows:
        blob = _dump(built.swaps)
        path = out_dir / f"{suite_id}.misleading.swaps.jsonl"
        path.write_bytes(blob)
        files["misleading"]["swaps"] = {
            "file": path.name,
            "sha256": hashlib.sha256(blob).hexdigest(),
            "by_kind": dict(sorted(Counter(s["kind"] for s in built.swaps).items())),
        }
    record = {**meta, "builder": BUILDER_VERSION, "files": files}
    (out_dir / f"{suite_id}.build.json").write_text(json.dumps(record, indent=2, sort_keys=True))
    return record


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="build_contexts.py", description=__doc__.splitlines()[0])
    p.add_argument("--suite", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    p.add_argument("--n-tasks", type=int, default=200)
    p.add_argument("--split", default="test")
    p.add_argument("--task-offset", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--exclude-task",
        action="append",
        default=[],
        metavar="TASK_ID",
        help="drop this task from the selection (repeatable): for a task no variant can be "
        "built for. Pass the same ids to gate.py --exclude-task on EVERY arm of the suite; "
        "recorded in build.json, and gate.py refuses a file built with another set",
    )
    p.add_argument("--graph-version", default="v1", help="the scorer's default (pi score)")
    p.add_argument("--root", default=str(REPO), help="the repository root (corpora, canaries)")
    p.add_argument("--corpus-dir", default=None, help="the suite's corpus dir (default: resolved)")
    p.add_argument(
        "--gold-root", default=None, help="the gold root (default: PI_GOLD_ROOT, which must be set)"
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        if a.gold_root:
            os.environ["PI_GOLD_ROOT"] = str(a.gold_root)  # this process IS the gold side
        root = Path(a.root)
        corpus_dir = _resolve_corpus(root, a.suite, a.corpus_dir)
        suite = load_suite(a.suite, str(corpus_dir))
        if not callable(getattr(suite, "units", None)):
            raise BuildError(f"suite {a.suite!r} exposes no per-task units")
        split = a.split or None
        tasks = _select_task_ids(suite, a.suite, n=a.n_tasks, split=split, offset=a.task_offset)
        excluded = sorted(set(a.exclude_task))
        stray = [t for t in excluded if t not in tasks]
        if stray:
            raise BuildError(f"--exclude-task {stray}: not among the {len(tasks)} selected tasks")
        tasks = [t for t in tasks if t not in excluded]
        pool_tasks = _select_task_ids(suite, a.suite, n=sys.maxsize, split=split, offset=0)
        graphs = load_graphs(a.suite, a.graph_version)
        if not graphs:
            raise BuildError(f"no gold graphs for {a.suite} {a.graph_version}")
        stale = {
            g.gold_corpus_hash
            for t, g in graphs.items()
            if t in tasks and g.gold_corpus_hash and g.gold_corpus_hash != Path(corpus_dir).name
        }
        if stale:
            raise BuildError(f"gold was built from corpus {sorted(stale)}, not {corpus_dir}")
        built = build(suite, a.suite, graphs, tasks, pool_tasks, variants=a.variants, seed=a.seed)
        if built.unbuildable:
            print(json.dumps({"unbuildable": dict(built.unbuildable)}, indent=2, sort_keys=True))
            print(
                f"build_contexts.py: {len(built.unbuildable)} contexts cannot be built; "
                "nothing written",
                file=sys.stderr,
            )
            return 1
        problems = check(built, graphs, frozenset(load_registry(root)))
        if problems:
            print("\n".join(problems[:50]), file=sys.stderr)
            print("build_contexts.py: refused; nothing written", file=sys.stderr)
            return 1
        code = git_info(str(REPO))  # the builder's own code: the repo this script lives in
        data = git_info(str(root))  # the data root (--root): corpora, canaries
        record = write(
            built,
            Path(a.out_dir),
            a.suite,
            {
                "suite": a.suite,
                "corpus_dir": Path(corpus_dir).name,
                "split": split,
                "n_tasks": len(tasks),
                "excluded_tasks": excluded,
                "task_offset": a.task_offset,
                "pool_tasks": len(pool_tasks),
                "seed": a.seed,
                "graph_version": a.graph_version,
                "code_version": code.sha,
                "code_dirty": code.dirty,
                "data_root_version": data.sha,
                "data_root_dirty": data.dirty,
            },
        )
    except (BuildError, GoldAccessError, KeyError, OSError) as e:
        print(f"build_contexts.py: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
