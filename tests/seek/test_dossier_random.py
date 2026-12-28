"""Random whole runs of the `dossier` format, seeded: what must hold in every one (a review found
most of its defects this way). Each passage of the library has a code of its own, and the scripted models say of a passage
only what names its code, so a label, a quote or a verdict that is given to another passage shows."""

from __future__ import annotations

import json
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import pytest
from tests.seek.test_driver import STOP, TENANT, FakeFactory, FakeSource, LLMs, ask, req

from pinq_service import dossier as d
from pinq_service.driver import SeekDriver, SeekOutcome
from pinq_service.models import DossierOut
from pinq_service.settings import Settings
from pinq_service.sources.base import APPLIES_ARG, ResultItem, ToolCall, ToolResult

SEEDS = range(40)
NO_FORM = "No form is needed for this."
PASSAGE = re.compile(r"<<<E(\d+) n=([0-9a-f]+)\n([^\n]*)\n(.*?)\nE\1 n=\2>>>", re.S)
CODE = re.compile(r"K-(\d+)-Q")
RULE = "Whoever does thing {0} must hand in form K-{0}-Q before the visit takes place."
MALFORMED = (
    "",
    "no json here",
    '{"passages": 3}',
    '{"steps": 3}',
    '{"passages": [], "answer": ""}',
)
NEED = "What must I do for my case?"
CASE = "I own a house by the river. My shop sells old boats. It has a yard, one chimney stack."


def code(text: str) -> int:
    m = CODE.search(text)
    assert m, text
    return int(m[1])


@dataclass
class Reply:
    """A verdict call's usable reply: its answer ("" for one without a source), and the codes of what that cites and of
    what it calls "no"."""

    answer: str
    cites: set[int]
    no: set[int]


@dataclass
class Models:
    """Every model of a run. What it says depends on the seed and the prompt only; `faults`: how often it raises, and
    how often its reply is malformed; `withdraws`: how often a last call says "no" of a passage judged before, and
    `blank`: how often a reply has no answer, over the one in four that has none anyway; `unsourced`: how often it has
    one without a source instead."""

    seed: int
    faults: tuple[float, float]
    settles: float
    misses: float
    said: dict[int, set[str]] = field(default_factory=lambda: defaultdict(set))  # code -> verdicts
    replies: list[Reply] = field(default_factory=list)
    withdraws: float = 0.0
    blank: float = 0.0
    unsourced: float = 0.0

    def rng(self, *of: Any) -> random.Random:
        return random.Random(repr((self.seed, *of)))

    def failed(self, r: random.Random) -> str | None:
        x, (raises, malformed) = r.random(), self.faults
        if x < raises:
            raise RuntimeError("scripted")
        return r.choice(MALFORMED) if x < raises + malformed else None

    def assessor(self, prompt: str) -> str:
        r = self.rng("assessor", prompt)
        if (bad := self.failed(r)) is not None:
            return bad
        shown = {int(m[1]): m[4] for m in PASSAGE.finditer(prompt)}
        asked = prompt.partition("NOT JUDGED YET\n")[2].split("\n", 1)[0]
        to_judge = [int(n) for n in re.findall(r"E(\d+)", asked)] if asked else list(shown)
        entries: list[dict[str, Any]] = []
        for n in to_judge:
            verdict = r.choices(["answers", "applies", "maybe", "no", ""], [2, 6, 4, 12, 1])[0]
            if verdict:
                self.said[code(shown[n])].add(verdict)
                do = [f"Hand in form K-{code(shown[n])}-Q."]
                entries.append({"passage": f"E{n}", "verdict": verdict, "do": do, "quote": shown[n]})  # fmt: skip
        r.shuffle(entries)
        cites = r.sample(list(shown), min(len(shown), r.randrange(4)))
        if self.blank and r.random() < self.blank:
            cites = []
        answer = " ".join(f"Form K-{code(shown[n])}-Q is needed [E{n}]." for n in cites)
        said = answer
        if self.unsourced and not cites and r.random() < self.unsourced:
            said = NO_FORM
        judged = [n for n in shown if n not in to_judge]
        gone = [n for n in judged if self.withdraws and r.random() < self.withdraws]
        for n in gone:
            self.said[code(shown[n])].add("no")
        if entries or gone or not to_judge:
            no = {code(e["quote"]) for e in entries if e["verdict"] == "no"}
            no |= {code(shown[n]) for n in gone}
            self.replies.append(Reply(answer, {code(shown[n]) for n in cites}, no))
        missing = [f"what is unknown {r.randrange(10**6)}" for _ in range(r.randrange(1, 4))]
        return json.dumps(
            {
                "answer": said,
                "missing": missing if r.random() < self.misses else [],
                "settled": r.random() < self.settles,
                "passages": entries,
                "no": [f"E{n}" for n in gone],
            }
        )

    def planner(self, prompt: str) -> str:
        r = self.rng("planner", prompt)
        if (bad := self.failed(r)) is not None:
            return bad
        plan = {k: [{"query": f"{k} {r.randrange(10**6)}"} for _ in range(r.randrange(4))]
                for k in ("searches", "situation")}  # fmt: skip
        return json.dumps({"organisation": ""} | plan)

    def how_to(self, prompt: str) -> str:
        r = self.rng("how_to", prompt)
        if (bad := self.failed(r)) is not None:
            return bad
        titles = re.findall(r'^T(\d+) "([^"]*)"', prompt, re.M)
        steps = [{"step": f"read {t}", "page": f"T{n}", "title": t} for n, t in titles]
        return json.dumps({"steps": r.sample(steps, min(len(steps), r.randrange(5)))})


@dataclass
class One:
    out: SeekOutcome
    models: Models
    library: list[tuple[str, str, str]]  # (document, title, text) of the passage with each code
    settings: Settings
    llms: LLMs

    @property
    def block(self) -> DossierOut:
        assert self.out.response.dossier is not None
        return self.out.response.dossier

    @property
    def readings(self) -> list[dict[str, Any]]:
        return self.out.dossier["readings"]  # type: ignore[no-any-return]


def one(
    seed: int,
    faults: tuple[float, float] = (0.0, 0.0),
    n_passages: int = 0,
    clock: Callable[[], float] = time.monotonic,
    rounds: int = 1,
    withdraws: float = 0.0,
    blank: float = 0.0,
    unsourced: float = 0.0,
    **settings: Any,
) -> One:
    r = random.Random(repr(("run", seed)))
    per_page = r.choice([1, 2, 5])
    library = [
        (f"doc{i // per_page}", f"Page {i // per_page} of the guide", RULE.format(i))
        for i in range(n_passages or r.choice([3, 10, 40, 80, 200]))
    ]
    models = Models(seed, faults, settles=r.choice([0, 0.3, 0.8]), misses=r.choice([0, 0.5, 1]))
    models.withdraws, models.blank, models.unsourced = withdraws, blank, unsourced

    def search(call: ToolCall, t: float) -> ToolResult:
        query, at = str(call.arguments["query"]), range(len(library))
        q = models.rng("search", query, bool(call.arguments.get(APPLIES_ARG)))
        found = q.sample(at, min(len(at), q.choice([0, 2, 5, 12, 30])))
        page = [i for i in at if library[i][1] == query]
        kept = list(dict.fromkeys([*page, *found]))[: int(call.arguments["k"])]
        items = [ResultItem(text=x, doc_id=doc, title=title) for doc, title, x in map(library.__getitem__, kept)]  # fmt: skip
        return ToolResult(call=call, items=tuple(items))

    asks = iter([ask(f"question {i}") if r.random() < 0.7 else STOP for i in range(9)])
    llms = LLMs(
        {role: say for name, say in (("planner", models.planner), ("assessor", models.assessor))
         for role in (name, f"{name}_backup")}
        | {"how_to": models.how_to, "inquirer": lambda p: next(asks, STOP), "drafter": lambda p: "draft"}
    )  # fmt: skip
    own: dict[str, Any] = {
        "dossier_questioner": "directed",
        "dossier_assess_part": r.choice([0, 5, 10, 20, 40]),
        "dossier_max_passages": r.choice([5, 20, 60, 150, 300]),
        "dossier_max_questions": r.choice([0, 0, 1, 3]),
        "dossier_follow_ups": r.choice([0, 6]),
        "dossier_missing_rounds": rounds,
    }
    s = Settings(**own | settings)
    factory = FakeFactory(**{"hosted:wiki": lambda n: FakeSource("hosted:wiki", behaviour=search)})
    driver = SeekDriver(s, source_factory=factory, llm_factory=llms, clock=clock)
    body = {"need": NEED, "context": CASE, "want": {"format": "dossier"}}
    return One(
        driver.execute(req(**body), tenant=TENANT, run_id=f"r{seed}"), models, library, s, llms
    )


@cache
def runs(faults: bool = True, **settings: Any) -> list[One]:
    kw = {"withdraws": 0.2} | settings
    got = [one(seed, (0.08, 0.08) if faults else (0.0, 0.0), **kw) for seed in SEEDS]
    return [x for x in got if x.block.status == "ok"]


# (order of the questions; with "directed", rounds of the search for what is missing)
ORDERS = [("directed", 1), ("directed", 2), ("directed", 4), ("auto", 1), ("always", 1)]


@pytest.mark.parametrize(("mode", "rounds"), ORDERS)
def test_every_label_quote_and_verdict_is_of_the_passage_it_stands_at(
    mode: str, rounds: int
) -> None:
    n_checks = n_pages = 0
    for x in runs(dossier_questioner=mode, dossier_how_to_pages=6, rounds=rounds):
        r, text = x.out.response, {e.id: e for e in x.out.evidence_full}
        labels = dict(r.answer.citation_map)
        assert len(set(labels.values())) == len(labels) == len(r.answer.citation_map)
        assert len({e.id for e in r.evidence}) == len(r.evidence)
        for of, label in re.findall(r"form K-(\d+)-Q is needed \[(E\d+)\]", r.answer.text, re.I):
            assert code(text[labels[label]].text) == int(of)
        for c in x.block.checks:
            n_checks += 1
            source = text[c.evidence_id]
            assert labels[c.label] == c.evidence_id and c.quote in source.text
            assert (c.doc_id, c.title) == (source.doc_id, source.title)
            assert code(c.instruction) == code(source.text)
            assert c.verdict in x.models.said[code(source.text)]
        for uid, verdict in x.out.dossier["verdict_of"]:
            assert verdict in x.models.said[code(text[uid].text)]
        assert x.block.dropped_unquoted == 0 and x.block.unverified_values == ()
        for page in x.block.how_to.pages if x.block.how_to else ():
            n_pages += 1
            assert [labels[label] for label in page.labels] == list(page.evidence_ids)
            assert {text[uid].doc_id for uid in page.evidence_ids} == {page.doc_id}
            assert page.step == f"read {page.title}"
            whole = sum(doc == page.doc_id for doc, _, _ in x.library)
            assert page.cut or len(page.labels) == whole
    assert n_checks > 50 and n_pages > 20


@pytest.mark.parametrize(("mode", "rounds"), ORDERS)
@pytest.mark.parametrize("most", [5, 20, 60])
def test_a_rule_that_applied_once_is_not_gone_after_a_later_call(
    mode: str, rounds: int, most: int
) -> None:
    twice = 0
    kw = {"dossier_max_passages": most, "dossier_max_questions": 3}
    for x in runs(False, dossier_questioner=mode, rounds=rounds, **kw):
        verdicts = {uid: v for uid, v in x.out.dossier["verdict_of"] if v != "no"}
        twice += len(x.readings) > 1
        for reading in x.readings:
            applied = {uid for uid, v in reading["verdicts"] if v in ("applies", "maybe")}
            assert applied <= verdicts.keys()
    assert (twice > 4) is (mode != "always")


@pytest.mark.parametrize(("mode", "rounds"), ORDERS)
@pytest.mark.parametrize("faults", [False, True])
def test_an_answer_is_followed_by_none_only_when_a_passage_it_cites_was_called_no(
    mode: str, rounds: int, faults: bool
) -> None:
    told: Counter[str] = Counter()
    unsourced = 0
    kw = {"dossier_questioner": mode, "rounds": rounds, "dossier_max_questions": 3, "blank": 0.5}
    kw["unsourced"] = 0.4
    for x in runs(faults, dossier_assess_part=20, **kw):
        a, b, replies = x.out.response.answer, x.block, x.models.replies
        how = x.readings[-1]["answered"]
        told[how] += 1
        given = [r for r in replies if r.answer]
        assert bool(a.text) is (how in ("yes", "earlier")) and a.hedged is (how != "yes")
        if NO_FORM in a.text:  # it has no source: only as it always was in the other orders
            assert mode != "directed" and how == "yes" and not b.settled
            unsourced += 1
        assert (d.STANDS in b.not_done) is (how == "earlier")
        assert (d.WITHDRAWN in x.out.response.warnings) is (how == "withdrawn")
        if how == "earlier":  # nothing that the last call says speaks against it
            assert not b.settled and not b.complete
            assert {int(n) for n in CODE.findall(a.text)}.isdisjoint(replies[-1].no)
        elif how == "withdrawn":
            assert not b.settled
            assert any(r.cites & later.no for r in given for later in replies if later is not r)
        elif how == "no":
            assert not given
    assert told["yes"] > 5 and told["earlier"] + told["withdrawn"] > 0
    assert bool(unsourced) is (mode != "directed")


@pytest.mark.parametrize("faults", [False, True])
@pytest.mark.parametrize("asks", [0, 3])
@pytest.mark.parametrize("most", [5, 150])
@pytest.mark.parametrize("rounds", [1, 2, 3, 4])
def test_every_passage_found_is_judged_or_counted_and_never_more_than_the_limit(
    faults: bool, asks: int, most: int, rounds: int
) -> None:
    """`directed`. The numbers that `not_done` begins its sentences with are, together, the passages without a verdict."""
    left = 0
    kw = {"dossier_max_questions": asks, "dossier_max_passages": most, "rounds": rounds}
    for x in runs(faults, n_passages=200, **kw):
        b = x.block
        assert b.passages_judged <= most
        assert b.passages_judged == len(x.out.dossier["verdict_of"]) == sum(b.verdicts.values())
        counted = sum(
            int(m[0]) for s in b.not_done if (m := re.match(r"\d+(?= .*\bpassages?\b)", s))
        )
        assert b.passages_found - b.passages_judged == counted, b.not_done
        left += counted
    assert left > 5


@pytest.mark.parametrize(("mode", "rounds"), ORDERS)
def test_the_last_call_is_shown_no_passage_twice(mode: str, rounds: int) -> None:
    n = 0
    for x in runs(dossier_questioner=mode, rounds=rounds):
        for reading in x.readings:
            read = reading.get("last_read", [])
            n += bool(read)
            assert len(read) == len(set(read))
    assert n > (5 if mode == "directed" else 2)
