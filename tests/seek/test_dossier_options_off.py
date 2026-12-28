"""With `dossier_questioner` "auto", the default before `directed`, and `dossier_how_to_pages` 0, neither option exists: what
is sent to the models and to the sources, what a caller gets, what is stored and what a connection lists are, byte
for byte, those of the code before both (`GOLDEN` and `LISTED`, printed by running this file there:
`python -m tests.seek.test_dossier_options_off`). Five differences were made on purpose. Each has a test, which also
says that nothing else differs:

- READINGS, in the stored run only: a record of each reading.
- NO UNREAD DRAFT. A first reading that leaves no time for a question: the loop is not entered, so its first draft,
  which this format does not read, is not paid for or waited for.
- A FAILED LAST CALL IS NAMED (a repair). When the call that reads together what may matter fails, `not_done` says so,
  and so `complete` is false. Before, the parts' answers were joined without a word.
- AN EMPTY ANSWER REPLACES NONE THAT NOTHING SPEAKS AGAINST (a repair). When the last call of a reading, or a later
  reading, gives no answer and an earlier call gave one with a source, that one stands with its passages, `hedged` is
  true, `settled` is false, and `not_done` and the answer's own line say so. Before, the caller got no answer. What the
  models and the sources are asked is the same. When the later reply calls a passage that the earlier answer cites "no",
  there is no answer, as before, and `warnings` and the answer's line say that one was withdrawn (`GONE`). A passage that
  only answered is "no" then, and so no check; nothing else differs.
- A PASSAGE THAT AN EARLIER ANSWER CITES IS READ AGAIN (a repair). A later reading of more passages than
  `dossier_max_passages` leaves out one that did not matter instead (tests/seek/test_dossier_withdrawn.py)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

import pytest
from tests.seek.test_dossier_parts import ANSWERS, APPLIES, by_part, many, reply
from tests.seek.test_dossier_random import PASSAGE
from tests.seek.test_dossier_run import (
    ALWAYS,
    DOCS,
    Clock,
    Run,
    _new_passage,
    boom,
    judge,
    settling,
)
from tests.seek.test_dossier_screen import RULE, keeps
from tests.seek.test_dossier_screen import run as sorted_run

import pinq_service.api.app  # noqa: F401 (before mcp_server, which it imports)
from pinq_service import dossier as d
from pinq_service.mcp_server import summary, tool_definition
from pinq_service.models import REQUEST_FORMATS
from pinq_service.settings import Settings

pytestmark = pytest.mark.usefixtures("auto_order")


def two_answers(prompt: str) -> str:
    """Two parts of many passages have an answer, so what matters is read once more together."""
    body = prompt.split("<<<PASSAGES", 1)[1]
    if "D-10" in body:
        says = {"form D-10": ANSWERS} | ({RULE: APPLIES} if RULE in body else {})
        return reply(prompt, says, answer="File D-10 {form D-10}.", missing=["the statement"])
    if RULE in body:
        return reply(prompt, {RULE: APPLIES}, answer="Attach M-77 {" + RULE + "}.")
    return reply(prompt, {})


def second_fails(**kw: Any) -> Run:
    first = [settling, lambda p: json.dumps({**json.loads(settling(p)), "settled": False})]
    script = {
        d.ASSESSOR_ROLE: lambda p: first.pop()(p) if len(first) > 1 else boom(p),
        d.ASSESSOR_BACKUP_ROLE: boom,
    }
    return Run(script, behaviour=_new_passage, **kw)


def then_none(prompt: str) -> str:
    """The first reading has an answer, a later one none."""
    new = DOCS["pond"][1] in prompt
    return json.dumps(json.loads(judge(prompt)) | ({"answer": ""} if new else {}))


def together_none(prompt: str) -> str:
    """Two parts have an answer; the call that reads what they found has none."""
    said = json.loads(two_answers(prompt))
    body = prompt.split("<<<PASSAGES", 1)[1]
    return json.dumps(said | ({"answer": ""} if "D-10" in body and RULE in body else {}))


def but_no(answers: Callable[[str], str]) -> Callable[[str], str]:
    """The same replies, but the one without an answer calls the passage that names form D-10 "no"."""

    def says(prompt: str) -> str:
        said = json.loads(answers(prompt))
        if not said["answer"]:
            d10 = [f"E{m[1]}" for m in PASSAGE.finditer(prompt) if "form D-10" in m[4]]
            kept = [p for p in said["passages"] if p["passage"] not in d10]
            said["passages"] = [*kept, *({"passage": label, "verdict": "no"} for label in d10)]
        return json.dumps(said)

    return says


def unsourced(first: bool) -> Callable[[str], str]:
    """An answer without a label: the first reading's, before one that has no answer; or the later reading's."""

    def says(prompt: str) -> str:
        said, later = json.loads(judge(prompt)), DOCS["pond"][1] in prompt
        if later is not first:
            said["answer"] = "The passages do not say."
        elif first:
            said["answer"] = ""
        return json.dumps(said)

    return says


NO_QUESTION = Settings(dossier_questioner="auto", dossier_max_questions=0)
RUNS: dict[str, Callable[..., Run]] = {
    "asked": lambda **kw: Run(**kw),
    "asked, and something new was found": lambda **kw: Run(behaviour=_new_passage, **kw),
    "the second reading fails": second_fails,
    "settled": lambda **kw: Run({d.ASSESSOR_ROLE: settling}, **kw),
    "the first answer has no source, the second reading none": lambda **kw: Run(
        {d.ASSESSOR_ROLE: unsourced(True)}, behaviour=_new_passage, **kw
    ),
    "the second answer has no source": lambda **kw: Run(
        {d.ASSESSOR_ROLE: unsourced(False)}, behaviour=_new_passage, **kw
    ),
    "asked first": lambda **kw: Run(settings=ALWAYS, **kw),
    "no question allowed": lambda **kw: Run(settings=NO_QUESTION, **kw),
    "not judged": lambda **kw: Run({d.ASSESSOR_ROLE: boom, d.ASSESSOR_BACKUP_ROLE: boom}, **kw),
    "nothing found": lambda **kw: Run(need="What is not there?", context="", **kw),
    "no passages wanted": lambda **kw: Run(
        want={"format": "dossier", "include_evidence": False}, **kw
    ),
    "cost limit": lambda **kw: Run(limits={"max_cost_usd": 0.002}, **kw),
    "tool call limit": lambda **kw: Run(limits={"max_tool_calls": 6}, **kw),
    "many passages": lambda **kw: many(**kw),
    "many passages, two answers": lambda **kw: many(two_answers, **kw),
    "many passages, a part fails": lambda **kw: many(by_part(boom, two_answers), **kw),
    "sorted first": lambda **kw: sorted_run(keeps("scheduled monument"), **kw),
    "citing": lambda **kw: Run(
        {"answerer": lambda p: "File D-10 [E1]."}, want={"format": "citing"}, **kw
    ),
    "evidence": lambda **kw: Run(want={"format": "evidence"}, **kw),
}


def ordered(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def digest(value: Any) -> str:
    return hashlib.sha256(ordered(value).encode()).hexdigest()[:20]


def made(run: Run) -> dict[str, Any]:
    """All that leaves a run, without `readings`. A stopped clock: no time of a machine is in it. Calls that
    are made side by side arrive in any order: they are sorted."""
    sent, stored = run.llms.llm, run.out.persistence_record()
    (stored.get("seek_dossier") or {}).pop("readings", None)
    if stored.get("seek_phase_calls"):
        paid = [{**c, "call_id": ""} for c in stored["seek_phase_calls"]]
        stored["seek_phase_calls"] = sorted(map(ordered, paid))
    calls = getattr(run, "source_calls", run.calls)
    return {
        "to the models": {role: sorted(ps) for role, ps in sent.prompts.items()},
        "how": sorted(map(ordered, sent.kwargs)),
        "in this order": [r.removesuffix("_backup") for r in run.roles],
        "to the sources": sorted(ordered(c.key) for c in calls),
        "response": run.r.model_dump(mode="json"),
        "text": summary(run.r),
        "events": [[e.kind, e.data] for e in run.events],
        "stored": stored,
    }


def listed() -> list[Any]:
    return [
        tool_definition(Settings(), fmt, None, listing).model_dump(mode="json", exclude_none=True)
        for fmt in (None, *REQUEST_FORMATS)
        for listing in (None, "agent")
    ]


def too_late(**kw: Any) -> Run:
    """The assessor takes 30 s of 60: the questions stop at 35 s, and one is taken to last 6 s."""
    clock = Clock()

    def tick(role: str) -> None:
        clock.t += 30.0 if role == d.ASSESSOR_ROLE else 0.0

    return Run(
        on_call=tick,
        clock=clock,
        limits={"deadline_ms": 60000},
        settings=Settings(dossier_llm_timeout_s=120.0, dossier_backup_model="none"),
        **kw,
    )


WITHDRAWN = (
    "an earlier answer was withdrawn after more was read: a later reading judged that a passage it "
    "cites does not apply, and gave no answer"
)
NOT_TOGETHER = "what may matter was not read together: the assessor failed (RuntimeError; its backup: KeyError)"


def but_that_sentence(m: dict[str, Any]) -> dict[str, Any]:
    """`m` without the sentence that names the failed last call."""
    text = ordered(m)
    assert NOT_TOGETHER in text
    for whole in (f'"{NOT_TOGETHER}", ', f"'{NOT_TOGETHER}', ", f"{NOT_TOGETHER}; "):
        text = text.replace(whole, "")
    assert NOT_TOGETHER not in text
    return json.loads(text)  # type: ignore[no-any-return]


def but_the_draft(m: dict[str, Any]) -> dict[str, Any]:
    """`m` without the draft that the loop wrote when it had no time to ask, and what counts it."""
    m["to the models"].pop("drafter", None)
    m["how"] = [k for k in m["how"] if '"role": "drafter"' not in k]
    m["in this order"] = [r for r in m["in this order"] if r != "drafter"]
    m["events"] = [
        kind for kind, _ in m["events"] if kind != "draft"
    ]  # an answer's holds the usage
    for usage in (m["response"]["usage"], m["stored"]["response"]["usage"]):
        usage.pop("cost_usd")
        for by_role in ("latency_ms_by_stage", "tokens_by_role"):
            usage[by_role].pop("drafter", None)
    for of_the_loop in ("calls", "final_draft", "usage", "terminal_usage"):
        m["stored"]["trajectory"].pop(of_the_loop)
    m["stored"]["trajectory"]["outcome"].pop("answer")
    return m


def but_that_it_was_withdrawn(m: dict[str, Any]) -> dict[str, Any]:
    """`m` without the two sentences about an answer withdrawn, and without the counts of the verdicts: the passage of
    that answer is counted by the later one, "no"."""
    m["events"] = [kind for kind, _ in m["events"]]  # an answer's holds the whole response
    m["text"] = m["text"].replace(" An earlier answer was withdrawn after more was read.", "", 1)

    def rest(x: Any) -> Any:
        if isinstance(x, dict):
            counts = ("verdicts", "verdict_of", "dropped_unquoted")
            return {k: rest(v) for k, v in x.items() if k not in counts}
        return [rest(v) for v in x if v != WITHDRAWN] if isinstance(x, list) else x

    return rest(json.loads(ordered(m)))  # type: ignore[no-any-return]


LAST_FAILS = "many passages, a part fails"
GOLDEN = {
    "asked": "8eab272d29d149a67387",  # pragma: allowlist secret
    "asked, and something new was found": "5fc6a5c2a1f5b7e55a23",  # pragma: allowlist secret
    "the second reading fails": "ce955c9622c52001f4a9",  # pragma: allowlist secret
    "settled": "88034232a8ddaf1041e9",  # pragma: allowlist secret
    "the first answer has no source, the second reading none": "1f4086e70ddbc2fb6eea",  # pragma: allowlist secret
    "the second answer has no source": "02f345c84e6359ee3242",  # pragma: allowlist secret
    "asked first": "dbfd5f07f7ce54e34c58",  # pragma: allowlist secret
    "no question allowed": "506db5981201779ea88b",  # pragma: allowlist secret
    "not judged": "446a9b05e6f39f5f7d47",  # pragma: allowlist secret
    "nothing found": "86627f6cf6256d4f4c3f",  # pragma: allowlist secret
    "no passages wanted": "93da7e46bc698c12c322",  # pragma: allowlist secret
    "cost limit": "5070c3cf56404d311974",  # pragma: allowlist secret
    "tool call limit": "57bb6ee0834fd48cf00b",  # pragma: allowlist secret
    "many passages": "316cb87690a6420b096a",  # pragma: allowlist secret
    "many passages, two answers": "5e204fb8aab34348eadd",  # pragma: allowlist secret
    "many passages, a part fails": "34fa9a6377512cc9fa32",  # pragma: allowlist secret
    "sorted first": "b02258fa1a00db0d76bd",  # pragma: allowlist secret
    "citing": "e88b5941f2addb50f202",  # pragma: allowlist secret
    "evidence": "e853d6df54c1a2ee0049",  # pragma: allowlist secret
}
# An empty answer of a later call: what was asked, and what main made of the replies.
EMPTIED: dict[str, Callable[..., Run]] = {
    "a later reading": lambda **kw: Run({d.ASSESSOR_ROLE: then_none}, behaviour=_new_passage, **kw),
    "the last call of a reading": lambda **kw: many(together_none, **kw),
}
# The same runs when the later reply calls the passages that the answer cites "no".
GONE: dict[str, Callable[..., Run]] = {
    "a later reading": lambda **kw: Run(
        {d.ASSESSOR_ROLE: but_no(then_none)}, behaviour=_new_passage, **kw
    ),
    "the last call of a reading": lambda **kw: many(but_no(together_none), **kw),
}
ASKED = {
    "a later reading": "5550ee02473f519b73b0",  # pragma: allowlist secret
    "the last call of a reading": "60926987b083d3af21e8",  # pragma: allowlist secret
}
WAS = {
    "a later reading": "1e2d20a8f60cec4ad603",  # pragma: allowlist secret
    "the last call of a reading": "5668ef62fe25005ca1a6",  # pragma: allowlist secret
}
TOO_LATE = "c4f769b41e7b9a16e222"  # pragma: allowlist secret
LISTED = "4c7fa27ac089055b3f42"  # pragma: allowlist secret


@pytest.mark.parametrize("name", RUNS)
def test_without_the_options_a_run_is_what_it_was(name: str) -> None:
    m = made(RUNS[name](clock=lambda: 1000.0))
    assert digest(but_that_sentence(m) if name == LAST_FAILS else m) == GOLDEN[name]


def test_a_last_call_that_fails_is_named_and_the_run_is_what_it_was_but_for_that() -> None:
    run = RUNS[LAST_FAILS]()
    assert run.r.dossier is not None and not run.r.dossier.complete
    assert run.r.dossier.not_done.count(NOT_TOGETHER) == 1


def asked_of(run: Run) -> dict[str, Any]:
    m = made(run)
    return {k: m[k] for k in ("to the models", "how", "in this order", "to the sources")}


@pytest.mark.parametrize("name", EMPTIED)
def test_an_empty_answer_replaces_none_and_nothing_else_is_asked(name: str) -> None:
    run = EMPTIED[name](clock=lambda: 1000.0)
    assert digest(asked_of(run)) == ASKED[name]
    assert run.r.dossier is not None and run.r.answer.text and run.r.answer.citations
    assert run.r.dossier.not_done.count(d.STANDS) == 1
    assert run.r.answer.hedged and not run.r.dossier.settled and not run.r.dossier.complete


@pytest.mark.parametrize("name", GONE)
def test_an_answer_withdrawn_is_none_as_it_was_and_only_named_now(name: str) -> None:
    run = GONE[name](clock=lambda: 1000.0)
    assert not run.r.answer.text and run.r.warnings == (WITHDRAWN,)
    assert summary(run.r).splitlines()[0].endswith(" was withdrawn after more was read.")
    assert digest(but_that_it_was_withdrawn(made(run))) == WAS[name]


def test_a_run_without_time_for_a_question_is_what_it_was_but_for_its_unread_draft() -> None:
    run = too_late()
    assert "drafter" not in run.roles and run.r.stop_reason == "deadline"
    assert digest(but_the_draft(made(run))) == TOO_LATE


def test_the_stored_run_has_a_record_of_each_reading_and_the_caller_does_not() -> None:
    run = RUNS["asked, and something new was found"]()
    stored = run.out.persistence_record()
    assert len(stored["seek_dossier"]["readings"]) == 2
    assert "readings" not in ordered(run.r.model_dump(mode="json"))
    assert "readings" not in ordered(RUNS["citing"]().out.persistence_record())


def test_without_the_options_a_connection_lists_what_it_did() -> None:
    assert digest(listed()) == LISTED


if __name__ == "__main__":
    for name, run in RUNS.items():
        got = {digest(made(run(clock=lambda: 1000.0))) for _ in range(20)}
        print(f'    "{name}": "{" ".join(sorted(got))}",  # pragma: allowlist secret')
    for name, run in EMPTIED.items():
        one = run(clock=lambda: 1000.0)
        print(f'    "{name}": "{digest(asked_of(one))}",  # pragma: allowlist secret')
        print(f"    # answer: {one.r.answer.text!r}")
    for name, run in GONE.items():
        got = digest(but_that_it_was_withdrawn(made(run(clock=lambda: 1000.0))))
        print(f'    "{name}": "{got}",  # pragma: allowlist secret')
    print(f'TOO_LATE = "{digest(but_the_draft(made(too_late())))}"  # pragma: allowlist secret')
    print(f'LISTED = "{digest(listed())}"  # pragma: allowlist secret')
