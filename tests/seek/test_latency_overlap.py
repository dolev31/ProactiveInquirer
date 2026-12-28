"""`overlap_drafter`, the drafter's resolve and draft calls of a turn sent together.

The scripted conversations below run the real SeekDriver (the research loop, the deadline layer,
the gated ledger) with a thread-safe fake model whose replies and telemetry are functions of the
request alone, so "identical model responses" holds by construction whatever the call order.

"Off is today's bytes" is pinned against goldens recorded by running THIS module's `record()`
with the code from before the setting existed (`run(name)`
builds `Settings()` there).
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from tests.seek.test_driver import STOP, FakeFactory, FakeSource, SimpleTenant, ask

from pinq.budget import BudgetLedger
from pinq.types import CallTelemetry, Usage
from pinq_service.deadline import DeadlineExceeded
from pinq_service.driver import SeekDriver
from pinq_service.events import EventDrafter
from pinq_service.models import SeekRequest
from pinq_service.settings import Settings
from pinq_service.sources.base import ResultItem, ToolCall, ToolResult

TENANT = SimpleTenant(id="acme")
NEED = "Who founded the company that makes the Model S?"
Q1, Q2, Q3 = "Which company makes the Model S?", "Who founded Tesla?", "When was Tesla founded?"
RESOLVE_MARK = "answering ONE internal question"  # drafter_resolve.txt; drafter_draft.txt lacks it


def canon(o: Any) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def kind(role: str, prompt: str) -> str:
    """ "resolve" or "draft" for a drafter request, else the role."""
    if role != "drafter":
        return role
    return "resolve" if RESOLVE_MARK in prompt else "draft"


@pytest.fixture(autouse=True)
def _setting_not_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """`Settings()` reads os.environ: "the default" means the variable is not set."""
    monkeypatch.delenv("PINQ_SEEK_OVERLAP_DRAFTER", raising=False)


# ------------------------------------------------------------------------------- the fake


Fault = Callable[[str, str], BaseException | None]


class ScriptedLLM:
    """Scripted per role and safe across threads. Telemetry is minted as MeteredClient mints it:
    `request_sha` from the request's content, `call_id` from (request_sha, this client's sequence
    number taken when the reply is ready), tokens and cost from the prompt and reply lengths.
    `fault(role, prompt)` may return an exception to raise instead of replying (nothing is then
    recorded, as MeteredClient records only a reply); `delay(role, prompt)` seconds are slept
    before replying; `on_start(role, prompt)` runs when the call starts and `on_end(role,
    prompt)` when it has ended (its reply minted, or its fault raised)."""

    def __init__(
        self,
        ledger: BudgetLedger,
        script: Mapping[str, Any],
        *,
        fault: Fault | None = None,
        delay: Callable[[str, str], float] | None = None,
        on_start: Callable[[str, str], None] | None = None,
        on_end: Callable[[str, str], None] | None = None,
    ) -> None:
        self.ledger = ledger
        self.script = {k: (list(v) if isinstance(v, list) else v) for k, v in script.items()}
        self.fault, self.delay, self.on_start, self.on_end = fault, delay, on_start, on_end
        self._lock = threading.Lock()
        self._seq = 0
        self.started: list[tuple[str, str]] = []

    def complete(
        self,
        *,
        role: str,
        messages: list[Mapping[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, CallTelemetry]:
        prompt = "\n".join(str(m["content"]) for m in messages)
        request = {"role": role, "messages": messages, "seed": seed, "max_tokens": max_tokens}
        request.update({k: v for k, v in sorted(kw.items()) if k != "actor"})
        req_sha = sha(canon(request))
        with self._lock:
            self.started.append((role, kind(role, prompt)))
        if self.on_start is not None:
            self.on_start(role, prompt)
        try:
            if self.delay is not None and (d := self.delay(role, prompt)):
                time.sleep(d)
            if self.fault is not None and (e := self.fault(role, prompt)) is not None:
                raise e
            with self._lock:
                handler = self.script[role]
                text = handler(prompt) if callable(handler) else handler.pop(0)
                self._seq += 1
                call_id = sha(f"call|{req_sha}|{self._seq}")[:32]
        finally:
            if self.on_end is not None:
                self.on_end(role, prompt)
        tok_prompt, tok_completion = len(prompt) // 10 + 1, len(text) // 10 + 1
        tel = CallTelemetry(
            call_id=call_id,
            actor=kw.get("actor", role),
            model=f"model-{role}",
            provider="fake",
            request_sha=req_sha,
            response_sha=sha(text),
            tok_prompt=tok_prompt,
            tok_completion=tok_completion,
            usd=(tok_prompt + 2 * tok_completion) * 1e-6,
            wall_ms=7,
        )
        self.ledger.record_call(tel)
        return text, tel


class Factory:
    """An LLMFactory of ScriptedLLMs (one per run)."""

    def __init__(self, script: Mapping[str, Any], **kw: Any) -> None:
        self.script, self.kw = script, kw
        self.built: list[ScriptedLLM] = []

    def __call__(self, ledger: BudgetLedger) -> ScriptedLLM:
        llm = ScriptedLLM(ledger, self.script, **self.kw)
        self.built.append(llm)
        return llm


def drafter(prompt: str) -> str:
    if RESOLVE_MARK in prompt:
        q = prompt.split("THE QUESTION\n", 1)[1].split("\n", 1)[0]
        return f"Resolved: {q} ({len(prompt)} chars of evidence)."
    return f"Draft over {prompt.count('Document about')} documents: Tesla, by Martin Eberhard."


def answerer(prompt: str) -> str:
    return "Martin Eberhard and Marc Tarpenning founded Tesla [E1]."


def same_document(call: ToolCall, t: float) -> ToolResult:
    """Every query finds the same one document: a later question adds nothing new."""
    return ToolResult(call=call, items=(ResultItem(text="Tesla was founded in 2003.", doc_id="d"),))


def fail_on(target: str, question: str, exc: Callable[[], BaseException]) -> Fault:
    """A fault on the drafter call of `target` ("resolve" or "draft") for `question`: the resolve
    whose ask is `question`, or the draft whose evidence first holds `question`'s document."""

    def fault(role: str, prompt: str) -> BaseException | None:
        if role != "drafter" or kind(role, prompt) != target:
            return None
        if target == "resolve":
            hit = f"THE QUESTION\n{question}\n" in prompt
        else:
            hit = f"Document about {question}" in prompt and prompt.count("Document about") == (
                [Q1, Q2, Q3].index(question) + 1
            )
        return exc() if hit else None

    return fault


def cut() -> BaseException:
    return DeadlineExceeded("drafter", "drafter: provider attempt cut (scripted)")


def upstream() -> BaseException:
    return RuntimeError("upstream 500 (scripted)")


@dataclass(frozen=True)
class Scenario:
    inquirer: tuple[str, ...]
    context: str = ""
    fault: Fault | None = None
    search: Callable[[ToolCall, float], ToolResult] | None = None


SCENARIOS: dict[str, Scenario] = {
    "one_turn": Scenario((ask(Q1), STOP)),
    "three_turns": Scenario((ask(Q1), ask(Q2), ask(Q3), STOP)),
    # a malformed questioner reply and its one re-ask (GatewayQuestionerLLM)
    "reask": Scenario(("I would look up the maker first.", ask(Q1), ask(Q2), STOP)),
    # a context grounding ask first: the run's first question is the service's
    "grounding": Scenario((ask(Q1), STOP), context="The caller knows Tesla makes it."),
    # the second question finds nothing new: its draft and the final draft are memo hits
    "memo": Scenario((ask(Q1), ask(Q2), STOP), search=same_document),
    "cut_draft": Scenario((ask(Q1), ask(Q2), ask(Q3), STOP), fault=fail_on("draft", Q2, cut)),
    "cut_resolve": Scenario((ask(Q1), ask(Q2), ask(Q3), STOP), fault=fail_on("resolve", Q2, cut)),
    "fail_draft": Scenario((ask(Q1), ask(Q2), ask(Q3), STOP), fault=fail_on("draft", Q2, upstream)),
    "fail_resolve": Scenario(
        (ask(Q1), ask(Q2), ask(Q3), STOP), fault=fail_on("resolve", Q2, upstream)
    ),
}


@dataclass
class Ran:
    outcome: Any
    llm: ScriptedLLM
    events: list[Any] = field(default_factory=list)


class Gate:
    """Which of a turn's two drafter calls ENDS first (its reply minted, or its fault raised),
    forced rather than hoped for: a call of kind `later` waits until a call of kind `first` over
    the same evidence (as many documents in its prompt: every question finds its own document)
    has ended. Under overlap a turn's resolve and the draft sent with it are such a pair; a call
    with no partner in flight finds the one that ended earlier (a memo turn) and does not wait.
    A wait that times out is counted, and `run` fails on it: an order that was not forced is never
    reported as one. (A sleep before the reply does not force it: under a load of 147 on ten
    cores a 30 ms head start lost the race once in five repetitions of this module.)"""

    def __init__(self, first: str, later: str, timeout_s: float = 10.0) -> None:
        self.first, self.later, self.timeout_s = first, later, timeout_s
        self.cond = threading.Condition()
        self.ended: set[int] = set()
        self.timed_out = 0

    @staticmethod
    def evidence(prompt: str) -> int:
        return prompt.count("Document about")

    def delay(self, role: str, prompt: str) -> float:
        if kind(role, prompt) == self.later:
            n = self.evidence(prompt)
            with self.cond:
                if not self.cond.wait_for(lambda: n in self.ended, self.timeout_s):
                    self.timed_out += 1
        return 0.0

    def on_end(self, role: str, prompt: str) -> None:
        if kind(role, prompt) == self.first:
            with self.cond:
                self.ended.add(self.evidence(prompt))
                self.cond.notify_all()


# The order in which a turn's resolve and draft replies arrive (on only): "free" leaves it to the
# scheduler; the others force it (Gate)
ORDERS: dict[str, Callable[[], Gate] | None] = {
    "free": None,
    "draft_first": lambda: Gate(first="draft", later="resolve"),
    "resolve_first": lambda: Gate(first="resolve", later="draft"),
}


def run(
    name: str,
    *,
    overlap: bool | None = None,
    order: str = "free",
    delay: Callable[[str, str], float] | None = None,
    on_start: Callable[[str, str], None] | None = None,
) -> Ran:
    """One run of scenario `name` through the real SeekDriver, the clock frozen at 0 (every
    latency is the fake's constant). `overlap` None builds `Settings()` (the base API); `order`
    is one of ORDERS, `delay` a per-call sleep (not both)."""
    sc = SCENARIOS[name]
    cfg = Settings() if overlap is None else Settings(overlap_drafter=overlap)
    script = {"inquirer": list(sc.inquirer), "drafter": drafter, "answerer": answerer}
    make_gate = ORDERS[order]
    gate = make_gate() if make_gate is not None else None
    if gate is not None:
        assert delay is None, "an order and a delay"
        delay = gate.delay
    factory = Factory(
        script,
        fault=sc.fault,
        delay=delay,
        on_start=on_start,
        on_end=gate.on_end if gate is not None else None,
    )
    sources = FakeFactory(
        **({"hosted:wiki": lambda n: FakeSource(n, behaviour=sc.search)} if sc.search else {})
    )
    d = SeekDriver(cfg, source_factory=sources, llm_factory=factory, clock=lambda: 0.0)
    body: dict[str, Any] = {"need": NEED, "sources": [{"type": "hosted", "collection": "wiki"}]}
    if sc.context:
        body["context"] = sc.context
    events: list[Any] = []
    out = d.execute(
        SeekRequest.model_validate(body), tenant=TENANT, run_id="run-1", sink=events.append
    )
    (llm,) = factory.built
    assert gate is None or gate.timed_out == 0, f"order {order} was not forced"
    return Ran(out, llm, events)


def ledger_rows(out: Any) -> list[tuple[Any, ...]]:
    return [
        (c.actor, c.request_sha, c.call_id, c.cache_hit, c.tok_prompt, c.tok_completion, c.usd)
        for c in out.trajectory.calls
    ]


def golden(name: str) -> dict[str, str]:
    """What the goldens pin of one off run: the stored record, the response bytes, the ledger
    in order (call ids included) and its actor sequence."""
    out = run(name).outcome
    return {
        "record_sha": sha(canon(out.persistence_record())),
        "response_json_sha": sha(out.response.model_dump_json()),
        "ledger_sha": sha(canon(ledger_rows(out))),
        "actors": "".join(c.actor[0].upper() for c in out.trajectory.calls),
    }


def record() -> dict[str, dict[str, str]]:
    """The goldens, as recorded at the base commit."""
    return {name: golden(name) for name in SCENARIOS}


# golden(name) of every scenario, recorded by record() at the base (before the setting existed)
BASE_OFF: dict[str, dict[str, str]] = {
    "cut_draft": {
        "actors": "IDDIDA",
        "ledger_sha": "c12a0e189bfe64d3ce1a74ff3d91598f76acf62e1df7321405cab2b0dfd4de4d",  # pragma: allowlist secret
        "record_sha": "f5aa34c3e503f3930be56e6bc3a54b00bea62fb13ce26bb4bd5f84852a715fcd",  # pragma: allowlist secret
        "response_json_sha": "bcdb58f20d2bafd2b14e5a82dc7e610f8bd047f4eb066e7d65bebae127465b28",  # pragma: allowlist secret
    },
    "cut_resolve": {
        "actors": "IDDIA",
        "ledger_sha": "98c4dc457c46c88060ac34705849a22f480154b2b96e3cce93b0484fe2315fe9",  # pragma: allowlist secret
        "record_sha": "b702c9dff701e216287567e57e164f83227261f56a82d3551df48d62cbba19ce",  # pragma: allowlist secret
        "response_json_sha": "4334257d81a0e7bd77301b91f09a7efafaf874c01b76ee6904569e3aecefbe3b",  # pragma: allowlist secret
    },
    "fail_draft": {
        "actors": "IDDIDA",
        "ledger_sha": "c12a0e189bfe64d3ce1a74ff3d91598f76acf62e1df7321405cab2b0dfd4de4d",  # pragma: allowlist secret
        "record_sha": "48c756bbb6ae3a1f0d03415657928c1fafd0281fbad2eae310044bf4bef2261b",  # pragma: allowlist secret
        "response_json_sha": "1fc282aef8daf49468f5fed84cda0589365250862f0f7bb65758a52edb624dd4",  # pragma: allowlist secret
    },
    "fail_resolve": {
        "actors": "IDDIA",
        "ledger_sha": "98c4dc457c46c88060ac34705849a22f480154b2b96e3cce93b0484fe2315fe9",  # pragma: allowlist secret
        "record_sha": "66f09125f247816317d41ab5323ef43c761b9774801e8638e75c545dd09cc60b",  # pragma: allowlist secret
        "response_json_sha": "148ca7980fa3136d2b8492c7d9f256bdca35852c86be03af8b16913e15fc98ab",  # pragma: allowlist secret
    },
    "grounding": {
        "actors": "DDIDDIDA",
        "ledger_sha": "8101daaa3e553e591b2cd08b992cdf15a798148f434b76c34f52da4ceefa923d",  # pragma: allowlist secret
        "record_sha": "ba0fb2df9a4c5e4c1a966a6704a665fa10199a1a14e873ac815b04d72bc5b342",  # pragma: allowlist secret
        "response_json_sha": "0fdae4aec4a532c90e0caa36ce5faeb089722a9ee805da466b1f0803ef8c0259",  # pragma: allowlist secret
    },
    "memo": {
        "actors": "IDDIDDIDA",
        "ledger_sha": "0ca319a22c62f5c46883bd50b36ad7a485683cc815d0029353c99eaae599f96f",  # pragma: allowlist secret
        "record_sha": "661f4a9ea1e6faa7d3013060ff6c14188f3adca833f12c8e9d195e85708e9a7d",  # pragma: allowlist secret
        "response_json_sha": "79d0b577fb7c1b3ab6b216b92ea105c0442fe219e35101e5677ed08e89d0f22d",  # pragma: allowlist secret
    },
    "one_turn": {
        "actors": "IDDIDA",
        "ledger_sha": "ecb79ca7cb85f9dffd38b2aaab6caa6d4d60c17fc133ea2824fa84ae4dbe5995",  # pragma: allowlist secret
        "record_sha": "1cb9d656910dd675505b207a1446e8ac9ae281e5847c5d424f470bb2cbecc18d",  # pragma: allowlist secret
        "response_json_sha": "ac0be33563ce3ac1251e5cfccbf56c87db83b12cc24b531b6e197cc2587b082f",  # pragma: allowlist secret
    },
    "reask": {
        "actors": "IIDDIDDIDA",
        "ledger_sha": "df148c572407b44e6f328f6a241518725946b14d2f42f358913789354e4295f8",  # pragma: allowlist secret
        "record_sha": "147a71674da18592b05a91a256eb842d355658669cda710ad6230e7308aadc6e",  # pragma: allowlist secret
        "response_json_sha": "34d811415acd1f5aca5965344af4f6912d8280b07eb0f442e686fc586d7ee4d1",  # pragma: allowlist secret
    },
    "three_turns": {
        "actors": "IDDIDDIDDIDA",
        "ledger_sha": "5290523f84d6e9ddffc5e7c37234b1e448444c5b487da776a8cf5749643dae84",  # pragma: allowlist secret
        "record_sha": "1258548b69148f780cb29848b6619f7cac5501b764e428ca3354472080b1de91",  # pragma: allowlist secret
        "response_json_sha": "b930691b0c545ea7fdffe10427d8f23309e4318762f6e01fd72b201316f298e5",  # pragma: allowlist secret
    },
}


def test_off_is_today_s_bytes() -> None:
    assert record() == BASE_OFF


def test_the_scenarios_exercise_what_they_name() -> None:
    """The instrument: each scripted conversation reaches the path it is named for."""
    outs = {name: run(name).outcome for name in SCENARIOS}
    calls = {n: o.trajectory.calls for n, o in outs.items()}
    assert len(outs["one_turn"].trajectory.turns) == 1
    assert len(outs["three_turns"].trajectory.turns) == 3
    assert outs["reask"].questioner_reasks == 1
    assert outs["grounding"].grounding["asks"] == 1
    turn2 = calls["memo"][3:6]
    assert [(c.actor, c.cache_hit) for c in turn2] == [
        ("inquirer", False),
        ("drafter", False),
        ("drafter", True),
    ]
    for name in ("cut_draft", "cut_resolve"):
        assert outs[name].stop_cause == "deadline"
        assert [c.role for c in outs[name].cut_calls] == ["drafter"]
    for name in ("fail_draft", "fail_resolve"):
        assert outs[name].stop_cause == "degraded" and outs[name].error == "RuntimeError"
    assert outs["cut_resolve"].resolve_cuts == frozenset({1})
    assert outs["cut_draft"].draft_fallbacks


NEUTRAL = ("one_turn", "three_turns", "reask", "grounding", "memo", "cut_draft", "fail_draft")
# the resolve fails or is cut while the draft sent with it was already on its way
SPENT_EXTRA = ("cut_resolve", "fail_resolve")


def without_call_ids(rec: Mapping[str, Any]) -> dict[str, Any]:
    out = json.loads(canon(rec))
    for c in out["trajectory"]["calls"]:
        c.pop("call_id")
    return out


def rows_without_ids(out: Any) -> list[tuple[Any, ...]]:
    return [r[:2] + r[3:] for r in ledger_rows(out)]


def events(ran: Ran) -> list[tuple[str, str]]:
    return [(e.kind, canon(dict(e.data))) for e in ran.events]


# ------------------------------------------------------------------------- the setting


def test_the_setting_is_off_by_default_and_read_from_its_variable() -> None:
    assert Settings().overlap_drafter is False
    assert Settings.from_env({"PINQ_SEEK_OVERLAP_DRAFTER": "true"}).overlap_drafter is True
    assert Settings.from_env({}).overlap_drafter is False


def test_off_named_explicitly_is_the_default() -> None:
    for name in ("three_turns", "memo", "fail_resolve"):
        out = run(name, overlap=False).outcome
        assert sha(canon(out.persistence_record())) == BASE_OFF[name]["record_sha"]
        assert sha(canon(ledger_rows(out))) == BASE_OFF[name]["ledger_sha"]


# ------------------------------------------------------------- (ii) on: output-neutral


def assert_neutral(on: Ran, off: Ran) -> None:
    """Contract (c): identical with the setting on and off, call ids aside."""
    assert on.outcome.response.model_dump_json() == off.outcome.response.model_dump_json()
    assert without_call_ids(on.outcome.persistence_record()) == without_call_ids(
        off.outcome.persistence_record()
    )
    assert rows_without_ids(on.outcome) == rows_without_ids(off.outcome)  # the ORDER too
    assert Counter((c.actor, c.request_sha) for c in on.outcome.trajectory.calls) == Counter(
        (c.actor, c.request_sha) for c in off.outcome.trajectory.calls
    )
    assert [t.usage for t in on.outcome.trajectory.turns] == [
        t.usage for t in off.outcome.trajectory.turns
    ]
    assert on.outcome.trajectory.terminal_usage == off.outcome.trajectory.terminal_usage
    assert events(on) == events(off)
    for attr in ("stop_cause", "cut", "error", "draft_fallbacks", "resolve_cuts"):
        assert getattr(on.outcome, attr) == getattr(off.outcome, attr), attr


def pair_rows(out: Any) -> set[int]:
    """Indices of ledger rows whose call id derives from a turn's resolve/draft pair: the two
    calls of every turn window with two real drafter rows, and every memo row copied from such
    a pair's draft (a memo row copies the last real DRAFT, whatever rows lie between). In a turn
    window a real drafter row is a draft only as the second of a pair (a lone one is the
    resolve); in the terminal calls a real drafter row is the final draft."""
    calls = list(out.trajectory.calls)
    rows: set[int] = set()
    copied_from_pair = False
    at = 0
    for t in out.trajectory.turns:
        w = range(at, at + t.usage.n_calls)
        at += t.usage.n_calls
        real = [i for i in w if calls[i].actor == "drafter" and not calls[i].cache_hit]
        if len(real) == 2:
            rows |= set(real)
            copied_from_pair = True
        rows |= {i for i in w if calls[i].cache_hit and copied_from_pair}
    for i in range(at, len(calls)):
        if calls[i].actor == "drafter":
            if calls[i].cache_hit and copied_from_pair:
                rows.add(i)
            elif not calls[i].cache_hit:
                copied_from_pair = False
    return rows


@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("name", NEUTRAL)
def test_on_is_output_neutral(name: str, order: str) -> None:
    off = run(name)
    on = run(name, overlap=True, order=order)
    assert_neutral(on, off)


@pytest.mark.parametrize("name", NEUTRAL)
def test_on_call_ids_follow_the_order_replies_arrive_in(name: str) -> None:
    """The one documented difference: a call id is (request, the client's sequence number at
    the reply). When resolve's reply arrives first the stored record is today's, call ids
    included; when the draft's arrives first, exactly the pair's two ids (and the memo rows
    copied from that draft) differ."""
    off = run(name).outcome
    first = run(name, overlap=True, order="resolve_first").outcome
    assert sha(canon(first.persistence_record())) == BASE_OFF[name]["record_sha"]
    swapped = run(name, overlap=True, order="draft_first").outcome
    differ = {
        i
        for i, (a, b) in enumerate(zip(swapped.trajectory.calls, off.trajectory.calls, strict=True))
        if a.call_id != b.call_id
    }
    assert differ == pair_rows(off)


def test_on_sends_resolve_and_draft_together() -> None:
    """The k-th resolve call waits for the k-th draft call to START: on, every draft has started
    while its resolve is in flight; off, none has (the draft is sent after the resolve)."""

    def probe(overlap: bool, wait_s: float) -> list[bool]:
        cond = threading.Condition()
        drafts = [0]  # draft calls started so far
        seen: list[bool] = []

        def on_start(role: str, prompt: str) -> None:
            k = kind(role, prompt)
            with cond:
                if k == "draft":
                    drafts[0] += 1
                    cond.notify_all()
                elif k == "resolve":
                    turn = len(seen) + 1
                    seen.append(cond.wait_for(lambda: drafts[0] >= turn, wait_s))

        run("three_turns", overlap=overlap, on_start=on_start)
        return seen

    assert probe(True, 5.0) == [True, True, True]
    assert probe(False, 0.05) == [False, False, False]


def test_no_speculation_when_the_draft_is_a_memo_hit() -> None:
    """A turn whose evidence is the last draft's: no draft call is sent, on or off."""
    on = run("memo", overlap=True)
    off = run("memo")
    # the same calls are sent (their start ORDER differs: on, a draft starts with its resolve)
    assert Counter(on.llm.started) == Counter(off.llm.started)


# ----------------------------------------------------- (iii) the ledger under concurrency


def test_the_ledger_is_never_corrupted_under_concurrency() -> None:
    """Many runs with random per-call delays (both arrival orders, and replies landing while
    the other call is mid-record): every run's ledger is the serial run's, in order, and its
    running totals equal the sum of its rows."""
    import random

    rng = random.Random(7)
    want = rows_without_ids(run("three_turns").outcome)
    for _ in range(120):
        it = iter([rng.random() * 0.004 for _ in range(64)])
        ran = run("three_turns", overlap=True, delay=lambda r, p: next(it) if r == "drafter" else 0)
        assert rows_without_ids(ran.outcome) == want
        led = ran.llm.ledger
        calls = led.calls
        assert led.spent["llm_calls"] == len(calls)
        assert led.spent["tok_prompt"] == sum(c.tok_prompt for c in calls)
        assert led.spent["usd"] == pytest.approx(sum(c.usd for c in calls), abs=1e-12)
        cum = [r.cumulative for r in led.rows if r.currency == "tok_total"]
        assert cum == sorted(cum)
        assert cum[-1] == sum(c.tok_prompt + c.tok_completion for c in calls)


# --------------------------------------------------------------- (iv) Turn.usage windows


def turn_sum(out: Any) -> Any:
    return sum((t.usage for t in out.trajectory.turns), start=type(out.trajectory.usage)())


def windows_sum(out: Any) -> None:
    total = turn_sum(out) + out.trajectory.terminal_usage
    # usd is a float sum: the same rows added in another grouping may differ in the last bit
    assert replace(total, usd=0.0) == replace(out.trajectory.usage, usd=0.0)
    assert total.usd == pytest.approx(out.trajectory.usage.usd, rel=1e-12)
    assert total.n_calls == len(out.trajectory.calls)
    led = BudgetLedger(cap=1)
    for c in out.trajectory.calls:
        led.record_call(c)
    assert led.reconcile(turn_sum(out), out.trajectory.terminal_usage)


@pytest.mark.parametrize("order", ["draft_first", "resolve_first"])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_turn_usage_windows_are_the_serial_path_s(name: str, order: str) -> None:
    """Every turn is charged what the serial path charges it (the draft sent with a resolve is
    in that turn's window), and the windows plus the terminal usage are the run's total, on and
    off. A failed or cut resolve's turn carries its speculative draft as well (and only it)."""
    off = run(name).outcome
    on = run(name, overlap=True, order=order).outcome
    windows_sum(off)
    windows_sum(on)
    u_on = [t.usage for t in on.trajectory.turns]
    u_off = [t.usage for t in off.trajectory.turns]
    if name in SPENT_EXTRA:
        u_off[1] = u_off[1] + Usage.from_call(on.trajectory.calls[4])
    assert [replace(u, usd=round(u.usd, 12)) for u in u_on] == [
        replace(u, usd=round(u.usd, 12)) for u in u_off
    ]
    assert on.trajectory.terminal_usage == off.trajectory.terminal_usage


# ------------------------------------------------------------ (v) failures and the deadline


@pytest.mark.parametrize("order", list(ORDERS))
@pytest.mark.parametrize("name", SPENT_EXTRA)
def test_a_failed_or_cut_resolve_ends_the_run_as_the_serial_path_does(
    name: str, order: str
) -> None:
    """The draft sent with a resolve that then fails or is cut was already on its way: it is
    spent, recorded in that turn's window, and its reply discarded. That row is the ONLY
    difference from the serial path: the answer, evidence, trail, stop reason, warnings, the
    degraded and cut flags, the cut calls and every marked turn are the serial path's."""
    off = run(name)
    on = run(name, overlap=True, order=order)
    a, b = on.outcome, off.outcome
    rows_on, rows_off = rows_without_ids(a), rows_without_ids(b)
    assert len(rows_on) == len(rows_off) + 1
    (extra,) = [i for i in range(len(rows_on)) if rows_on[:i] + rows_on[i + 1 :] == rows_off][:1]
    extra_call = a.trajectory.calls[extra]
    assert extra_call.actor == "drafter"
    assert extra_call.request_sha not in {c.request_sha for c in b.trajectory.calls}
    # it sits in the turn whose resolve failed (turn 1), right after that turn's questioner call
    assert extra == 4
    assert a.trajectory.turns[1].usage.n_calls == b.trajectory.turns[1].usage.n_calls + 1
    ra, rb = a.response, b.response
    assert (ra.answer, ra.evidence, ra.trail, ra.stop_reason, ra.warnings, ra.open_questions) == (
        rb.answer,
        rb.evidence,
        rb.trail,
        rb.stop_reason,
        rb.warnings,
        rb.open_questions,
    )
    for attr in ("stop_cause", "cut", "error", "draft_fallbacks", "resolve_cuts", "cut_calls"):
        assert getattr(a, attr) == getattr(b, attr), attr
    ua, ub = ra.usage, rb.usage
    assert ua.cost_usd == pytest.approx(ub.cost_usd + extra_call.usd, abs=1e-6)
    assert ua.tokens_by_role["drafter"] == ub.tokens_by_role["drafter"] + (
        extra_call.tok_prompt + extra_call.tok_completion
    )
    assert ua.latency_ms_by_stage["drafter"] == ub.latency_ms_by_stage["drafter"] + 7
    # the same events; the answer event carries the response, whose usage differs as above
    assert events(on)[:-1] == events(off)[:-1]
    last_on, last_off = on.events[-1], off.events[-1]
    assert last_on.kind == last_off.kind == "answer"
    assert {k: v for k, v in last_on.data.items() if k != "usage"} == {
        k: v for k, v in last_off.data.items() if k != "usage"
    }
    rec_a = without_call_ids(a.persistence_record())
    rec_b = without_call_ids(b.persistence_record())
    for rec in (rec_a, rec_b):
        for k in ("trajectory", "response"):
            rec.pop(k)
    assert rec_a == rec_b


def test_a_draft_cut_while_the_resolve_runs_ends_the_run_as_the_serial_path_does() -> None:
    """The draft is cut (and the run's health marked) BEFORE its resolve returns: the resolve
    still completes and is recorded, and the turn ends on the fallback draft as it does off."""
    off = run("cut_draft")
    on = run("cut_draft", overlap=True, order="draft_first")
    assert_neutral(on, off)


@pytest.mark.parametrize("order", ["draft_first", "resolve_first"])
def test_a_bug_between_a_resolve_and_its_draft_still_records_the_draft(
    monkeypatch: pytest.MonkeyPatch, order: str
) -> None:
    """A bug that escapes the loop after a resolve returned and before its draft was asked for
    (the driver's "bug in a wrapper" branch) leaves the speculative draft sent and never asked
    for. The driver commits its row before the answer (`EventDrafter.settle`), waiting for it if
    it is still on its way, so every call the model served is in the run's ledger. The serial
    path never sends that draft; the answer, evidence, trail and stop reason are its."""
    real = EventDrafter.resolve

    def buggy(self: EventDrafter, *a: Any, **kw: Any) -> Any:
        real(self, *a, **kw)
        raise RuntimeError("a wrapper bug (scripted)")

    monkeypatch.setattr(EventDrafter, "resolve", buggy)
    off = run("one_turn")
    on = run("one_turn", overlap=True, order=order)
    for r in (off, on):
        assert len(r.outcome.trajectory.calls) == len(r.llm.started)  # every served call
        assert r.outcome.trajectory.usage.n_calls == len(r.llm.started)
    assert "".join(c.actor[0].upper() for c in off.outcome.trajectory.calls) == "IDA"
    assert "".join(c.actor[0].upper() for c in on.outcome.trajectory.calls) == "IDDA"
    assert Counter(k for _, k in on.llm.started) == Counter(
        ["inquirer", "resolve", "draft", "answerer"]
    )
    ra, rb = on.outcome.response, off.outcome.response
    assert ra.stop_reason == rb.stop_reason == "degraded"
    assert (ra.answer, ra.evidence, ra.trail, ra.warnings) == (
        rb.answer,
        rb.evidence,
        rb.trail,
        rb.warnings,
    )


if __name__ == "__main__":  # pragma: no cover - records the goldens
    print(json.dumps(record(), indent=1, sort_keys=True))
