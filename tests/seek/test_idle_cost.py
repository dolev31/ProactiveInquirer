"""What a service costs while nobody calls it, and how soon `/readyz` says that its provider broke.

The service runs whole (`create_app`, the real probe, the real model clients) against a gateway on a
loopback port that counts what it is sent. Only the readiness loop's clock is fake: each of its waits
passes at once."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.testclient import TestClient
from tests.seek._fake_gateway import FakeGateway, fake_gateway
from tests.seek.test_api import AUTH, ScriptedDriver, body, cfg, make_client, write_tenants
from tests.seek.test_driver import FakeFactory

from pinq_service.api import app as app_module
from pinq_service.api import create_app
from pinq_service.driver import SeekDriver
from pinq_service.llm import make_llm_factory
from pinq_service.settings import MAIN_ROLES, Settings

__all__ = ["make_client"]  # a fixture

GW_KEY = "gateway-key-" + "i" * 30
MODEL = "my-model"
MINUTE, HOUR = 60.0, 3600.0
ROLES = len(MAIN_ROLES)  # one completion each


class Clock:
    """The readiness loop's `time` and `asyncio.sleep`: a wait moves the time on and returns, up to
    `until`. `at`: what happens at a moment, before the wait that reaches it returns. `ready`: (time,
    whether the service was ready) after every pass of the loop."""

    def __init__(self, until: float, at: dict[float, Callable[[], None]]) -> None:
        self.now, self.until, self.at = 0.0, until, dict(at)
        self.ready: list[tuple[float, bool]] = []
        self.client: Any = None
        self.started, self.done = threading.Event(), threading.Event()

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        self.ready.append((self.now, self.client.app.state.service.ready))
        self.now += delay
        for moment in sorted(t for t in self.at if t <= self.now):
            await asyncio.to_thread(self.started.wait, 30)
            await asyncio.to_thread(self.at.pop(moment))  # a thread: it may call the service
        if self.now > self.until:
            self.done.set()
            await asyncio.sleep(3600)  # cancelled at shutdown

    def changed_after(self, moment: float, ready: bool) -> float:
        """Seconds from `moment` until the service was (or was not) ready."""
        return next(t for t, r in self.ready if t >= moment and r is ready) - moment


def settings(tmp_path: Path, gw: FakeGateway, **kw: Any) -> Settings:
    base = dict(
        profile="gateway",
        llm_base_url=gw.url,
        model_prices={MODEL: "free"},
        answer_nonce_secret="idle-cost-nonce-" + "n" * 32,  # pragma: allowlist secret
        llm_max_attempts=1,  # its retries wait on the real clock
        **{f"{role}_model": MODEL for role in MAIN_ROLES},
    )
    return cfg(tmp_path, **base | kw)


@contextmanager
def served(
    monkeypatch: pytest.MonkeyPatch,
    s: Settings,
    clock: Clock,
    **kw: Any,
) -> Iterator[TestClient]:
    names = {n: getattr(asyncio, n) for n in ("to_thread", "create_task")}
    monkeypatch.setattr(app_module, "asyncio", SimpleNamespace(**names, sleep=clock.sleep))
    monkeypatch.setattr(app_module, "time", clock, raising=False)
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    write_tenants(s.tenants_file)
    clock.client = TestClient(create_app(s, **kw))
    with clock.client as client:
        clock.started.set()
        yield client


def run(clock: Clock) -> None:
    assert clock.done.wait(60), f"the loop stands at {clock.now} s"


@pytest.fixture
def gw() -> Iterator[FakeGateway]:
    with fake_gateway([MODEL], GW_KEY) as g:
        yield g


def test_an_idle_service_calls_the_models_once_an_hour_and_not_once_a_minute(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    clock = Clock(3 * HOUR - 1, {})
    with served(monkeypatch, settings(tmp_path, gw), clock) as client:
        run(clock)
        assert client.get("/readyz").status_code == 200
    assert all(ready for _, ready in clock.ready)
    assert gw.completions == 3 * ROLES  # at the start, after one hour, after two; it was 720
    assert gw.listings >= 3 * 60  # the free check, every minute


def test_the_operator_chooses_how_often_the_models_are_called(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    s = settings(tmp_path, gw, probe_completion_interval_s=60)  # as it always was
    clock = Clock(10 * MINUTE - 1, {})
    with served(monkeypatch, s, clock):
        run(clock)
    assert gw.completions == 10 * ROLES
    gw.completions = 0
    s = settings(tmp_path, gw, probe_completion_interval_s=86400)
    clock = Clock(3 * HOUR, {})
    with served(monkeypatch, s, clock):
        run(clock)
    assert gw.completions == ROLES


def refuse_everything(gw: FakeGateway, status: int) -> None:
    gw.listing_status = gw.completion_status = status


@pytest.mark.parametrize("status", [401, 503])  # a revoked key; an outage
def test_a_gateway_that_breaks_is_noticed_as_soon_as_before(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway, status: int
) -> None:
    """One interval, then the failures that `PROBE_FAILURES_TO_UNREADY` asks for, 5 s apart; and as
    soon when it comes back."""
    broken, mended = 10 * MINUTE + 1, 40 * MINUTE + 1
    at = {
        broken: lambda: refuse_everything(gw, status),
        mended: lambda: refuse_everything(gw, 200),
    }
    clock = Clock(50 * MINUTE, at)
    with served(monkeypatch, settings(tmp_path, gw), clock):
        run(clock)
    assert clock.changed_after(broken, ready=False) <= MINUTE + 2 * 5
    assert clock.changed_after(mended, ready=True) <= MINUTE


def test_a_model_that_leaves_the_listing_is_asked_at_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    broken = 10 * MINUTE + 1
    at = {broken: lambda: gw.models.remove(MODEL)}
    clock = Clock(15 * MINUTE, at)
    with served(monkeypatch, settings(tmp_path, gw), clock):
        run(clock)
    assert clock.changed_after(broken, ready=False) <= MINUTE + 2 * 5


def test_a_provider_without_a_listing_is_ready_and_is_not_asked_more_often(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    gw.listing_status = 404
    clock = Clock(HOUR - 1, {})
    with served(monkeypatch, settings(tmp_path, gw), clock):
        run(clock)
    assert all(ready for _, ready in clock.ready)
    assert gw.completions == ROLES


def test_a_listing_that_changes_does_not_decide_by_itself(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    """The models still answer: the service stays ready, and asked them once to know."""
    at = {10 * MINUTE + 1: lambda: setattr(gw, "listing_status", 429)}
    clock = Clock(HOUR - 1, at)
    with served(monkeypatch, settings(tmp_path, gw), clock):
        run(clock)
    assert all(ready for _, ready in clock.ready)
    assert gw.completions == 2 * ROLES


def test_a_run_whose_model_call_failed_makes_the_next_check_call_the_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    """The provider lists its models and answers no completion (a key without budget): the free check
    sees nothing. A request does, and the check after it asks the models."""
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    s = settings(tmp_path, gw)
    llms = make_llm_factory(s)
    driver = SeekDriver(s, source_factory=FakeFactory(), llm_factory=llms)
    broken = 10 * MINUTE + 1
    refusals: list[str] = []

    def ask() -> None:
        gw.completion_status = 402
        response = clock.client.post("/v1/seek", json=body(), headers=AUTH)
        refusals.append(response.json()["error"]["code"])

    clock = Clock(15 * MINUTE, {broken: ask})
    with served(monkeypatch, s, clock, driver=driver, llm_factory=llms):
        run(clock)
    assert refusals == ["upstream_unavailable"]
    assert clock.changed_after(broken, ready=False) <= MINUTE + 2 * 5


@pytest.mark.parametrize("trouble", [{}, {"error": "APIError"}, {"cut": True}])
def test_a_degraded_or_a_cut_run_is_a_reason_to_check_and_a_whole_one_is_not(
    make_client: Any, tmp_path: Path, trouble: dict[str, Any]
) -> None:
    s = cfg(tmp_path)
    driver = ScriptedDriver(s)
    execute = driver.inner.execute
    driver.inner.execute = lambda *a, **kw: replace(execute(*a, **kw), **trouble)
    client = make_client(driver, settings=s)
    assert client.post("/v1/seek", json=body(), headers=AUTH).status_code == 200
    assert client.app.state.service.readiness.doubted is bool(trouble)


def test_a_service_that_was_never_ready_does_not_ask_for_ever_every_five_seconds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, gw: FakeGateway
) -> None:
    """The router's name is wrong and the three roles before it answer: each check is paid for."""
    s = settings(tmp_path, gw, router_model="wrong", model_prices={MODEL: "free", "wrong": "free"})
    clock = Clock(HOUR - 1, {})
    with served(monkeypatch, s, clock):
        run(clock)
    assert not any(ready for _, ready in clock.ready)
    assert [t for t, _ in clock.ready[:3]] == [0, 5, 10]  # a slow start is still noticed soon
    assert gw.completions <= 65 * ROLES  # once a minute in the end; it was 720 checks
