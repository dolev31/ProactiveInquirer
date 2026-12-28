"""Shared fixtures for the Q&D Seek tests."""

from __future__ import annotations

import functools
import os
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from pinq_service import egress


@pytest.fixture(autouse=True)
def no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests never query DNS: a test that needs names fakes `egress._dns_query` (or the
    system resolver's getaddrinfo with resolver="system"); anything else fails loudly."""

    def refuse(host: str, rdtype: str, lifetime: float) -> Any:
        raise AssertionError(f"a unit test tried a real DNS query for {host!r}")

    monkeypatch.setattr(egress, "_dns_query", refuse)


@pytest.fixture(autouse=True)
def no_ambient_seek_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """`Settings()` reads PINQ_SEEK_* from the process environment, so a shell that sourced the gateway
    environment (a live smoke, a measurement run) changed every settings object and golden hash
    these tests build. Unit tests start from the shipped defaults; a test that needs a variable sets it itself.
    What a test's own code sets goes too: `pinq-seek up` writes its settings to the environment, and a
    later module's fixture read them before this one ran."""
    for name in [n for n in os.environ if n.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(name)
    yield
    for name in [n for n in os.environ if n.startswith("PINQ_SEEK_")]:
        del os.environ[name]


@pytest.fixture
def auto_order(monkeypatch: pytest.MonkeyPatch, no_ambient_seek_environment: None) -> None:
    """`DOSSIER_QUESTIONER=auto`, an earlier default, for the tests that describe that order."""
    monkeypatch.setenv("PINQ_SEEK_DOSSIER_QUESTIONER", "auto")


@pytest.fixture
def eight_questions(monkeypatch: pytest.MonkeyPatch, no_ambient_seek_environment: None) -> None:
    """`DOSSIER_MAX_QUESTIONS=8`, for the tests that describe what the Questioner does: unset, a "directed" service asks
    none."""
    monkeypatch.setenv("PINQ_SEEK_DOSSIER_MAX_QUESTIONS", "8")


@pytest.fixture
def as_written(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tool descriptions as they are written, not shortened to 1,024 characters. For the tests that
    compare a listing with bytes recorded before the limit, or with its parts: they pin what is
    written. test_description_length.py has what is listed."""
    from pinq_service import api, mcp_server  # noqa: F401  (api first: mcp_server needs it)

    monkeypatch.setattr(mcp_server, "fitted", lambda description: description)


REAL_DNS_RESOLVER = egress._dns_resolver  # test_dns.py's boot check restores it


class _NoResolver:
    def resolve(self, *a: Any, **kw: Any) -> Any:
        raise AssertionError("a unit test reached the DNS resolver")


@pytest.fixture
def real_dns_resolver() -> object:
    """The builder `no_host_dns_config` stubs. A fixture, not an import of this module by a test:
    that would load it a second time, after the stub is in place, and find the stub."""
    return REAL_DNS_RESOLVER


@functools.cache
def _stub_dns_resolver() -> object:
    return _NoResolver()


@pytest.fixture(autouse=True)
def no_host_dns_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The dnspython resolver reads /etc/resolv.conf when built (at boot: `EgressPolicy.
    from_settings`), and a host between networks briefly has no nameservers there. No unit
    test depends on that: the builder is stubbed (test_dns.py restores the real one for its
    boot check, `real_dns_resolver`)."""
    monkeypatch.setattr(egress, "_dns_resolver", _stub_dns_resolver)


LLM_THREAD_JOIN_S = 2.0
LLM_THREAD_PREFIX = "seek-llm-"


def leftover_llm_workers(before: set[threading.Thread], timeout_s: float) -> list[str]:
    """Model-call worker threads not in `before` that are still alive (or never started)
    after waiting up to `timeout_s` for them to end. A thread created but not yet started is
    waited for too (polled, never joined: `join` on it raises), so a worker the test created
    late is attributed to this test rather than the next one."""
    end = time.monotonic() + timeout_s
    while True:
        pending = [
            t
            for t in threading.enumerate()
            if t.name.startswith(LLM_THREAD_PREFIX) and t not in before
        ]
        unstarted = [t for t in pending if t.ident is None]
        for t in pending:
            if t.ident is not None:
                t.join(timeout=max(end - time.monotonic(), 0.0))
        alive = [t for t in pending if t.ident is None or t.is_alive()]
        if not alive or time.monotonic() >= end:
            return [t.name for t in alive]
        if unstarted:
            time.sleep(0.01)  # it starts shortly: retry


@pytest.fixture(autouse=True)
def no_leftover_llm_workers() -> Iterator[None]:
    """A test may abandon model calls (DeadlineLLM's worker threads), but it must not leave
    one running: a worker that outlives its test runs under the NEXT test's patches (it once
    imported the real litellm mid-test after a fake was removed). Fails the test that leaked,
    after a short wait (`leftover_llm_workers`)."""
    before = {t for t in threading.enumerate() if t.name.startswith(LLM_THREAD_PREFIX)}
    yield
    alive = leftover_llm_workers(before, LLM_THREAD_JOIN_S)
    assert not alive, f"model-call worker thread(s) left running: {alive}"
