"""The shared fixtures' own behaviour (tests/seek/conftest.py)."""

from __future__ import annotations

import threading

import pytest
from tests.seek import conftest
from tests.seek.conftest import leftover_llm_workers


def test_a_worker_between_start_and_running_is_polled_never_joined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`threading.enumerate` lists a thread whose start() is in progress before it runs, and
    join() on it raises "cannot join thread before it is started" (the flake this fixes). The
    leak check polls such a thread and joins it once it runs."""
    t = threading.Thread(target=lambda: None, name="seek-llm-starting")
    real = threading.enumerate
    monkeypatch.setattr(
        conftest.threading, "enumerate", lambda: [*real(), t] if t.ident is None else real()
    )
    starter = threading.Timer(0.05, t.start)
    starter.start()
    try:
        assert leftover_llm_workers(set(), 2.0) == []
    finally:
        starter.join()
        t.join()


def test_a_worker_still_running_at_the_deadline_is_reported() -> None:
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, name="seek-llm-hung", daemon=True)
    t.start()
    try:
        assert leftover_llm_workers(set(), 0.05) == ["seek-llm-hung"]
    finally:
        stop.set()
        t.join()


def test_a_worker_that_never_starts_is_reported_at_the_deadline() -> None:
    t = threading.Thread(target=lambda: None, name="seek-llm-stuck")
    real = threading.enumerate
    with pytest.MonkeyPatch.context() as mp:  # undone before the autouse leak check runs
        mp.setattr(conftest.threading, "enumerate", lambda: [*real(), t])
        assert leftover_llm_workers(set(), 0.05) == ["seek-llm-stuck"]


def test_threads_present_before_the_test_are_not_counted() -> None:
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, name="seek-llm-old", daemon=True)
    t.start()
    try:
        assert leftover_llm_workers({t}, 0.05) == []
    finally:
        stop.set()
        t.join()


def test_unit_tests_never_read_the_host_resolver_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A laptop between networks has no nameservers in /etc/resolv.conf for a moment; the
    service then refuses to boot (test_dns pins that boot check). No other test may depend on
    the host's DNS configuration."""
    import dns.resolver

    from pinq_service import egress
    from pinq_service.egress import EgressPolicy
    from pinq_service.settings import Settings

    def broken(*a: object, **kw: object) -> object:
        raise dns.resolver.NoResolverConfiguration("no nameservers")

    monkeypatch.setattr(dns.resolver, "Resolver", broken)
    egress._dns_resolver.cache_clear()
    assert EgressPolicy.from_settings(Settings()).resolver == "dnspython"
