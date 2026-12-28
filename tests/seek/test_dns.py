"""Host resolution for the egress check.

getaddrinfo cannot be interrupted: on a thread pool, a handful of hostile names that never
resolve starve every source open in the process. The default resolver is dnspython, run in
the caller's thread with `lifetime` = the time left, so no thread outlives the deadline.
The system resolver stays available as an explicit opt-in. Concurrent lookups of one name are
shared. dnspython is faked at `egress._dns_query`; no network.
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

import dns.exception
import dns.resolver
import pytest

from pinq_service import egress
from pinq_service.egress import EgressDenied, EgressPolicy, ResolveTimeout
from pinq_service.settings import Settings
from pinq_service.sources.net import CheckTimeout, check_within

PUBLIC4, PUBLIC6 = "93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"


@pytest.fixture
def zone(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """host -> {"A": [...], "AAAA": [...]} or "hang"; records every query."""
    table: dict[str, Any] = {"ok.test": {"A": [PUBLIC4], "AAAA": [PUBLIC6]}}
    queries: list[tuple[str, str]] = []
    lock = threading.Lock()

    def query(host: str, rdtype: str, lifetime: float) -> list[str]:
        with lock:
            queries.append((host, rdtype))
        entry = table.get(host)
        if entry == "hang" or (isinstance(entry, dict) and entry.get(rdtype) == "hang"):
            time.sleep(lifetime)
            raise dns.resolver.LifetimeTimeout(timeout=lifetime, errors=[])
        if isinstance(entry, dict) and "delay" in entry:
            if entry["delay"] > lifetime:  # a real resolver honours its lifetime
                time.sleep(lifetime)
                raise dns.resolver.LifetimeTimeout(timeout=lifetime, errors=[])
            time.sleep(entry["delay"])
        if entry is None:
            raise dns.resolver.NXDOMAIN()
        if not entry.get(rdtype):
            raise dns.resolver.NoAnswer()
        return list(entry[rdtype])

    monkeypatch.setattr(egress, "_dns_query", query)

    def no_system(*a: Any, **kw: Any) -> Any:
        raise AssertionError("the system resolver must not be used by default")

    monkeypatch.setattr(egress.socket, "getaddrinfo", no_system)
    table["_queries"] = queries
    return table


def test_dnspython_is_the_default_and_returns_a_then_aaaa(zone: dict) -> None:
    target = EgressPolicy().check("https://ok.test/x", timeout_s=2.0)
    assert target.addresses == (PUBLIC4, PUBLIC6)
    assert Settings().dns_resolver == "dnspython"
    assert EgressPolicy.from_settings(Settings()).resolver == "dnspython"


def test_the_address_rules_still_apply(zone: dict) -> None:
    zone["internal.test"] = {"A": ["10.0.0.5"]}
    with pytest.raises(EgressDenied, match="non-public"):
        EgressPolicy().check("https://internal.test/", timeout_s=2.0)


def test_unknown_names_are_denied(zone: dict) -> None:
    with pytest.raises(EgressDenied, match="cannot resolve"):
        EgressPolicy().check("https://nowhere.test/", timeout_s=2.0)


def test_one_family_is_enough(zone: dict) -> None:
    zone["v6only.test"] = {"AAAA": [PUBLIC6]}
    assert EgressPolicy().check("https://v6only.test/", timeout_s=2.0).addresses == (PUBLIC6,)


def test_a_hung_name_ends_at_the_deadline_and_holds_no_thread(zone: dict) -> None:
    zone["hung.test"] = "hang"
    before = threading.active_count()
    t0 = time.monotonic()
    with pytest.raises(ResolveTimeout):
        EgressPolicy().check("https://hung.test/", timeout_s=0.3)
    assert time.monotonic() - t0 < 0.6
    # the per-family query threads end at the deadline (their lifetime), not later
    settle = time.monotonic() + 0.3
    while threading.active_count() > before and time.monotonic() < settle:
        time.sleep(0.01)
    assert threading.active_count() == before


def test_sixteen_hung_lookups_do_not_delay_another_host(zone: dict) -> None:
    for i in range(16):
        zone[f"hung{i}.test"] = "hang"
    policy = EgressPolicy()

    def hostile(i: int) -> None:
        with pytest.raises(CheckTimeout):
            check_within(policy, f"https://hung{i}.test/", 1.5)

    threads = [threading.Thread(target=hostile, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    time.sleep(0.2)
    t0 = time.monotonic()
    target = check_within(policy, "https://ok.test/", 2.0)
    assert time.monotonic() - t0 < 0.3
    assert target.addresses == (PUBLIC4, PUBLIC6)
    for t in threads:
        t.join()


def test_concurrent_lookups_of_one_name_are_shared(zone: dict) -> None:
    zone["slow.test"] = {"A": [PUBLIC4], "delay": 0.2}
    out: list[Any] = []
    threads = [
        threading.Thread(
            target=lambda: out.append(EgressPolicy().check("https://slow.test/", timeout_s=2.0))
        )
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 8 and len({o.addresses for o in out}) == 1
    assert zone["_queries"].count(("slow.test", "A")) == 1


def test_the_system_resolver_is_an_explicit_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(host: str, port: Any, *a: Any, **kw: Any) -> list:
        time.sleep(2.0)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (PUBLIC4, 443))]

    monkeypatch.setattr(egress.socket, "getaddrinfo", slow)
    monkeypatch.setenv("PINQ_SEEK_DNS_RESOLVER", "system")
    policy = EgressPolicy.from_settings(Settings())
    assert policy.resolver == "system"
    t0 = time.monotonic()
    with pytest.raises(ResolveTimeout):
        policy.check("https://slow-system.test/", timeout_s=0.3)
    assert time.monotonic() - t0 < 0.6


def test_a_checkers_own_timeout_error_becomes_check_timeout() -> None:
    class Raises:
        def check(self, url: str, *, timeout_s: float | None = None) -> Any:
            raise TimeoutError("resolver gave up")

    with pytest.raises(CheckTimeout):
        check_within(Raises(), "https://x.test/", 1.0)


def test_ip_literals_need_no_resolver(zone: dict) -> None:
    target = EgressPolicy().check(f"https://{PUBLIC4}/", timeout_s=1.0)
    assert target.addresses == (PUBLIC4,) and zone["_queries"] == []


def test_dns_exceptions_other_than_absence_and_timeout_are_denials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(host: str, rdtype: str, lifetime: float) -> list[str]:
        raise dns.exception.SyntaxError("bad name")

    monkeypatch.setattr(egress, "_dns_query", broken)
    with pytest.raises(EgressDenied, match="cannot resolve"):
        EgressPolicy().check("https://x.test/", timeout_s=1.0)


# --------------------------------------------------------------------------- follow-ups


def test_a_and_aaaa_are_queried_in_parallel(zone: dict) -> None:
    zone["both.test"] = {"A": [PUBLIC4], "AAAA": [PUBLIC6], "delay": 0.3}
    t0 = time.monotonic()
    target = EgressPolicy().check("https://both.test/", timeout_s=2.0)
    assert time.monotonic() - t0 < 0.5  # one delay, not two
    assert target.addresses == (PUBLIC4, PUBLIC6)


@pytest.mark.parametrize(("hung", "answered"), [("AAAA", PUBLIC4), ("A", PUBLIC6)])
def test_one_hung_family_does_not_hide_the_other(zone: dict, hung: str, answered: str) -> None:
    family = "AAAA" if hung == "A" else "A"
    zone["half.test"] = {family: [answered], hung: "hang"}
    t0 = time.monotonic()
    target = EgressPolicy().check("https://half.test/", timeout_s=3.0)
    assert target.addresses == (answered,)
    assert time.monotonic() - t0 < 0.6  # a short grace for the other family, not the lifetime


def test_absent_plus_hung_is_a_timeout(zone: dict) -> None:
    zone["absent-hung.test"] = {"AAAA": "hang"}  # A: NoAnswer
    with pytest.raises(ResolveTimeout):
        EgressPolicy().check("https://absent-hung.test/", timeout_s=0.3)


def test_a_waiter_retries_after_a_shared_timeout_while_time_is_left(zone: dict) -> None:
    zone["slowish.test"] = {"A": [PUBLIC4], "delay": 0.5}
    results: dict[str, Any] = {}

    def owner() -> None:
        try:
            EgressPolicy().check("https://slowish.test/", timeout_s=0.2)
        except ResolveTimeout as e:
            results["owner"] = e

    def waiter() -> None:
        results["waiter"] = EgressPolicy().check("https://slowish.test/", timeout_s=2.0)

    first = threading.Thread(target=owner)
    first.start()
    time.sleep(0.05)
    second = threading.Thread(target=waiter)
    second.start()
    first.join()
    second.join()
    assert isinstance(results["owner"], ResolveTimeout)
    assert results["waiter"].addresses == (PUBLIC4,)
    assert zone["_queries"].count(("slowish.test", "A")) == 2  # shared, then its own retry


def test_the_dnspython_resolver_is_built_at_boot(
    monkeypatch: pytest.MonkeyPatch, real_dns_resolver: Any
) -> None:
    from pinq_service.settings import SettingsError

    def broken(*a: Any, **kw: Any) -> Any:
        raise dns.resolver.NoResolverConfiguration("no nameservers")

    monkeypatch.setattr(egress, "_dns_resolver", real_dns_resolver)  # the boot check itself
    egress._dns_resolver.cache_clear()
    monkeypatch.setattr(dns.resolver, "Resolver", broken)
    try:
        with pytest.raises(SettingsError, match="resolv.conf|PINQ_SEEK_DNS_RESOLVER"):
            EgressPolicy.from_settings(Settings())
        monkeypatch.setenv("PINQ_SEEK_DNS_RESOLVER", "system")
        assert EgressPolicy.from_settings(Settings()).resolver == "system"  # not built
    finally:
        egress._dns_resolver.cache_clear()


def test_fd_budget() -> None:
    from pinq_service.sources.net import SOURCE_MAX_CONNECTIONS

    assert Settings(max_mcp_sessions=10).fd_budget() == 10 * (SOURCE_MAX_CONNECTIONS + 1)
    assert Settings().fd_budget() == 64 * 17
