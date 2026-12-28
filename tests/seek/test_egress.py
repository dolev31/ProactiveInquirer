"""The URL egress policy: callers cannot point the service at its own network (SSRF)."""

from __future__ import annotations

import dataclasses
import ipaddress
import os
import socket

import pytest

from pinq_service import egress
from pinq_service.egress import (
    EgressDenied,
    EgressPolicy,
    ResolvedTarget,
    check_url,
    parse_allow_host,
)
from pinq_service.settings import Settings

PUBLIC = "93.184.216.34"


@pytest.fixture(autouse=True)
def dns(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """A fake resolver: host -> addresses. Unknown hosts fail to resolve. No network."""
    table: dict[str, list[str]] = {"search.example.com": [PUBLIC]}

    def fake(host, port, *args, **kwargs):
        if host not in table:
            raise socket.gaierror(socket.EAI_NONAME, "unknown host")
        return [
            (
                socket.AF_INET6 if ":" in ip else socket.AF_INET,
                socket.SOCK_STREAM,
                6,
                "",
                (ip, port),
            )
            for ip in table[host]
        ]

    monkeypatch.setattr(egress.socket, "getaddrinfo", fake)
    return table


def _check(url: str, *, allow_hosts=(), allow_private=False, allow_ports=()) -> ResolvedTarget:
    return check_url(
        url, allow_hosts=allow_hosts, allow_private=allow_private, allow_ports=allow_ports
    )


# --------------------------------------------------------------------------- the happy path


def test_public_https_is_allowed_and_the_checked_target_is_returned() -> None:
    target = _check("https://search.example.com/v1/search")
    assert target == ResolvedTarget(
        scheme="https", host="search.example.com", port=443, addresses=(PUBLIC,)
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        target.port = 80  # type: ignore[misc]


@pytest.mark.parametrize(
    "ip",
    [
        "2606:4700::1111",  # public IPv6
        "::ffff:93.184.216.34",  # IPv4-mapped public IPv4
        "64:ff9b::5db8:d822",  # NAT64 of a public IPv4
    ],
)
def test_public_v6_forms_are_allowed(dns: dict, ip: str) -> None:
    dns["v6.example.com"] = [ip]
    (got,) = _check("https://v6.example.com/").addresses
    assert ipaddress.ip_address(got) == ipaddress.ip_address(ip)


# --------------------------------------------------------------------------- scheme, host, port


@pytest.mark.parametrize(
    "url",
    [
        "http://search.example.com/q",  # plain http
        "ftp://search.example.com/q",
        "file:///etc/passwd",
        "https:///nohost",
        "https://search.example.com:99999/q",  # invalid port
    ],
)
def test_bad_scheme_host_or_port_is_denied(url: str) -> None:
    with pytest.raises(EgressDenied):
        _check(url)


def test_only_port_443_without_an_allowlist_entry() -> None:
    with pytest.raises(EgressDenied, match="port 8443"):
        _check("https://search.example.com:8443/")
    _check("https://search.example.com:443/")


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pw@search.example.com/",  # pragma: allowlist secret (fake)
        "https://token@search.example.com/",
        "https://:pw@search.example.com/",
    ],
)
def test_credentials_in_the_url_are_denied(url: str) -> None:
    with pytest.raises(EgressDenied, match="credentials") as err:
        _check(url)
    assert "pw" not in str(err.value) and "token" not in str(err.value)


# --------------------------------------------------------------------------- addresses

NON_PUBLIC = [
    "127.0.0.1",
    "10.0.0.5",
    "172.16.3.4",
    "192.168.1.1",
    "169.254.169.254",  # cloud metadata
    "100.64.0.1",  # carrier-grade NAT
    "0.0.0.0",
    "224.0.0.1",  # multicast
    "::1",
    "fd00::1",
    "fe80::1",
    "fec0::1",  # deprecated site-local, which ipaddress calls global
    "fd00:ec2::254",  # AWS IMDS over IPv6
    "::ffff:127.0.0.1",  # IPv4-mapped loopback
    "::127.0.0.1",  # IPv4-compatible loopback, which ipaddress calls global
    "64:ff9b::a9fe:a9fe",  # NAT64 of 169.254.169.254, which ipaddress calls global
    "64:ff9b::a00:5",  # NAT64 of 10.0.0.5
    "2002:7f00:1::1",  # 6to4 of 127.0.0.1
    "2002:a00:5::1",  # 6to4 of 10.0.0.5
    "2001:0:4136:e378:8000:63bf:f5ff:fffa",  # Teredo, client 10.0.0.5
    # Local-use NAT64 (RFC 8215) may use any RFC 6052 prefix length, so the low 32 bits are
    # not the target; the second address is 10.0.0.5 under the /48 layout yet reads as
    # 93.184.216.34 in its low 32 bits.
    "64:ff9b:1::5db8:d822",
    "64:ff9b:1:a00:0:500:5db8:d822",
]


@pytest.mark.parametrize("ip", NON_PUBLIC)
def test_non_public_addresses_are_denied(dns: dict, ip: str) -> None:
    dns["internal.example.com"] = [ip]
    with pytest.raises(EgressDenied, match="non-public"):
        _check("https://internal.example.com/")


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/",
        "https://10.0.0.5/",
        "https://[::1]:443/",
        "https://[::127.0.0.1]/",
        "https://[fec0::1]/",
        "https://[64:ff9b::a9fe:a9fe]/",
    ],
)
def test_ip_literals_are_checked_without_dns(url: str) -> None:
    with pytest.raises(EgressDenied, match="non-public"):
        _check(url)


def test_one_private_address_among_public_ones_is_denied(dns: dict) -> None:
    dns["rr.example.com"] = [PUBLIC, "10.0.0.5"]
    with pytest.raises(EgressDenied, match="non-public"):
        _check("https://rr.example.com/")


def test_unresolvable_host_is_denied() -> None:
    with pytest.raises(EgressDenied, match="resolve"):
        _check("https://nowhere.invalid/")


# --------------------------------------------------------------------------- allowlist


def test_allowlisted_host_may_use_http_its_port_and_a_private_address(dns: dict) -> None:
    dns["search.internal"] = ["10.0.0.5"]
    target = _check("http://search.internal:8080/q", allow_hosts=["search.internal:8080"])
    assert target == ResolvedTarget("http", "search.internal", 8080, ("10.0.0.5",))
    _check("https://SEARCH.internal./q", allow_hosts=["search.internal"])
    # Allowlisting the host does not open other ports; http's port 80 must be listed too.
    with pytest.raises(EgressDenied, match="port 8080"):
        _check("http://search.internal:8080/q", allow_hosts=["search.internal"])
    with pytest.raises(EgressDenied, match="port 80"):
        _check("http://search.internal/q", allow_hosts=["search.internal"])
    _check("http://search.internal/q", allow_hosts=["search.internal:80"])


def test_allowlisted_host_may_reach_loopback(dns: dict) -> None:
    dns["sidecar.local"] = ["127.0.0.1"]
    _check("https://sidecar.local/", allow_hosts=["sidecar.local"])


def test_allowlisted_host_must_still_resolve() -> None:
    with pytest.raises(EgressDenied, match="resolve"):
        _check("https://search.internal/", allow_hosts=["search.internal"])


def test_allowlist_is_exact_not_a_suffix(dns: dict) -> None:
    dns["evil-search.internal"] = ["10.0.0.5"]
    with pytest.raises(EgressDenied):
        _check("https://evil-search.internal/", allow_hosts=["search.internal"])


def test_userinfo_cannot_smuggle_an_allowlisted_host(dns: dict) -> None:
    dns["evil.example.com"] = [PUBLIC]
    with pytest.raises(EgressDenied, match="credentials"):
        _check("https://search.internal@evil.example.com/", allow_hosts=["search.internal"])


@pytest.mark.parametrize(
    "entry,parsed",
    [
        ("search.internal", ("search.internal", None)),
        ("Search.Internal.", ("search.internal", None)),
        ("search.internal:8080", ("search.internal", 8080)),
        ("my_svc.ns.svc", ("my_svc.ns.svc", None)),
        ("10.0.0.5:9200", ("10.0.0.5", 9200)),
        ("[::1]:8443", ("::1", 8443)),
        ("[fd00::1]", ("fd00::1", None)),
    ],
)
def test_parse_allow_host(entry: str, parsed: tuple) -> None:
    assert parse_allow_host(entry) == parsed


@pytest.mark.parametrize(
    "entry",
    [
        "https://search.internal",
        "search.internal/path",
        "user@search.internal",
        "search.internal:0",
        "search.internal:65536",
        "search.internal:http",
        "search internal",
        "",
        ":8080",
        "::1",  # an IPv6 literal must be bracketed
        "-bad.example.com",
        "a" * 64 + ".example.com",
    ],
)
def test_parse_allow_host_rejects_bad_entries(entry: str) -> None:
    with pytest.raises(ValueError):
        parse_allow_host(entry)


# --------------------------------------------------------------------------- allow_private


def test_allow_private_permits_private_https_but_not_http(dns: dict) -> None:
    dns["svc.cluster.local"] = ["10.0.0.5"]
    assert _check("https://svc.cluster.local/", allow_private=True).addresses == ("10.0.0.5",)
    with pytest.raises(EgressDenied, match="https"):
        _check("http://svc.cluster.local/", allow_private=True)


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "::1",
        "169.254.169.254",
        "169.254.1.1",
        "fe80::1",
        "0.0.0.0",
        "::",
        "fd00:ec2::254",
        "::ffff:127.0.0.1",
        "64:ff9b::a9fe:a9fe",
    ],
)
def test_allow_private_never_opens_loopback_link_local_or_metadata(dns: dict, ip: str) -> None:
    dns["svc.cluster.local"] = [ip]
    with pytest.raises(EgressDenied, match="non-public"):
        _check("https://svc.cluster.local/", allow_private=True)


# --------------------------------------------------------------------------- policy object


def test_policy_from_settings(monkeypatch: pytest.MonkeyPatch, dns: dict) -> None:
    for key in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_HOSTS", '["search.internal:80"]')
    monkeypatch.setenv("PINQ_SEEK_DNS_RESOLVER", "system")  # this module fakes getaddrinfo
    dns["search.internal"] = ["10.0.0.5"]
    policy = EgressPolicy.from_settings(Settings())
    assert policy.check("http://search.internal/q").addresses == ("10.0.0.5",)
    with pytest.raises(EgressDenied):
        policy.check("https://127.0.0.1/")


def test_local_use_nat64_is_reachable_with_allow_private(dns: dict) -> None:
    # Non-public, but not one of the never-allowed classes.
    dns["nat64.internal"] = ["64:ff9b:1:a00:0:500:5db8:d822"]
    _check("https://nat64.internal/", allow_private=True)
    _check("https://nat64.internal/", allow_hosts=["nat64.internal"])


def test_allow_ports_opens_a_port_for_any_host_but_keeps_address_checks(dns: dict) -> None:
    dns["internal.example.com"] = ["10.0.0.5"]
    assert _check("https://search.example.com:8443/", allow_ports=(8443,)).port == 8443
    with pytest.raises(EgressDenied, match="non-public"):
        _check("https://internal.example.com:8443/", allow_ports=(8443,))
    with pytest.raises(EgressDenied, match="port 8444"):
        _check("https://search.example.com:8444/", allow_ports=(8443,))
    with pytest.raises(EgressDenied, match="https"):
        _check("http://search.example.com:8443/", allow_ports=(8443,))


def test_policy_carries_allow_ports(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_PORTS", "[8443]")
    monkeypatch.setenv("PINQ_SEEK_DNS_RESOLVER", "system")  # this module fakes getaddrinfo
    policy = EgressPolicy.from_settings(Settings())
    assert policy.allow_ports == (8443,)
    assert policy.check("https://search.example.com:8443/").port == 8443
