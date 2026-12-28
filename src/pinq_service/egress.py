"""Egress policy for caller-supplied URLs.

Callers name the HTTP and MCP endpoints the service will connect to, which makes the service a
request-forgery vector into its own network. The rule:

- no credentials in the URL (`user:pw@host`); authentication travels in headers;
- the scheme is https, or http for a host on the server's allowlist;
- the port is 443, a port in `allow_ports` (any host, address checks unchanged), or a port
  named on an allowlist entry for that host (`"host:port"`); so an allowlisted plain-http host
  needs `"host:80"`;
- every address the host resolves to is public. An address is judged together with any IPv4
  address embedded in it (IPv4-mapped, IPv4-compatible, NAT64 64:ff9b::/96, 6to4, Teredo),
  because `ipaddress` calls several of those forms "global" when they reach private targets.
  Local-use NAT64 (64:ff9b:1::/48, RFC 8215) is NOT decoded: operators may embed the IPv4
  at any RFC 6052 prefix length there, so the low 32 bits prove nothing. The whole /48 is
  non-public (reachable with `allow_private` or via the allowlist).
  Two exceptions:
  * a host on the allowlist may resolve anywhere (the operator named it);
  * with `allow_private` (a deployment whose sources live on a private network), private
    ranges are allowed, but loopback, link-local, unspecified, multicast, reserved and the
    cloud metadata addresses never are.

Allowlist entries are `hostname`, `hostname:port`, an IPv4 literal, or a bracketed IPv6 literal,
optionally with a port; they match the URL's host exactly (case-insensitive, trailing dot
ignored), never as a suffix.

**Resolution.** `resolver="dnspython"` (the service default, `Settings.dns_resolver`) queries
A and AAAA in parallel, one short-lived thread per family, each with `lifetime` = the time
left of `timeout_s`: no query outlives the deadline, so names that never resolve cannot starve
other lookups. Once one family has answered with addresses, the other gets at most
`FAMILY_GRACE_S` more; a family that times out does not hide the other's addresses (only no
addresses plus a timeout is a `ResolveTimeout`). The resolver configuration is built once, at
boot (`EgressPolicy.from_settings`), so a missing or invalid resolv.conf fails start-up.
It reads `/etc/resolv.conf` (search domains apply, as for the system resolver) but not
`/etc/hosts`. `resolver="system"` is the explicit opt-in to `getaddrinfo` (which does read
`/etc/hosts`); with a timeout it runs on a 16-thread pool, and a lookup stuck in the OS
resolver holds one of those threads until the OS gives up. Either way, concurrent lookups of
one (resolver, host) are shared: one query, every waiter bounded by its own timeout; a waiter
that receives the first caller's timeout while it still has time left retries once, on its own,
within its remaining deadline. A timeout raises `ResolveTimeout` (a TimeoutError,
not a denial).

`check_url` returns the `ResolvedTarget` it checked. The HTTP client resolves the name again
when it connects, so a hostile DNS server can rebind between check and connect unless the
transport connects to `ResolvedTarget.addresses` (with the original host for TLS SNI and the
Host header). Every redirect is a new URL and must be checked again (or redirects disabled).
"""

from __future__ import annotations

import functools
import ipaddress
import queue
import re
import socket
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from pinq_service.settings import Settings

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
DnsResolver = Literal["dnspython", "system"]
DEFAULT_DNS_TIMEOUT_S = 10.0
FAMILY_GRACE_S = 0.25  # after one family answered, how long the other may still take
_MIN_RETRY_S = 0.05  # a waiter with less time left than this does not retry

_DEFAULT_PORT = {"https": 443, "http": 80}
_ALWAYS_PORT = 443
_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_SITE_LOCAL = ipaddress.ip_network("fec0::/10")
_THIS_NETWORK = ipaddress.ip_network("0.0.0.0/8")
_METADATA = frozenset(ipaddress.ip_address(a) for a in ("169.254.169.254", "fd00:ec2::254"))
_LABEL = r"(?!-)[a-z0-9_-]{1,63}(?<!-)"
_HOSTNAME = re.compile(rf"^(?=.{{1,253}}$){_LABEL}(?:\.{_LABEL})*$")
_ENTRY = re.compile(r"^(?:\[(?P<v6>[0-9a-f:.]+)\]|(?P<name>[^:\[\]]+))(?::(?P<port>[0-9]{1,5}))?$")


class EgressDenied(ValueError):
    """The URL may not be contacted under the server's egress policy."""


class ResolveTimeout(TimeoutError):
    """The host did not resolve within the time allowed (not a policy decision)."""


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    """What was checked: connect to these addresses, for this host, on this port."""

    scheme: str
    host: str
    port: int
    addresses: tuple[str, ...]


def _norm_host(host: str) -> str:
    return host.lower().rstrip(".")


def parse_allow_host(entry: str) -> tuple[str, int | None]:
    """`"host"` / `"host:port"` / `"[v6]:port"` -> (normalized host, port or None).

    Raises ValueError on anything else (a scheme, a path, userinfo, a bad port or name).
    """
    m = _ENTRY.fullmatch(_norm_host(entry))
    if not m:
        raise ValueError(f"egress allowlist entry {entry!r} is not host or host:port")
    port = int(m["port"]) if m["port"] else None
    if port is not None and not 1 <= port <= 65535:
        raise ValueError(f"egress allowlist entry {entry!r}: port out of range")
    if m["v6"] is not None:
        try:
            return str(ipaddress.IPv6Address(m["v6"])), port
        except ValueError:
            raise ValueError(f"egress allowlist entry {entry!r}: bad IPv6 literal") from None
    name = _norm_host(m["name"])
    if not _HOSTNAME.fullmatch(name):
        raise ValueError(f"egress allowlist entry {entry!r}: not a hostname")
    return name, port


def _views(ip: IPAddress) -> list[IPAddress]:
    """The addresses that decide `ip`: the IPv4 addresses it embeds, or else itself.

    A transition address reaches its embedded IPv4, so that is what is judged; the IPv6 wrapper
    is not, because `ipaddress` files most wrappers under reserved ::/8 or non-global ranges
    whatever they point at.
    """
    if not isinstance(ip, ipaddress.IPv6Address):
        return [ip]
    out: list[IPAddress] = []
    if ip.ipv4_mapped is not None:
        out.append(ip.ipv4_mapped)
    if ip in _NAT64 or int(ip) >> 32 == 0:  # well-known NAT64 / IPv4-compatible
        out.append(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
    if ip.sixtofour is not None:
        out.append(ip.sixtofour)
    if ip.teredo is not None:
        out.append(ip.teredo[1])
    return out or [ip]


def _never_allowed(ip: IPAddress) -> bool:
    """Off-limits even with allow_private: the host itself and the metadata service."""
    if isinstance(ip, ipaddress.IPv6Address) and ip in _NAT64_LOCAL:
        # Undecodable, so none of these classes can be shown; is_reserved (all of ::/8) would
        # otherwise lock it out of allow_private too. _is_public still refuses it.
        return False
    return any(
        v.is_loopback
        or v.is_link_local
        or v.is_unspecified
        or v.is_multicast
        or v.is_reserved
        or v in _METADATA
        or (isinstance(v, ipaddress.IPv4Address) and v in _THIS_NETWORK)
        for v in _views(ip)
    )


def _is_public(ip: IPAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip in _NAT64_LOCAL:
        return False
    return not _never_allowed(ip) and all(
        v.is_global and not (isinstance(v, ipaddress.IPv6Address) and v in _SITE_LOCAL)
        for v in _views(ip)
    )


def _parse(addresses: Iterable[str]) -> list[IPAddress]:
    # Strip an IPv6 zone id ("fe80::1%en0") before parsing; keep first-seen order.
    return list(dict.fromkeys(ipaddress.ip_address(str(a).split("%", 1)[0]) for a in addresses))


@functools.cache
def _dns_resolver() -> object:
    import dns.resolver

    return dns.resolver.Resolver()  # reads /etc/resolv.conf once


def _dns_query(host: str, rdtype: str, lifetime: float) -> list[str]:
    """One dnspython query (the seam tests replace); raises dnspython's exceptions."""
    resolver = _dns_resolver()
    answer = resolver.resolve(host, rdtype, lifetime=lifetime, search=True)  # type: ignore[attr-defined]
    return [r.address for r in answer]


def _family_query(host: str, rdtype: str, deadline: float, out: queue.Queue) -> None:
    """One family's query, reported as (rdtype, kind, value); never raises."""
    import dns.exception
    import dns.resolver

    left = deadline - time.monotonic()
    try:
        if left <= 0:
            raise dns.exception.Timeout()
        addresses = _dns_query(host, rdtype, left)
        out.put((rdtype, "ok" if addresses else "absent", addresses))
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer, dns.resolver.NoNameservers):
        out.put((rdtype, "absent", None))
    except dns.exception.Timeout:
        out.put((rdtype, "timeout", None))
    except Exception as e:  # DNSException, OSError, UnicodeError, ...: reported, not raised
        out.put((rdtype, "error", e))


def _lookup_dnspython(host: str, port: int, timeout_s: float | None) -> list[IPAddress]:
    deadline = time.monotonic() + (DEFAULT_DNS_TIMEOUT_S if timeout_s is None else timeout_s)
    results: queue.Queue = queue.Queue()
    for rdtype in ("A", "AAAA"):
        threading.Thread(
            target=_family_query,
            args=(host, rdtype, deadline, results),
            name=f"egress-dns-{rdtype}",
            daemon=True,
        ).start()
    outcomes: dict[str, tuple[str, Any]] = {}
    wait_until = deadline
    while len(outcomes) < 2:
        try:
            rdtype, kind, value = results.get(timeout=max(wait_until - time.monotonic(), 0.0))
        except queue.Empty:
            break
        outcomes[rdtype] = (kind, value)
        if kind == "ok":
            wait_until = min(deadline, time.monotonic() + FAMILY_GRACE_S)
    found = [
        a
        for rdtype in ("A", "AAAA")
        if outcomes.get(rdtype, ("",))[0] == "ok"
        for a in outcomes[rdtype][1]
    ]
    if found:
        return _parse(found)
    if len(outcomes) < 2 or any(kind == "timeout" for kind, _ in outcomes.values()):
        raise ResolveTimeout(f"resolving {host!r} timed out")
    errors = [value for kind, value in outcomes.values() if kind == "error"]
    if errors:
        raise EgressDenied(f"cannot resolve host {host!r}: {type(errors[0]).__name__}")
    raise EgressDenied(f"cannot resolve host {host!r}: no addresses")


def init_dns_resolver() -> None:
    """Build the dnspython resolver now; SettingsError if the host has no usable config."""
    from pinq_service.settings import SettingsError

    try:
        _dns_resolver()
    except Exception as e:  # NoResolverConfiguration, OSError, ...
        raise SettingsError(
            f"dns_resolver='dnspython' but no usable resolver configuration "
            f"({type(e).__name__}: {e}); fix /etc/resolv.conf or set "
            "PINQ_SEEK_DNS_RESOLVER=system"
        ) from None


def _getaddrinfo(host: str, port: int) -> list[IPAddress]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as e:
        raise EgressDenied(f"cannot resolve host {host!r}: {e}") from None
    addrs = _parse(i[4][0] for i in infos)
    if not addrs:
        raise EgressDenied(f"cannot resolve host {host!r}: no addresses")
    return addrs


_SYSTEM_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="egress-dns")


def _lookup_system(host: str, port: int, timeout_s: float | None) -> list[IPAddress]:
    if timeout_s is None:
        return _getaddrinfo(host, port)
    future = _SYSTEM_POOL.submit(_getaddrinfo, host, port)
    try:
        return future.result(timeout=max(timeout_s, 0.0))
    except TimeoutError:
        if future.done():
            raise
        raise ResolveTimeout(f"resolving {host!r} timed out") from None


_LOOKUPS: dict[str, Callable[[str, int, float | None], list[IPAddress]]] = {
    "dnspython": _lookup_dnspython,
    "system": _lookup_system,
}
_INFLIGHT: dict[tuple[str, str, int], Future[list[IPAddress]]] = {}
_INFLIGHT_LOCK = threading.Lock()


def _resolve(host: str, port: int, resolver: str, timeout_s: float | None) -> list[IPAddress]:
    """Resolve once per concurrent (resolver, host, port); every caller keeps its own bound."""
    if resolver not in _LOOKUPS:
        raise ValueError(f"unknown DNS resolver {resolver!r}")
    key = (resolver, host, port)
    with _INFLIGHT_LOCK:
        shared = _INFLIGHT.get(key)
        if shared is None:
            mine: Future[list[IPAddress]] = Future()
            _INFLIGHT[key] = mine
    if shared is not None:
        started = time.monotonic()
        try:
            return shared.result(timeout=timeout_s)
        except TimeoutError:
            if not shared.done():  # this caller's own deadline
                raise ResolveTimeout(f"resolving {host!r} timed out") from None
            # The first caller ran out of time; retry once, alone, if time is left.
            left = None if timeout_s is None else timeout_s - (time.monotonic() - started)
            if left is not None and left < _MIN_RETRY_S:
                raise
            return _LOOKUPS[resolver](host, port, left)
    try:
        result = _LOOKUPS[resolver](host, port, timeout_s)
    except Exception as e:
        mine.set_exception(e)
        raise
    else:
        mine.set_result(result)
        return result
    finally:
        with _INFLIGHT_LOCK:
            _INFLIGHT.pop(key, None)


def _addresses(
    host: str, port: int, resolver: str = "system", timeout_s: float | None = None
) -> list[IPAddress]:
    try:
        return [ipaddress.ip_address(host)]
    except ValueError:
        pass
    return _resolve(host, port, resolver, timeout_s)


def _allowed_ports(
    host: str, allow_hosts: Iterable[str], allow_ports: Iterable[int]
) -> tuple[bool, set[int]]:
    listed, ports = False, {_ALWAYS_PORT, *allow_ports}
    for entry in allow_hosts:
        h, p = parse_allow_host(entry)
        if h == host:
            listed = True
            if p is not None:
                ports.add(p)
    return listed, ports


def check_url(
    url: str,
    *,
    allow_hosts: Sequence[str],
    allow_private: bool,
    allow_ports: Sequence[int] = (),
    resolver: DnsResolver = "system",
    timeout_s: float | None = None,
) -> ResolvedTarget:
    """The checked target if `url` may be contacted; raise EgressDenied otherwise.

    Resolution uses `resolver` within `timeout_s` (ResolveTimeout past it); see the module
    docstring. The service goes through `EgressPolicy`, whose default is dnspython.

    Raises ValueError (not EgressDenied) for a malformed `allow_hosts` entry: that is a server
    configuration error, which Settings rejects at load.
    """
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise EgressDenied("malformed URL") from None
    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise EgressDenied("credentials in the URL are not allowed; send them as headers")
    scheme = parts.scheme.lower()
    if scheme not in _DEFAULT_PORT:
        raise EgressDenied(f"scheme {scheme!r} is not allowed (https only)")
    host = _norm_host(parts.hostname or "")
    if not host:
        raise EgressDenied("URL has no host")
    listed, ports = _allowed_ports(host, allow_hosts, allow_ports)
    if scheme != "https" and not listed:
        raise EgressDenied(f"plain {scheme} is allowed only for allowlisted hosts; use https")
    port = port or _DEFAULT_PORT[scheme]
    if port not in ports:
        raise EgressDenied(f"port {port} is not allowed for {host!r} (allowlist 'host:{port}')")
    addrs = _addresses(host, port, resolver, timeout_s)
    for ip in addrs:
        if listed:
            continue
        if not (allow_private and not _never_allowed(ip)) and not _is_public(ip):
            raise EgressDenied(f"host {host!r} resolves to non-public address {ip}")
    return ResolvedTarget(scheme, host, port, tuple(str(a) for a in addrs))


@dataclass(frozen=True, slots=True)
class EgressPolicy:
    """`check_url` bound to one server configuration; what sources receive as `egress`."""

    allow_hosts: tuple[str, ...] = ()
    allow_private: bool = False
    allow_ports: tuple[int, ...] = ()
    resolver: DnsResolver = "dnspython"

    @classmethod
    def from_settings(cls, settings: Settings) -> EgressPolicy:
        """The policy for this server. With dnspython, builds the resolver now, so a host
        without a usable resolv.conf fails at boot (SettingsError), not per request."""
        if settings.dns_resolver == "dnspython":
            init_dns_resolver()
        return cls(
            tuple(settings.egress_allow_hosts),
            settings.egress_allow_private,
            tuple(settings.egress_allow_ports),
            settings.dns_resolver,
        )

    def check(self, url: str, *, timeout_s: float | None = None) -> ResolvedTarget:
        return check_url(
            url,
            allow_hosts=self.allow_hosts,
            allow_private=self.allow_private,
            allow_ports=self.allow_ports,
            resolver=self.resolver,
            timeout_s=timeout_s,
        )
