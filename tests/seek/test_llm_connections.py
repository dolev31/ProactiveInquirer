"""The model calls of all runs share their connections.

Each call's timeout is the time that its run has left, so no two are equal, and the model library
keeps one HTTP client for each timeout: every call opened a connection of its own, over TLS a
handshake each, and the clients kept for an hour held up to 200 idle sockets."""

from __future__ import annotations

import json
import shutil
import ssl
import subprocess
import threading
import time
import tomllib
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from packaging.requirements import Requirement

from pinq.budget import BudgetLedger
from pinq_adapters.llm.pricing import PriceTable
from pinq_service.deadline import AbandonedCalls, DeadlineLLM
from pinq_service.llm import (
    IDLE_CONNECTIONS,
    ServiceMeteredClient,
    preload_litellm,
    shared_session,
)

pytest.importorskip("litellm")
REPO = Path(__file__).resolve().parents[2]
PRICES = PriceTable(version="t", models={"openai/m": {"input": 0.0, "output": 0.0}}, fallback={})


class Provider:
    """Keeps connections open, as gateways do, and says which connection each call came on."""

    def __init__(self) -> None:
        self.came: list[int] = []
        self.cookies: list[str | None] = []
        self.url = ""
        self.at_once = 1  # a reply waits until so many calls are open
        self.open: set[int] = set()
        self.together = threading.Event()


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Provider]:
    import litellm

    monkeypatch.setattr(litellm, "client_session", None)  # tau2 sets its own when it is imported
    said = Provider()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            said.came.append(self.client_address[1])
            said.cookies.append(self.headers.get("Cookie"))
            said.open.add(self.client_address[1])
            if len(said.open) >= said.at_once:
                said.together.set()
            said.together.wait(15)
            said.open.discard(self.client_address[1])
            message = {"role": "assistant", "content": "hello"}
            raw = json.dumps(
                {"id": "x", "object": "chat.completion", "created": 0, "model": "m",
                 "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                 "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}}
            ).encode()  # fmt: skip
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Set-Cookie", "replica=7; Path=/")
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *a: Any) -> None:
            pass

    class Server(ThreadingHTTPServer):
        request_queue_size = 256
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    said.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield said
    server.shutdown()


def _run(provider: Provider, calls: int, left_s: float) -> None:
    """One run's client, as `make_llm_factory` builds one for each run, with its own deadline."""
    client = ServiceMeteredClient(
        BudgetLedger(cap=1), price_table=PRICES, models={"drafter": "openai/m"},
        base_url=provider.url, api_key="k", timeout=25.0, max_attempts=1, env={},
    )  # fmt: skip
    until = time.monotonic() + left_s
    llm = DeadlineLLM(
        client, clock=time.monotonic, limit_for=lambda r: until, abandoned=AbandonedCalls(2)
    )
    for _ in range(calls):
        said, _ = llm.complete(
            role="drafter", messages=[{"role": "user", "content": "x"}], seed=1, max_tokens=8
        )
        assert said == "hello"


def test_calls_with_different_times_left_share_a_connection(provider: Provider) -> None:
    _run(provider, 3, 20.0)
    _run(provider, 2, 9.0)  # another run
    assert len(provider.came) == 5 and len(set(provider.came)) == 1


def test_more_calls_at_once_than_are_kept_open_all_go_out(provider: Provider) -> None:
    """No reply is given before 101 calls are there: one that waited for another's connection would
    not be among them."""
    provider.at_once = IDLE_CONNECTIONS + 1
    with ThreadPoolExecutor(IDLE_CONNECTIONS + 20) as pool:
        list(pool.map(lambda i: _run(provider, 1, 20.0 + i / 100), range(IDLE_CONNECTIONS + 20)))
    assert provider.together.is_set()


def test_a_cookie_of_the_gateway_is_not_kept(provider: Provider) -> None:
    """A load balancer's cookie would hold every call of the service at one of its replicas."""
    _run(provider, 2, 20.0)
    assert provider.cookies == [None, None]


def test_a_session_that_the_operator_set_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm

    mine = object()
    monkeypatch.setattr(litellm, "client_session", mine)
    preload_litellm()
    assert litellm.client_session is mine


def test_the_model_library_is_held_at_the_version_whose_certificate_check_is_used() -> None:
    """`shared_session` checks certificates as the model library does, through a function inside it
    (`litellm.llms.custom_httpx.http_handler.get_ssl_configuration`). A version in which it moved
    ends `serve` at its start, and that is meant: with httpx's own check instead, an operator's
    `SSL_VERIFY` (a private authority's file) would be passed over without a word. To raise the
    version, find where that function is now, run this file, and raise the bound in the `service` extra
    and in `deploy/requirements.service.lock` together."""
    from litellm.llms.custom_httpx.http_handler import get_ssl_configuration

    assert callable(get_ssl_configuration)
    extra = tomllib.loads((REPO / "pyproject.toml").read_text("utf-8"))["project"][
        "optional-dependencies"
    ]["service"]
    (held,) = [r for r in map(Requirement, extra) if r.name == "litellm"]
    lock = (REPO / "deploy/requirements.service.lock").read_text("utf-8")
    (locked,) = [x.split()[0] for x in lock.splitlines() if x.startswith("litellm==")]
    locked = locked.removeprefix("litellm==")
    major, minor = (int(x) for x in locked.split(".")[:2])
    assert held.specifier.contains(locked)
    assert not held.specifier.contains(f"{major}.{minor + 1}.0")
    assert not held.specifier.contains(f"{major}.{minor - 1}.9")


def test_without_that_function_the_service_does_not_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """`serve` calls `preload_litellm` first. No other check takes the place of the library's."""
    import litellm
    from litellm.llms.custom_httpx import http_handler

    monkeypatch.setattr(litellm, "client_session", None)
    monkeypatch.delattr(http_handler, "get_ssl_configuration")
    with pytest.raises(ImportError, match="get_ssl_configuration"):
        preload_litellm()
    assert litellm.client_session is None


@pytest.fixture
def private(tmp_path: Path) -> Iterator[tuple[str, Path]]:
    """A provider over TLS whose certificate no public authority signed, and that certificate."""
    if not shutil.which("openssl"):
        pytest.skip("no openssl to make a certificate with")
    cert, secret = tmp_path / "gateway.pem", tmp_path / "gateway.key"
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2",
         "-subj", "/CN=gateway of a test", "-addext", "subjectAltName=IP:127.0.0.1",
         "-keyout", str(secret), "-out", str(cert)],
        check=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
    )  # fmt: skip

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *a: Any) -> None:
            pass

    class Server(HTTPServer):
        def handle_error(self, *a: Any) -> None:  # the handshakes that are to fail
            pass

    server = Server(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, secret)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://127.0.0.1:{server.server_port}/", cert
    server.shutdown()


def test_a_certificate_that_nobody_vouches_for_is_refused(
    private: tuple[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    for v in ("SSL_VERIFY", "SSL_CERT_FILE"):
        monkeypatch.delenv(v, raising=False)
    with shared_session() as session, pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY"):
        session.get(private[0])


@pytest.mark.parametrize("variable", ["SSL_VERIFY", "SSL_CERT_FILE"])
def test_the_operators_own_authority_is_taken(
    private: tuple[str, Path], monkeypatch: pytest.MonkeyPatch, variable: str
) -> None:
    for v in ("SSL_VERIFY", "SSL_CERT_FILE"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv(variable, str(private[1]))
    with shared_session() as session:
        assert session.get(private[0]).status_code == 200
