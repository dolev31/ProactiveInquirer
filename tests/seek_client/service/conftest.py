"""The real service for the client's integration tests: `create_app` under the gateway
profile, its tenants file and a hosted collection on disk, and fake model roles (no model
call, no cost). Two ways in:

- `asgi(service, main)`: the app in process, over httpx's ASGI transport, for the
  AsyncSeekClient (`main` gets an AsyncSeekClient and the counting transport);
- `live`: the same app behind uvicorn on a loopback port, for the SeekClient, the adapters
  and the documentation's snippets.

The service tests' hermetic fixtures (no DNS, no model-call worker left behind) apply here.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import socket
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import httpx
import pytest
from pinq_seek_client import AsyncSeekClient, RetryPolicy
from tests.seek.conftest import (  # noqa: F401  (the service tests' autouse fixtures)
    _stub_dns_resolver,
    no_host_dns_config,
    no_leftover_llm_workers,
    no_real_dns,
)
from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import STOP, LLMs, ask, cite_all, drafter_reply

from pinq_service import egress
from pinq_service.api import create_app
from pinq_service.settings import Settings
from pinq_service.sources.hosted import CollectionRegistry

KEY = "client-it-key-" + "k" * 26  # pragma: allowlist secret
TENANT = "acme"
NEED = "Who founded the company that makes the Model S?"
DOCS = [
    {
        "id": "tesla.md",
        "title": "Tesla, Inc.",
        "text": "Tesla, Inc. makes the Model S. Tesla was founded in 2003 by Martin Eberhard "
        "and Marc Tarpenning.",
    },
    {"id": "bread.txt", "title": "Bread", "text": "Sourdough bread needs a starter."},
]
_BRIEF = brief_reply("Martin Eberhard")


def answerer(prompt: str) -> str:
    """Either format's answerer: a brief JSON reply quoting the first item shown, or one
    sentence citing every item shown."""
    return _BRIEF(prompt) if '"findings": [{"item"' in prompt else cite_all(prompt)


SCRIPT: dict[str, Any] = {
    "inquirer": [ask("Which company makes the Model S?"), ask("Who founded Tesla?"), STOP],
    "drafter": drafter_reply,
    "answerer": answerer,
    "router": lambda p: '{"calls": []}',
}


@pytest.fixture(autouse=True)
def no_seek_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No PINQ_SEEK_ variable of the shell reaches a Settings built here."""
    for name in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(name)


@dataclass
class Service:
    app: Any
    settings: Settings
    llms: LLMs


def build(root: Path, *, rpm: int = 1000, **settings: Any) -> Service:
    """The app over a fresh tenants file, run store and hosted collection under `root`."""
    root.mkdir(parents=True, exist_ok=True)
    s = Settings(
        profile="gateway",
        runstore_dir=root / "runs",
        tenants_file=root / "tenants.json",
        collections_dir=root / "collections",
        **settings,
    )
    tenant = {
        "id": TENANT,
        "key_sha256": hashlib.sha256(KEY.encode()).hexdigest(),
        "collections": ["wiki"],
        "default_sources": [{"type": "hosted", "collection": "wiki"}],
        "rpm": rpm,
    }
    s.tenants_file.write_text(json.dumps({"tenants": [tenant]}))
    CollectionRegistry(
        s.collections_dir,
        unit_chars=s.unit_chars,
        cache_bytes=s.hosted_cache_bytes,
        max_collection_bytes=s.hosted_max_collection_bytes,
    ).register(TENANT, "wiki", DOCS)
    llms = LLMs(SCRIPT)
    return Service(create_app(s, llm_factory=llms), s, llms)


@pytest.fixture
def service(tmp_path: Path) -> Service:
    return build(tmp_path)


class Counting(httpx.ASGITransport):
    """The ASGI transport, counting the requests it carried."""

    def __init__(self, app: Any) -> None:
        super().__init__(app=app)
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return await super().handle_async_request(request)


T = TypeVar("T")
BASE = "http://seek.test"


def asgi(
    svc: Service,
    main: Callable[[AsyncSeekClient, Counting], Awaitable[T]],
    *,
    key: str = KEY,
    retry: RetryPolicy | None = None,
) -> T:
    """Run `main` against the app in process (its lifespan entered, ready)."""

    async def go() -> T:
        async with svc.app.router.lifespan_context(svc.app):
            transport = Counting(svc.app)
            async with httpx.AsyncClient(transport=transport, base_url=BASE) as raw:
                for _ in range(500):
                    if (await raw.get("/readyz")).status_code == 200:
                        break
                    await asyncio.sleep(0.01)
                else:
                    raise AssertionError("the app never became ready")
            transport.requests.clear()
            async with AsyncSeekClient(BASE, key, transport=transport, retry=retry) as c:
                return await main(c, transport)

    return asyncio.run(go())


async def mcp_call(
    svc: Service, query: str, method: str, params: dict[str, Any], *, key: str = KEY
) -> dict[str, Any]:
    """One stateless JSON-RPC exchange with /mcp?`query` (the app's lifespan entered): the
    `result` of the reply."""
    from pinq_seek_client._sse import SSEParser

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=svc.app), base_url=BASE) as c:
        r = await c.post(
            f"/mcp?{query}",
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            headers={
                "Authorization": f"Bearer {key}",
                "Accept": "application/json, text/event-stream",
            },
        )
    assert r.status_code == 200, r.text
    (event,) = [json.loads(data) for name, data in SSEParser().feed(r.text) if name == "message"]
    return event["result"]


@dataclass
class Live:
    url: str
    key: str
    service: Service


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def live(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Live]:
    import uvicorn

    with pytest.MonkeyPatch.context() as mp:
        for name in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
            mp.delenv(name)
        mp.setattr(egress, "_dns_resolver", _stub_dns_resolver)  # its boot reads no resolv.conf
        svc = build(tmp_path_factory.mktemp("live"))
        port = _free_port()
        server = uvicorn.Server(
            uvicorn.Config(svc.app, host="127.0.0.1", port=port, log_level="warning")
        )
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{port}"
        for _ in range(500):
            try:
                if httpx.get(f"{url}/readyz", timeout=1).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.02)
        else:
            raise AssertionError("the server never became ready")
        try:
            yield Live(url, KEY, svc)
        finally:
            server.should_exit = True
            thread.join(15)
