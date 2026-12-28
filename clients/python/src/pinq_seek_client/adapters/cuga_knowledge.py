"""Seek's look-ups in a CUGA agent's own knowledge base: no second index, and the files that a person
uploads in a conversation are there at once (docs/SEEK_CUGA.md).

`AgentKnowledge(agent)` opens one address in CUGA's process that speaks Seek's search contract (POST
`{"query", "k"}`, reply `{"results": [{"id", "title", "text"}]}`) over the agent's knowledge engine.
It can search and nothing else: no upload, no delete, no list of files.

**Who may ask.** Every request to Seek carries a key of its own (`source`), random, for one
conversation, valid while that request runs and never longer than `KEY_LIFE_S`. The documents that it
opens are fixed when it is made: the agent's, and those of that conversation. A caller cannot name
others. Any other key, and none, gets 401 and not a word more.

**What Seek gets** is the text of a piece as CUGA stored it, so its quotes check, and a title for a
person: "handbook.pdf, page 3: Travel › Fees". CUGA's instructions to its model ("reading_directive"),
its scores and its numbers for citations are not sent.

The engine is called in the event loop of the run that asked, which CUGA's stores are bound to, and
that loop is free while Seek works: CUGA searches in threads.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import socket
import threading
import time
from collections.abc import Callable, Coroutine, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

log = logging.getLogger("pinq_seek_client")

DEFAULT_PORT = 8440
KEY_LIFE_S = 600.0  # a key ends with its request, long before
AT_ONCE = 2  # one search each: the agent's documents and the conversation's
SEARCH_S = 8.0  # as long as Seek waits for one search (its CALL_TIMEOUT_S)
MAX_BODY = 64 * 1024
MAX_K = 50
IDLE_S = 120.0  # Seek keeps its connections while its models think
# Files that CUGA cuts into pieces as plain text: the "page" that it stores is the number of the piece
PLAIN_TEXT = (
    ".txt .text .log .json .xml .yaml .yml .toml .ini .cfg .conf .md".split()  # engine._load_document
)

Search = Callable[[str, int], Coroutine[Any, Any, list[dict[str, str]]]]
OnSearch = Callable[[dict[str, Any]], None]


@dataclass(frozen=True)
class _Open:
    """What one key opens."""

    search: Search = field(repr=False)
    loop: asyncio.AbstractEventLoop = field(repr=False)
    ends: float


class Lent:
    """Searches that Seek may call while its request runs, at one address of this process."""

    def __init__(self, *, port: int = DEFAULT_PORT, host: str = "127.0.0.1", url: str = "") -> None:
        self._address = _Address.at(host, port)
        self.url = url or f"http://{host}:{self._address.port}/search"

    @property
    def allow(self) -> str:
        """The entry for PINQ_SEEK_EGRESS_ALLOW_HOSTS: "host:port"."""
        rest = self.url.split("://", 1)[1].split("/", 1)[0]
        named = rest.rpartition("]")[2]
        return rest if ":" in named else f"{rest}:{443 if self.url.startswith('https') else 80}"

    def close(self) -> None:
        """Stop listening, when no other agent of this process uses the address."""
        self._address.leave()

    @contextmanager
    def lend(self, search: Search, pieces: list[str] | None = None) -> Iterator[dict[str, Any]]:
        """One entry of a Seek request's `sources`: `search`, open while the block runs. Call it in the
        event loop that the search belongs to. The texts that it has found are put in `pieces`."""

        async def kept(query: str, k: int) -> list[dict[str, str]]:
            found = await search(query, k)
            if pieces is not None:
                pieces.extend(r["text"] for r in found)
            return found

        key = secrets.token_urlsafe(32)
        opened = _Open(kept, asyncio.get_running_loop(), time.monotonic() + KEY_LIFE_S)
        self._address.keys[key] = opened
        try:
            yield {
                "type": "http",
                "name": "knowledge",
                "url": self.url,
                "headers": {"Authorization": f"Bearer {key}"},
            }
        finally:
            self._address.keys.pop(key, None)


class AgentKnowledge(Lent):
    """The documents of `agent` (a `CugaAgent` with `enable_knowledge=True`) as a source of Seek:

        docs = AgentKnowledge(agent)
        agent.add_tools(seek_tools(seek, knowledge=docs))
        review = SeekReview(seek, knowledge=docs)

    It listens on `host`:`port`, on this machine only unless `host` says otherwise. `url` is the
    address under which Seek reaches it, when that is another one (another container, a proxy with
    TLS). Seek calls no private address that its operator did not name: `allow` is the entry for the
    service's setting PINQ_SEEK_EGRESS_ALLOW_HOSTS. Agents of one process can share a port.

    `on_search`: called after each search with `{"thread_id", "query", "k", "seconds", "results"}`, for
    a log of yours; it must be quick and must not raise."""

    def __init__(
        self,
        agent: Any,
        *,
        port: int = DEFAULT_PORT,
        host: str = "127.0.0.1",
        url: str = "",
        on_search: OnSearch | None = None,
    ) -> None:
        client = getattr(agent, "knowledge", None)
        if client is None or not client.allowed_scopes():
            raise ValueError(
                "this agent has no knowledge base: CugaAgent(enable_knowledge=True), and, before "
                "CUGA is imported, DYNACONF_KNOWLEDGE__ENABLED=true in the environment"
            )
        self._agent, self._on_search = agent, on_search
        super().__init__(port=port, host=host, url=url)
        threading.Thread(
            target=_load, args=(client._engine,), name="seek-load", daemon=True
        ).start()

    def __repr__(self) -> str:
        return f"AgentKnowledge(url={self.url!r})"

    @contextmanager
    def source(
        self, thread_id: str | None, pieces: list[str] | None = None
    ) -> Iterator[dict[str, Any]]:
        """One entry of a Seek request's `sources`: the agent's documents and those of this
        conversation, open while the block runs. Call it in the event loop that the agent runs in.
        `pieces`: as for `lend`."""
        collections = self._agent.knowledge._scoped_collections_for_all(thread_id)

        async def search(query: str, k: int) -> list[dict[str, str]]:
            return await self._search(thread_id, collections, query, k)

        with self.lend(search, pieces) as source:
            yield source

    async def _search(
        self, thread_id: str | None, collections: list[tuple[str, str]], query: str, k: int
    ) -> list[dict[str, str]]:
        began = time.monotonic()
        # k in all, as Seek asks: each set of documents gets its share, and what the other leaves
        found, stats = await self._agent.knowledge._engine.search_multi(
            scoped_collections=collections, query=query, limit=k, per_scope_limit=False
        )
        if stats.failed_scopes:
            log.warning("CUGA's knowledge search failed for: %s", ", ".join(stats.failed_scopes))
            if len(stats.failed_scopes) == len(collections):
                raise RuntimeError("no search of CUGA's knowledge worked")  # not: nothing was found
        results = [_result(r) for r in found[:k]]
        if self._on_search is not None:
            record = {"thread_id": thread_id, "query": query, "k": k, "results": results}
            self._on_search(record | {"seconds": round(time.monotonic() - began, 3)})
        return results


def _load(engine: Any) -> None:
    """The embedding model of CUGA's search, loaded ahead of the first one: Seek waits `SEARCH_S` for a search."""
    try:
        engine._ensure_embeddings()
    except Exception as e:  # the first search tries again
        log.warning("CUGA's embedding model could not be loaded yet: %s", type(e).__name__)


def _result(piece: Any) -> dict[str, str]:
    """A piece as Seek takes it. Pieces of one page have one id: Seek tells them apart by their text and
    reads them as one page. The conversation's file is never taken for the agent's of the same name."""
    name, section = str(piece.filename), str(piece.section_path or "")
    plain = name.lower().endswith(tuple(PLAIN_TEXT))
    if piece.page is None:
        place, shown = f"#{section}" if section else "", name
    elif plain:
        place, shown = f"#{piece.page}", name
    else:
        place, shown = f"#p{piece.page}", f"{name}, page {piece.page}"
    return {
        "id": f"{piece.scope}/{name}{place}",
        "title": f"{shown}: {section}" if section else shown,
        "text": piece.text,
    }


# ----------------------------------------------------------------------------- the address


class _Address(ThreadingHTTPServer):
    """One listening address of this process, for every agent that uses it."""

    daemon_threads = True
    request_queue_size = 64
    allow_reuse_address = True
    here: dict[tuple[str, int], _Address] = {}
    guard = threading.Lock()

    @classmethod
    def at(cls, host: str, port: int) -> _Address:
        with cls.guard:
            found = cls.here.get((host, port)) if port else None
            if found is None:
                found = cls(host, port)
                cls.here[host, found.port] = found
                threading.Thread(
                    target=found.serve_forever, name="seek-knowledge", daemon=True
                ).start()
            found.users += 1
            return found

    def __init__(self, host: str, port: int) -> None:
        self.address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
        super().__init__((host, port), _Handler)
        self.host, self.port, self.users = host, self.server_address[1], 0
        self.keys: dict[str, _Open] = {}
        self.places = threading.BoundedSemaphore(AT_ONCE)

    def leave(self) -> None:
        with self.guard:
            self.users -= 1
            if self.users or self.here.get((self.host, self.port)) is not self:
                return
            del self.here[self.host, self.port]
        self.shutdown()
        self.server_close()

    def handle_error(self, request: Any, client_address: Any) -> None:
        log.debug("a connection to the knowledge address broke")

    def opened(self, authorization: str) -> _Open | None:
        scheme, _, key = authorization.partition(" ")
        found = self.keys.get(key) if scheme == "Bearer" else None
        return found if found is not None and time.monotonic() < found.ends else None

    def answer(self, opened: _Open, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            asked = json.loads(body)
            query, k = asked["query"], asked["k"]
            if not isinstance(query, str) or type(k) is not int or k < 1:
                raise ValueError
        except (ValueError, KeyError, TypeError, RecursionError):
            return 400, {"error": "expected {query, k}"}
        until = time.monotonic() + SEARCH_S
        if not self.places.acquire(timeout=SEARCH_S):
            return 503, {"error": "busy"}
        try:
            run = asyncio.run_coroutine_threadsafe(opened.search(query, min(k, MAX_K)), opened.loop)
            try:
                return 200, {"results": run.result(timeout=max(until - time.monotonic(), 0.1))}
            finally:
                run.cancel()
        except Exception as e:  # its text can hold a query or a path: neither is Seek's to know
            log.warning("a search of CUGA's knowledge failed: %s", type(e).__name__)
            return 503, {"error": "the search failed"}
        finally:
            self.places.release()


class _Handler(BaseHTTPRequestHandler):
    server: _Address
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "pinq-seek-client", ""
    timeout = IDLE_S

    def do_POST(self) -> None:
        opened = self.server.opened(self.headers.get("Authorization", ""))
        if opened is None:
            return self._reply(401, {"error": "unauthorized"}, last=True)
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAX_BODY:
            return self._reply(413, {"error": "the body is too long, or has no length"}, last=True)
        self._reply(*self.server.answer(opened, self.rfile.read(int(length))))

    def _reply(self, status: int, payload: dict[str, Any], *, last: bool = False) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if last:  # what the caller still sends is not read
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: Any) -> None:
        """No line for a request: the standard server writes one to stderr."""
