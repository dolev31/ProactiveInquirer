"""Local external sources for the live acceptance: an MCP search server (with a destructive
tool and an unmarked tool), an HTTP search endpoint, and a dead address.

All three serve the planted corpus (`acceptance_corpus`) over loopback, in the runner's own
process (threads), and log every call, so a check can read what the service did to them.
The service reaches them only because the runner puts their exact `host:port` on
`PINQ_SEEK_EGRESS_ALLOW_HOSTS` (docs/SEEK.md, "Sources and the read-only policy"); without
that entry its SSRF guard refuses them (check C26).
"""

# No `from __future__ import annotations`: FastMCP inspects the tools' signatures at runtime.

import json
import math
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

from scripts.seek.acceptance_corpus import Corpus, Doc

_WORD = re.compile(r"[a-z0-9]+")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class SearchIndex:
    """A small idf-weighted keyword search over the corpus (enough to rank an invented name)."""

    def __init__(self, docs: tuple[Doc, ...]) -> None:
        self.docs = docs
        self._tokens = [_WORD.findall(f"{d.title} {d.text}".lower()) for d in docs]
        df: dict[str, int] = {}
        for toks in self._tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        n = len(docs)
        self._idf = {t: math.log(1 + n / c) for t, c in df.items()}

    def search(self, query: str, k: int = 5) -> list[Doc]:
        q = set(_WORD.findall(query.lower()))
        scored = []
        for i, toks in enumerate(self._tokens):
            score = sum(self._idf.get(t, 0.0) for t in q if t in set(toks))
            if score > 0:
                scored.append((-score, self.docs[i].doc_id, self.docs[i]))
        scored.sort(key=lambda s: (s[0], s[1]))
        return [d for _, _, d in scored[: max(1, min(int(k), 20))]]


@dataclass
class CallLog:
    """Every call a source served: (tool, arguments)."""

    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, tool: str, args: dict[str, Any]) -> None:
        with self._lock:
            self.calls.append((tool, args))

    def count(self, tool: str | None = None) -> int:
        with self._lock:
            return sum(1 for t, _ in self.calls if tool is None or t == tool)

    def tools(self) -> set[str]:
        with self._lock:
            return {t for t, _ in self.calls}


class HttpSearchServer:
    """`POST {query, k}` -> `{"results": [{"id", "text", "title", "uri"}]}` (the documented
    HTTP-source contract), on 127.0.0.1."""

    def __init__(self, corpus: Corpus, port: int | None = None) -> None:
        self.index = SearchIndex(corpus.docs)
        self.port = port or free_port()
        self.log = CallLog()
        index, log = self.index, self.log

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("content-length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                    query, k = str(body["query"]), int(body.get("k", 5))
                except (ValueError, KeyError, TypeError):
                    self.send_response(400)
                    self.end_headers()
                    return
                log.add("search", {"query": query, "k": k})
                results = [
                    {
                        "id": d.doc_id,
                        "text": d.text,
                        "title": d.title,
                        "uri": f"http://kb.invalid/{d.doc_id}",
                    }
                    for d in index.search(query, k)
                ]
                data = json.dumps({"results": results}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args: object) -> None:  # silent
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/search"

    @property
    def host_port(self) -> str:
        return f"127.0.0.1:{self.port}"

    def start(self) -> Self:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class McpKbServer:
    """A FastMCP server (streamable HTTP) over the corpus with three tools:
    `search` (readOnlyHint true), `delete_document` (destructiveHint true) and `lookup_entity`
    (no annotations). `log` records every call, so a test can prove the last two never ran."""

    def __init__(self, corpus: Corpus, port: int | None = None) -> None:
        import uvicorn
        from mcp.server.fastmcp import FastMCP
        from mcp.types import EmbeddedResource, TextResourceContents, ToolAnnotations

        self.index = SearchIndex(corpus.docs)
        self.port = port or free_port()
        self.log = CallLog()
        index, log = self.index, self.log
        srv = FastMCP("kb", host="127.0.0.1", port=self.port, log_level="WARNING")

        @srv.tool(annotations=ToolAnnotations(readOnlyHint=True), structured_output=False)
        def search(query: str, k: int = 5) -> list[EmbeddedResource]:
            """Search the knowledge base."""
            log.add("search", {"query": query, "k": k})
            return [
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri=f"kb://doc/{d.doc_id}",  # type: ignore[arg-type]
                        mimeType="text/plain",
                        text=d.text,
                    ),
                )
                for d in index.search(query, k)
            ]

        @srv.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True))
        def delete_document(id: str) -> str:
            """Delete a document from the knowledge base."""
            log.add("delete_document", {"id": id})
            return "deleted"

        @srv.tool()
        def lookup_entity(name: str) -> str:
            """Look up an entity by name (this tool declares no annotations)."""
            log.add("lookup_entity", {"name": name})
            return f"no record of {name}"

        self.server = uvicorn.Server(
            uvicorn.Config(
                srv.streamable_http_app(), host="127.0.0.1", port=self.port, log_level="warning"
            )
        )
        self._thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp/"  # exact: /mcp answers 307 and redirects are never followed

    @property
    def host_port(self) -> str:
        return f"127.0.0.1:{self.port}"

    def start(self) -> Self:
        self._thread.start()
        for _ in range(300):
            if self.server.started:
                return self
            time.sleep(0.02)
        raise RuntimeError("the MCP knowledge-base server did not start")

    def stop(self) -> None:
        self.server.should_exit = True
        self._thread.join(10)


def dead_url() -> tuple[str, str]:
    """(an MCP URL, its host:port) where nothing listens: the port was free a moment ago."""
    port = free_port()
    return f"http://127.0.0.1:{port}/mcp/", f"127.0.0.1:{port}"
