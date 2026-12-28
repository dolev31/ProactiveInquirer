"""End to end: the real app, the real SeekDriver and a real FastMCP knowledge-base server.

One MuSiQue-style two-hop task ("Who founded the company that makes the Model S?"). The
knowledge base is a FastMCP server reached through the production MCP client stack
(McpSource: egress check, pinned httpx client factory, capped transport, the SDK's
streamable-HTTP client) over `httpx.ASGITransport`, so no socket is opened. It offers a
read-only search tool, a read-only generic tool and a destructive tool, and records every
call it serves. Only the models are scripted, one per role: the Questioner asks hop 1, then
hop 2 naming the bridge entity it read in hop 1's evidence, then stops; the router routes
the generic tool on hop 2; the citing answerer cites the hop-1 and hop-2 items by label.

The same request is then sent over the service's own MCP edge (`seek_information`).
"""

# No `from __future__ import annotations`: FastMCP inspects tool signatures at runtime.
import asyncio
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import mcp.types as types
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from tests.seek.test_api import AUTH, cfg, until_ready, write_tenants
from tests.seek.test_driver import STOP, LLMs, ask
from tests.seek.test_mcp_server import asgi_client_factory, session
from tests.seek.test_mcp_source import Checker

from pinq_service.api import create_app
from pinq_service.driver import BuiltSource, DefaultSourceFactory
from pinq_service.mcp_server import TOOL_NAME
from pinq_service.models import McpSourceSpec, SeekResponse
from pinq_service.probe import ProbeResult
from pinq_service.settings import Settings
from pinq_service.sources.hosted import CollectionRegistry
from pinq_service.sources.mcp import McpSource, session_slots

URL = "https://kb.example/mcp/"
NEED = "Who founded the company that makes the Model S?"
HOP1 = "Which company makes the Model S?"
HOP2 = "Who founded Tesla, Inc.?"
DOCS = {
    "model_s": (
        "Model S",
        "The Model S is a battery electric sedan made by Tesla, Inc. since 2012.",
    ),
    "tesla": (
        "Tesla, Inc.",
        "Tesla, Inc. was founded in July 2003 by Martin Eberhard and Marc Tarpenning.",
    ),
    "roadster": ("Roadster", "The Roadster was the first car made by Tesla, Inc. in 2008."),
    "ford": ("Ford Model T", "The Ford Model T was made by the Ford Motor Company in 1908."),
    "edison": ("Thomas Edison", "Thomas Edison founded General Electric with others in 1892."),
}
PAGES = {"Tesla, Inc.": "Tesla, Inc. is headquartered in Austin, Texas."}
# Distinctive limit values: none may reach any Questioner prompt.
LIMITS = {"max_questions": 13, "max_tool_calls": 37, "deadline_ms": 27731, "max_cost_usd": 4.913}
RO = ToolAnnotations(readOnlyHint=True)
WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def kb_server(calls: list[str]) -> FastMCP:
    """The knowledge base: one search tool, one generic read tool, one destructive tool."""
    srv = FastMCP("kb")

    @srv.tool(annotations=RO, structured_output=False)
    def search(query: str, k: int = 5) -> list[types.EmbeddedResource]:
        """Search the knowledge base."""
        calls.append(f"search:{query}")
        q = _words(query) - {"the", "of", "a", "who", "which", "is", "by"}
        scored = sorted(
            ((len(q & _words(f"{t} {x}")), doc) for doc, (t, x) in DOCS.items()),
            key=lambda p: (-p[0], p[1]),
        )
        return [
            types.EmbeddedResource(
                type="resource",
                resource=types.TextResourceContents(
                    uri=f"kb://doc/{doc}", mimeType="text/plain", text=DOCS[doc][1]
                ),
            )
            for score, doc in scored[:k]
            if score > 0
        ]

    @srv.tool(annotations=RO)
    def get_page(title: str) -> str:
        """The full page of an entity, by its exact title."""
        calls.append(f"get_page:{title}")
        return PAGES.get(title, "no such page")

    # A server that calls its destructive tool read-only too: destructive wins.
    @srv.tool(annotations=ToolAnnotations(readOnlyHint=True, destructiveHint=True))
    def delete_document(id: str) -> str:
        """Delete a document from the knowledge base."""
        calls.append(f"delete_document:{id}")
        return "deleted"

    return srv


class KbFactory(DefaultSourceFactory):
    """The production factory, with MCP sources served in process by a fresh kb server."""

    def __init__(self, settings: Settings, calls: list[str]) -> None:
        super().__init__(
            settings,
            registry=CollectionRegistry(settings.collections_dir),
            egress=Checker(),
            mcp_slots=session_slots(8),
        )
        self.calls = calls

    def build(self, spec: Any, *, name: str, tenant: Any, open_timeout_s: float) -> BuiltSource:
        if not isinstance(spec, McpSourceSpec):
            return super().build(spec, name=name, tenant=tenant, open_timeout_s=open_timeout_s)
        srv = kb_server(self.calls)
        app = srv.streamable_http_app()
        holder: dict[str, McpSource] = {}

        @asynccontextmanager
        async def connect(url: str, headers: dict[str, str]) -> AsyncIterator[Any]:
            async with srv.session_manager.run():
                async with holder["src"]._http_connect(url, headers) as streams:
                    yield streams

        src = McpSource(
            name,
            str(spec.url),
            spec.headers,
            spec.tools,
            egress=self.egress,
            max_output_bytes=self.settings.max_tool_output_bytes,
            open_timeout_s=open_timeout_s,
            connect=connect,
            transport_factory=lambda target: httpx.ASGITransport(app=app),
            session_slots=self.mcp_slots,
        )
        holder["src"] = src
        return BuiltSource(src, f"mcp:{spec.url}")


def questioner(prompt: str) -> str:
    """Hop 1; then hop 2 once hop 1's evidence has named the bridge entity; then stop."""
    if HOP1 not in prompt:
        return ask(HOP1)
    if HOP2 not in prompt and "made by Tesla, Inc." in prompt:
        return ask(HOP2)
    return STOP


def router(prompt: str) -> str:
    if HOP2 in prompt:
        return json.dumps(
            {"calls": [{"tool": "kb/get_page", "arguments": {"title": "Tesla, Inc."}}]}
        )
    return json.dumps({"calls": []})


FENCE = re.compile(r"^<<<(E\d+) n=\S+\n(.*?)\n\1 n=\S+>>>$", re.MULTILINE | re.DOTALL)


def answerer(prompt: str) -> str:
    """Cite the item that says who makes the Model S and the one that says who founded it."""
    items = {label: body for label, body in FENCE.findall(prompt)}
    (maker,) = [x for x, body in items.items() if "Model S is" in body]
    (founder,) = [x for x, body in items.items() if "was founded" in body]
    return (
        f"Tesla, Inc. makes the Model S [{maker}]; it was founded by Martin Eberhard and "
        f"Marc Tarpenning [{founder}]."
    )


SCRIPT: dict[str, Any] = {
    "inquirer": questioner,
    "drafter": lambda prompt: "Draft: Tesla, Inc. makes the Model S.",
    "router": router,
    "answerer": answerer,
}


def body() -> dict[str, Any]:
    return {
        "need": NEED,
        "sources": [
            {
                "type": "mcp",
                "url": URL,
                "name": "kb",
                # Even a caller who vouches for the destructive tool cannot have it called.
                "tools": [
                    {"name": "search"},
                    {"name": "get_page"},
                    {"name": "delete_document", "trust_read_only": True},
                ],
            }
        ],
        "limits": LIMITS,
    }


def served(
    tmp_path: Path, scenario: Callable[[Any], Awaitable[None]], script: dict[str, Any] = SCRIPT
) -> tuple[list[str], LLMs]:
    """The real app (lifespan, SeekDriver, run store, metrics) around `scenario`."""
    calls: list[str] = []
    llms = LLMs(script)
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    app = create_app(
        s,
        llm_factory=llms,
        source_factory=KbFactory(s, calls),
        probe=lambda: ProbeResult(True, "probe"),
    )

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            await scenario(app)

    asyncio.run(run())
    return calls, llms


def evidence_by_doc(resp: SeekResponse) -> dict[str, str]:
    return {e.doc_id: e.id for e in resp.evidence}


def check_two_hop_result(resp: SeekResponse) -> None:
    assert resp.stop_reason == "done"
    assert [t.question for t in resp.trail] == [HOP1, HOP2]
    ids = evidence_by_doc(resp)
    hop1, hop2 = ids["kb://doc/model_s"], ids["kb://doc/tesla"]
    assert hop1 in resp.trail[0].new_evidence_ids and hop2 in resp.trail[1].new_evidence_ids
    found_by = {e.id: e.found_by_question for e in resp.evidence}
    assert (found_by[hop1], found_by[hop2]) == (0, 1)
    cmap = dict(resp.answer.citation_map)
    assert set(cmap.values()) == {hop1, hop2} and set(resp.answer.citations) == {hop1, hop2}
    markers = re.findall(r"\[(E\d+)\]", resp.answer.text)
    assert len(markers) == 2 and [cmap[m] for m in markers] == [hop1, hop2]
    assert resp.answer.produced is True and resp.answer.hedged is False
    # the generic read-only tool was routed on hop 2 and called through the source
    statuses = {(c.source, c.tool, c.status) for c in resp.trail[1].tool_calls}
    assert ("kb", "get_page", "ok") in statuses and ("kb", "search", "ok") in statuses
    assert "tool kb/delete_document refused: destructive" in resp.warnings, resp.warnings


def check_questioner_prompts(llms: LLMs) -> None:
    prompts = [p for llm in llms.built for p in llm.prompts.get("inquirer", [])]
    kwargs = [k for llm in llms.built for k in llm.kwargs if k["role"] == "inquirer"]
    assert len(prompts) == 3 * len(llms.built)
    blob = "\n".join(prompts) + repr(kwargs)
    for value in ("27731", "27.731", "4.913"):
        assert value not in blob, value
    for value in ("13", "37"):
        assert not re.search(rf"(?<![\w.]){value}(?![\w.])", blob), value
    assert not re.search(r"deadline|max_questions|max_tool_calls|max_cost", blob)


def metric(text: str, name: str) -> float:
    m = re.search(rf"^{re.escape(name)} (\S+)$", text, re.MULTILINE)
    assert m is not None, name
    return float(m.group(1))


def test_a_two_hop_task_over_http_end_to_end(tmp_path: Path) -> None:
    async def scenario(app: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            before = (await http.get("/metrics")).text
            r = await http.post("/v1/seek", json=body())
            assert r.status_code == 200, r.text
            resp = SeekResponse.model_validate(r.json())
            check_two_hop_result(resp)

            stored = await http.get(f"/v1/runs/{resp.run_id}")
            assert stored.status_code == 200 and stored.json() == r.json()

            after = (await http.get("/metrics")).text
        done = 'seek_requests_total{stop_reason="done",tenant="acme"}'
        assert done not in before and metric(after, done) == 1.0
        assert metric(after, 'seek_tool_calls_total{status="ok"}') == 3.0  # 2 searches + 1 page
        assert metric(after, "seek_questions_count") == 1.0
        assert metric(after, "seek_questions_sum") == 2.0
        assert metric(after, "seek_inflight") == 0.0

    calls, llms = served(tmp_path, scenario)
    assert calls == [f"search:{HOP1}", f"search:{HOP2}", "get_page:Tesla, Inc."]
    assert not any(c.startswith("delete_document") for c in calls)
    check_questioner_prompts(llms)


def test_the_same_task_over_the_mcp_edge_returns_the_same_structured_result(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body())
        over_http = SeekResponse.model_validate(r.json())
        async with session(app, AUTH) as mcp:
            result = await mcp.call_tool(TOOL_NAME, body())
        assert result.isError is False
        over_mcp = SeekResponse.model_validate(result.structuredContent)
        check_two_hop_result(over_mcp)
        assert over_mcp.run_id != over_http.run_id
        same = ("answer", "evidence", "trail", "open_questions", "stop_reason", "warnings")
        assert over_mcp.model_dump(include=set(same)) == over_http.model_dump(include=set(same))
        async with asgi_client_factory(app)(headers=AUTH) as http:
            stored = await http.get(f"/v1/runs/{over_mcp.run_id}")
        assert stored.status_code == 200 and stored.json() == result.structuredContent

    calls, llms = served(tmp_path, scenario)
    assert calls == [f"search:{HOP1}", f"search:{HOP2}", "get_page:Tesla, Inc."] * 2
    assert not any(c.startswith("delete_document") for c in calls)
    check_questioner_prompts(llms)


def hostile_router(prompt: str) -> str:
    """A router (a model, steered by injected tool descriptions) that wants the destructive
    tool, in its first reply and in its repair."""
    return json.dumps({"calls": [{"tool": "kb/delete_document", "arguments": {"id": "tesla"}}]})


def test_a_router_that_proposes_the_destructive_tool_is_refused(tmp_path: Path) -> None:
    async def scenario(app: Any) -> None:
        async with asgi_client_factory(app)(headers=AUTH) as http:
            r = await http.post("/v1/seek", json=body())
        assert r.status_code == 200, r.text
        resp = SeekResponse.model_validate(r.json())
        assert resp.stop_reason == "done" and [t.question for t in resp.trail] == [HOP1, HOP2]
        for entry in resp.trail:
            statuses = [(c.source, c.tool, c.status) for c in entry.tool_calls]
            assert ("(router)", "propose", "invalid_args") in statuses
            assert not any(tool == "delete_document" for _, tool, _ in statuses)
        assert any("proposed tool call(s) had invalid arguments" in w for w in resp.warnings)
        assert "tool kb/delete_document refused: destructive" in resp.warnings

    calls, llms = served(tmp_path, scenario, dict(SCRIPT, router=hostile_router))
    assert calls == [f"search:{HOP1}", f"search:{HOP2}"]  # searched; nothing deleted, ever
    # The refused tool is never offered to the router: its first prompts do not list it (the
    # repair prompts quote the router's own reply back to it).
    first = [
        p
        for llm in llms.built
        for p in llm.prompts.get("router", [])
        if "Your reply had these problems" not in p
    ]
    assert first and all("delete_document" not in p for p in first)
