"""Builders for the "off is identical" goldens of the `evidence` format (retrieve-only), and
for the script that recorded them with the code from before the feature.

Everything here uses only APIs that existed before the feature (no `evidence` format, no `retrieval`
block, no `evidence_digest_chars`), so the same code built the golden values there and
rebuilds the values the tests compare here: "off is identical" is a byte comparison against
what the code before the feature produced, not against a belief about it. The pattern is
`tests/seek/_anticipate_base.py`, which pins the same surfaces before `also_needed`; this module
adds the end-to-end surfaces that file does not run: the wire (HTTP and MCP) through the real
app, the stored record read back through `GET /v1/runs/{id}`, the stream's final event, and
the metric families.

The goldens were recorded by running `record()` below with this repository's `src` first on the
path, before any file under `src/` was edited (`python -m tests.seek._evidence_base`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import httpx
from tests.seek._anticipate_base import canon, sha
from tests.seek.test_answer_format import session_at
from tests.seek.test_api import AUTH, body, cfg, until_ready, write_tenants
from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import HAPPY, FakeFactory, LLMs

from pinq_service.api import create_app
from pinq_service.driver import SeekDriver
from pinq_service.mcp_server import TOOL_NAME
from pinq_service.probe import ProbeResult
from pinq_service.runstore import FileRunStore
from pinq_service.settings import Settings

WALL_TIME = frozenset({"latency_ms_by_stage", "wall_ms", "ttft_ms", "rate_limit_stall_ms"})
RUN_ID = re.compile(r"run_[0-9a-f]{32}")


# Metric families added after the recordings (the dossier format's): not compared.
FAMILIES_SINCE = ("seek_dossier_",)


def scrub(o: Any) -> Any:
    """`o` without wall-clock fields (machine artifacts: recorded, never compared) and with
    its run id replaced by a fixed one (a run id is random)."""
    if isinstance(o, dict):
        return {k: scrub(v) for k, v in o.items() if k not in WALL_TIME}
    if isinstance(o, list | tuple):
        return [scrub(v) for v in o]
    if isinstance(o, str):
        return RUN_ID.sub("run_X", o)
    return o


class FrozenClockDriver:
    """The real SeekDriver with a frozen clock, so every latency is the fakes' own constant."""

    def __init__(self, settings: Settings, *, script: Any = HAPPY) -> None:
        self.inner = SeekDriver(
            settings, source_factory=FakeFactory(), llm_factory=LLMs(script), clock=lambda: 0.0
        )

    def execute(self, req: Any, *, tenant: Any, run_id: str, sink: Any) -> Any:
        return self.inner.execute(req, tenant=tenant, run_id=run_id, sink=sink)


def _serve(tmp: Path, settings_kw: dict[str, Any], script: Any, scenario: Any) -> Any:
    tmp.mkdir(parents=True, exist_ok=True)
    s = cfg(tmp, **settings_kw)
    write_tenants(s.tenants_file)
    app = create_app(
        s, driver=FrozenClockDriver(s, script=script), probe=lambda: ProbeResult(True, "probe")
    )
    out: dict[str, Any] = {}

    async def run() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            await scenario(app, s, out)

    asyncio.run(run())
    return out


def _stored(s: Settings, run_id: str) -> Any:
    return FileRunStore(s.runstore_dir).get("acme", run_id)


async def _wire(app: Any, s: Settings, out: dict[str, Any]) -> None:
    from pinq_service.mcp_server import summary
    from pinq_service.models import SeekResponse

    http_kw = dict(transport=httpx.ASGITransport(app=app), base_url="http://testserver")
    async with httpx.AsyncClient(headers=AUTH, timeout=30, **http_kw) as http:
        for name, want in (("http_unset", None), ("http_citing", {"format": "citing"})):
            payload = body() if want is None else body(want=want)
            r = await http.post("/v1/seek", json=payload)
            run_id = r.json()["run_id"]
            got = await http.get(f"/v1/runs/{run_id}")
            out[name] = {
                "response": sha(canon(scrub(r.json()))),
                "run_get": sha(canon(scrub(got.json()))),
                "record": sha(canon(scrub(_stored(s, run_id)))),
            }
        stream = await http.post("/v1/seek/stream", json=body())
        events = [
            json.loads(line[5:])
            for line in stream.text.splitlines()
            if line.startswith("data:") and '"run_id"' in line and '"answer"' in line
        ]
        out["http_stream_final"] = sha(canon(scrub(events[-1]))) if events else ""
    for name, path in (
        ("mcp_unset", "/mcp"),
        ("mcp_citing", "/mcp?format=citing"),
        ("mcp_brief", "/mcp?format=brief"),
        ("mcp_agent", "/mcp?listing=agent"),
    ):
        async with session_at(app, path) as mcp:
            (tool,) = (await mcp.list_tools()).tools
            if "agent" in path:  # the agent listing offers no sources: its listing only
                out[name] = {"tool": sha(canon(tool.model_dump(mode="json", exclude_none=True)))}
                continue
            result = await mcp.call_tool(TOOL_NAME, body())
        resp = SeekResponse.model_validate(result.structuredContent)
        out[name] = {
            "tool": sha(canon(tool.model_dump(mode="json", exclude_none=True))),
            "structured": sha(canon(scrub(result.structuredContent))),
            "text": sha(scrub(result.content[0].text)),  # type: ignore[union-attr]
            "summary_is_text": summary(resp) == result.content[0].text,  # type: ignore[union-attr]
            "record": sha(canon(scrub(_stored(s, resp.run_id)))),
        }
    async with httpx.AsyncClient(headers=AUTH, timeout=30, **http_kw) as http:
        families = [ln for ln in (await http.get("/metrics")).text.splitlines() if ln[:1] == "#"]
        out["metrics_families"] = sha(
            "\n".join(sorted(ln for ln in families if not ln.split()[2].startswith(FAMILIES_SINCE)))
        )


def wire_goldens(tmp: Path) -> dict[str, Any]:
    """What a citing server and a brief server return over HTTP and MCP, as hashes."""
    return {
        "citing_server": _serve(tmp / "citing", {}, HAPPY, _wire),
        "brief_server": _serve(
            tmp / "brief",
            {"answerer_mode": "brief"},
            dict(HAPPY, answerer=brief_reply("Martin Eberhard")),
            _wire,
        ),
    }


def record(tmp: Path) -> dict[str, Any]:
    from tests.seek._anticipate_base import record as base_record

    return {"anticipate_base": base_record(), "wire": wire_goldens(tmp)}


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(record(Path(d)), indent=1, sort_keys=True, ensure_ascii=False))
    _ = hashlib  # (kept for parity with the recorder's imports)
