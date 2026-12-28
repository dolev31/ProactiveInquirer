"""Builders shared by the `linked` "off is identical" goldens and by the script that recorded
them with the code from BEFORE this feature.

Everything here uses only APIs that existed then (the `linked` surface is looked up lazily,
never at import), so the same code built the golden values there and rebuilds the values the
tests compare here: "off is identical" is a byte comparison against what the commit before
produced, not against a belief about it. The helpers of `tests/seek/_anticipate_base.py` cover
the driver's response and record, the listings, the fingerprints and the settings; this module
adds what only the wire shows: the bytes an MCP client and an HTTP client receive, and the
record the run store keeps, from a driver whose clock is frozen.

Recorded with the earlier code's `src` first on the path:
`PYTHONPATH=<checkout>/src:<checkout> python -m tests.seek._linked_base`.
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from tests.seek._anticipate_base import (
    NEED,
    canon,
    constructed_response,
    off_run_golden,
    request_schema_sha,
    settings_defaults,
    sha,
    tool_shas,
)

from pinq_service.models import SeekResponse, UsageOut

RUN = re.compile(r"run_[0-9a-f]{32}")


def mask(text: str) -> str:
    """A run id (random per run) as RUN."""
    return RUN.sub("RUN", text)


def schema_shas() -> dict[str, str]:
    return {
        "response_serialization": sha(canon(SeekResponse.model_json_schema(mode="serialization"))),
        "response_validation": sha(canon(SeekResponse.model_json_schema())),
        "usage_validation": sha(canon(UsageOut.model_json_schema())),
    }


def wire(tmp_path: Any, *, mcp_path: str = "/mcp", extra: dict[str, Any] | None = None) -> dict:
    """One run through the real app on each transport, the driver's clock frozen at 0: what an
    MCP client receives (the structured content, the text, the listed tool), what an HTTP client
    receives, and the record the run store keeps. Run ids are masked."""
    from tests.seek.test_answer_format import session_at
    from tests.seek.test_api import AUTH, ScriptedDriver, body, cfg, until_ready, write_tenants
    from tests.seek.test_driver import HAPPY, FakeFactory, LLMs
    from tests.seek.test_mcp_server import asgi_client_factory

    from pinq_service.api import create_app
    from pinq_service.driver import SeekDriver
    from pinq_service.probe import ProbeResult
    from pinq_service.runstore import FileRunStore
    from pinq_service.settings import Settings

    class Frozen(ScriptedDriver):
        def __init__(self, settings: Settings) -> None:
            super().__init__(settings)
            self.inner = SeekDriver(
                settings,
                source_factory=FakeFactory(),
                llm_factory=LLMs(HAPPY),
                clock=lambda: 0.0,
            )

    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=Frozen(s), probe=lambda: ProbeResult(True, "probe"))
    out: dict[str, Any] = {}

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            await until_ready(app)
            async with session_at(app, mcp_path) as mcp:
                (tool,) = (await mcp.list_tools()).tools
                result = await mcp.call_tool("seek_information", body(**(extra or {})))
            structured = result.structuredContent or {}
            out["tool"] = sha(canon(tool.model_dump(mode="json", exclude_none=True)))
            out["mcp_structured"] = sha(mask(canon(structured)))
            out["mcp_text"] = mask(result.content[0].text)  # type: ignore[union-attr]
            run_id = structured["run_id"]
            record = FileRunStore(s.runstore_dir).get("acme", run_id)
            out["stored_keys"] = sorted(record or {})
            out["stored_response"] = sha(mask(canon((record or {}).get("response"))))
            out["stored_record"] = sha(mask(canon(record)))
            async with asgi_client_factory(app)(headers=AUTH) as http:
                r = await http.post("/v1/seek", json=body(**(extra or {})))
            out["http_status"] = r.status_code
            out["http_json"] = sha(mask(canon(r.json())))

    asyncio.run(scenario())
    return out


def record(tmp_path: Any) -> dict[str, Any]:
    import pinq_service

    return {
        "pinq_service": pinq_service.__file__,
        "request_schema_sha": request_schema_sha(),
        "response": {
            "python": canon(constructed_response().model_dump(mode="json")),
            "json": constructed_response().model_dump_json(),
        },
        "schemas": schema_shas(),
        "off_runs": {m: off_run_golden(m) for m in ("citing", "brief")},
        "tools_sha": sha(canon(tool_shas())),
        "settings_defaults_sha": sha(canon(settings_defaults())),
        "wire": wire(tmp_path),
        "need": NEED,
    }


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as d:
        print(json.dumps(record(Path(d)), indent=1, sort_keys=True, ensure_ascii=False))
