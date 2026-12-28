"""Builders shared by the `also_needed` golden tests and by the script that recorded their
goldens with the code from before `also_needed` existed.

Everything here uses only APIs that existed then, so the same code built the golden
values there and rebuilds the values the tests compare here: "off is identical" is then a
byte comparison against what the base code produced, not against a belief about it.

The goldens were recorded by running this module's `record()` with the earlier code's
`src` first on the path and this repository's root second (for `tests.seek`, whose helpers
`test_driver` and `test_brief_driver` are unchanged since then).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from tests.seek.test_brief_driver import brief_reply
from tests.seek.test_driver import HAPPY, FakeFactory, LLMs, SimpleTenant

from pinq_service.driver import SeekDriver
from pinq_service.models import (
    AnswerOut,
    EvidenceOut,
    SeekRequest,
    SeekResponse,
    ToolCallOut,
    TrailOut,
    UsageOut,
)
from pinq_service.settings import Settings

TENANT = SimpleTenant(id="acme")
NEED = "Who founded the company that makes the Model S?"
HOSTED = {"type": "hosted", "collection": "wiki"}

# Settings fields whose values are paths resolved against the working directory at load:
# they differ between two checkouts, so they are left out of the defaults golden.
PATH_FIELDS = frozenset({"runstore_dir", "collections_dir", "tenants_file", "price_table"})


def canon(o: Any) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


# ----------------------------------------------------------------------------- request


def request_bodies() -> dict[str, dict[str, Any]]:
    return {
        "minimal": {"need": NEED},
        "full": {
            "need": NEED,
            "context": "The caller knows Tesla makes it.",
            "want": {
                "answer_style": "list",
                "max_words": 77,
                "include_evidence": False,
                "format": "brief",
                "brief_rule": "best",
            },
            "sources": [HOSTED],
            "limits": {"max_questions": 3, "max_tool_calls": 4, "deadline_ms": 30000},
            "idempotency_key": "golden-1",
        },
    }


def request_dumps() -> dict[str, dict[str, str]]:
    out = {}
    for name, body in request_bodies().items():
        r = SeekRequest.model_validate(body)
        out[name] = {"python": canon(r.model_dump(mode="json")), "json": r.model_dump_json()}
    return out


def request_schema_sha() -> str:
    return sha(canon(SeekRequest.model_json_schema()))


# ---------------------------------------------------------------------------- response


def constructed_response() -> SeekResponse:
    return SeekResponse(
        run_id="run-golden",
        answer=AnswerOut(
            text="Tesla was founded by Eberhard [E1].",
            citations=("u1",),
            hedged=False,
            citation_map=(("E1", "u1"),),
            produced=True,
        ),
        evidence=(
            EvidenceOut(
                id="u1",
                source="hosted:wiki",
                doc_id="d1",
                title="Tesla",
                uri="https://d/1",
                text="Tesla was founded by Martin Eberhard.",
                found_by_question=0,
            ),
        ),
        trail=(
            TrailOut(
                index=0,
                question="Who founded Tesla?",
                tool_calls=(ToolCallOut(source="hosted:wiki", tool="search", status="ok"),),
                new_evidence_ids=("u1",),
            ),
        ),
        open_questions=(),
        stop_reason="done",
        usage=UsageOut(
            questions=1,
            tool_calls=1,
            tokens_by_role={"questioner": 13},
            cost_usd=0.001,
            latency_ms_by_stage={"total": 5},
            models={"questioner": "q"},
        ),
        warnings=("w",),
    )


# ------------------------------------------------------------------------------ driver


def off_run(mode: str = "citing") -> Any:
    """One run of the real SeekDriver with fake models and sources, the clock frozen at 0
    (every latency is the fakes' own constant), on a server of answer format `mode`."""
    if mode == "citing":
        script: Any = HAPPY
        cfg = Settings()
    else:
        script = dict(HAPPY, answerer=brief_reply("Martin Eberhard"))
        cfg = Settings(answerer_mode="brief")
    d = SeekDriver(cfg, source_factory=FakeFactory(), llm_factory=LLMs(script), clock=lambda: 0.0)
    body = {"need": NEED, "context": "The caller knows Tesla makes it.", "sources": [HOSTED]}
    return d.execute(SeekRequest.model_validate(body), tenant=TENANT, run_id="run-1")


def off_run_golden(mode: str) -> dict[str, str]:
    """What the goldens pin of one `off_run`: the response JSON, the stored record, and the
    MCP text."""
    from pinq_service.mcp_server import summary

    out = off_run(mode)
    return {
        "response_sha": sha(canon(out.response.model_dump(mode="json"))),
        "response_json_sha": sha(out.response.model_dump_json()),
        "record_sha": sha(canon(out.persistence_record())),
        "summary": summary(out.response),
    }


# ------------------------------------------------------------------------ MCP surfaces


FP_ARGS = {"need": NEED, "sources": [HOSTED], "idempotency_key": "golden-fp"}
FP_CASES = {
    "unset": (None, None),
    "citing": ("citing", None),
    "brief": ("brief", None),
    "brief_best": ("brief", "best"),
}
SERVERS: dict[str, dict[str, Any]] = {"citing": {}, "brief": {"answerer_mode": "brief"}}


def fingerprint_bodies() -> dict[str, str]:
    """sha256 of the bytes the MCP call path fingerprints, per connection (full and agent
    listing)."""
    from pinq_service.mcp_server import fingerprint_body, with_format

    out = {}
    for name, (fmt, rule) in FP_CASES.items():
        effective = with_format(dict(FP_ARGS), fmt, rule)
        out[f"{name}/full"] = sha(fingerprint_body(effective, None))
        agent = with_format({"need": NEED}, fmt, rule)
        out[f"{name}/agent"] = sha(fingerprint_body(agent, "agent"))
    return out


def tool_choices(server: str) -> list[tuple[str | None, str | None, str | None]]:
    rules = (None, "strict", "best")
    out = []
    for fmt in (None, "citing", "brief"):
        for rule in rules:
            if rule is not None and (fmt or SERVERS[server].get("answerer_mode", "citing")) != (
                "brief"
            ):
                continue
            for listing in (None, "agent"):
                out.append((fmt, rule, listing))
    return out


def tool_shas() -> dict[str, dict[str, str]]:
    """Per server and connection choice: sha256 of the tool JSON, the description and the
    input and output schemas."""
    from pinq_service.mcp_server import tool_definition

    out = {}
    for server, kw in SERVERS.items():
        for choice in tool_choices(server):
            t = tool_definition(Settings(**kw), *choice)
            out[f"{server}/{choice}"] = {
                "tool": sha(canon(t.model_dump(mode="json", exclude_none=True))),
                "description": sha(t.description or ""),
                "input": sha(canon(t.inputSchema)),
                "output": sha(canon(t.outputSchema)),
            }
    return out


# ----------------------------------------------------------------------------- settings


def settings_defaults() -> dict[str, Any]:
    """Every Settings field's default at this commit, the path fields left out."""
    dumped = Settings().model_dump(mode="json")
    return {k: v for k, v in dumped.items() if k not in PATH_FIELDS}


def llm_tables() -> dict[str, Any]:
    from pinq_service.llm import reasoning_efforts, routes

    s = Settings()
    return {"reasoning_efforts": reasoning_efforts(s), "routes": routes(s)}


def record() -> dict[str, Any]:
    import pinq_service

    return {
        "pinq_service": pinq_service.__file__,
        "request_dumps": request_dumps(),
        "request_schema_sha": request_schema_sha(),
        "response": {
            "python": canon(constructed_response().model_dump(mode="json")),
            "json": constructed_response().model_dump_json(),
        },
        "off_runs": {m: off_run_golden(m) for m in ("citing", "brief")},
        "fingerprints": fingerprint_bodies(),
        "tools": tool_shas(),
        "settings_defaults": settings_defaults(),
        "llm": llm_tables(),
    }


if __name__ == "__main__":
    print(json.dumps(record(), indent=1, sort_keys=True, ensure_ascii=False))
