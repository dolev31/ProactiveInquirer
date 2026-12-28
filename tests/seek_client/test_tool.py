"""The agent tool: `tool_spec`, `SeekTool` (the core every adapter wraps) and `mcp_config`.

Over a MockTransport. The descriptions, the schema and the refusal of arguments the agent
listing does not offer are checked against the service itself in
service/test_tool_drift.py; here they are checked for shape and behaviour.
"""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import httpx
import pytest
from pinq_seek_client import (
    AGENT_INPUT_SCHEMA,
    TOOL_NAME,
    AsyncSeekClient,
    AuthError,
    Limits,
    RetryPolicy,
    SeekClient,
    SeekTool,
    ValidationFailed,
    mcp_config,
    tool_description,
    tool_spec,
)
from tests.seek_client._helpers import BASE, KEY, Recorder, err, ok
from tests.seek_client._samples import BRIEF, CITING, TEXT

ANNOTATIONS = {
    "title": "Seek information",
    "readOnlyHint": True,
    "destructiveHint": False,
    "openWorldHint": True,
}
VARIANTS = [
    ("citing", None, "prompted"),
    ("citing", None, "trained"),
    ("brief", "strict", "prompted"),
    ("brief", "strict", "trained"),
    ("brief", "best", "prompted"),
    ("brief", "best", "trained"),
]


def refusal(*errors: tuple[str, str, str]) -> str:
    """The text the MCP agent listing returns for arguments it refuses (as the service
    renders a validation error: `json.dumps({"error": inner})`)."""
    inner = {
        "code": "validation",
        "message": "the request is invalid",
        "errors": [{"loc": [loc], "msg": msg, "type": typ} for loc, msg, typ in errors],
    }
    return json.dumps({"error": inner})


MISSING = ("need", "Field required", "missing")


def extra(name: str) -> tuple[str, str, str]:
    return (name, "Extra inputs are not permitted", "extra_forbidden")


def sync_tool(rec: Recorder, **kw: Any) -> SeekTool:
    retry = kw.pop("retry", None)
    client = SeekClient(BASE, KEY, transport=httpx.MockTransport(rec), retry=retry)
    return SeekTool(client, **kw)


# ----------------------------------------------------------------------------- tool_spec


def test_the_schema_offers_need_and_context_only() -> None:
    assert AGENT_INPUT_SCHEMA["properties"].keys() == {"need", "context"}
    assert AGENT_INPUT_SCHEMA["required"] == ["need"]
    assert AGENT_INPUT_SCHEMA["additionalProperties"] is False


@pytest.mark.parametrize(("answer_format", "rule", "questioner"), VARIANTS)
def test_each_spec_shape_carries_the_same_name_description_and_schema(
    answer_format: str, rule: str | None, questioner: str
) -> None:
    kw: dict[str, Any] = {
        "answer_format": answer_format,
        "brief_rule": rule,
        "questioner": questioner,
    }
    description = tool_description(**kw)
    assert tool_spec("openai", **kw) == {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": description,
            "parameters": AGENT_INPUT_SCHEMA,
        },
    }
    assert tool_spec("anthropic", **kw) == {
        "name": TOOL_NAME,
        "description": description,
        "input_schema": AGENT_INPUT_SCHEMA,
    }
    assert tool_spec("mcp", **kw) == {
        "name": TOOL_NAME,
        "title": "Seek information",
        "description": description,
        "inputSchema": AGENT_INPUT_SCHEMA,
        "annotations": ANNOTATIONS,
    }
    # every framework this package adapts takes a description of up to 1024 characters
    assert len(description) <= 1024
    assert len(tool_description(**kw, linked=True)) <= 1024


def test_the_description_names_the_questioner_the_format_and_the_rule() -> None:
    texts = {
        v: tool_description(answer_format=v[0], brief_rule=v[1], questioner=v[2]) for v in VARIANTS
    }
    assert len(set(texts.values())) == 6
    assert texts[("citing", None, "prompted")].startswith(
        "Gather evidence for an information need and answer it with citations. "
        "A prompted Questioner model asks"
    )
    assert "A trained Questioner asks" in texts[("citing", None, "trained")]
    assert (
        "When the sources do not support an answer there is none"
        in texts[("brief", "strict", "prompted")]
    )
    assert (
        "Seek gives the best answer the findings point to" in texts[("brief", "best", "prompted")]
    )
    # the defaults: the measured listing (citing, a prompted Questioner)
    assert tool_description() == texts[("citing", None, "prompted")]
    assert tool_spec() == tool_spec("openai")


def test_a_spec_is_a_fresh_copy_each_time() -> None:
    spec = tool_spec("openai")
    spec["function"]["parameters"]["properties"]["sources"] = {}
    assert "sources" not in tool_spec("openai")["function"]["parameters"]["properties"]
    assert "sources" not in AGENT_INPUT_SCHEMA["properties"]


@pytest.mark.parametrize(
    "kw",
    [
        {"format": "gemini"},
        {"answer_format": "research"},
        {"answer_format": "brief"},  # a brief tool states its rule: it must be named
        {"answer_format": "brief", "brief_rule": "lenient"},
        {"answer_format": "citing", "brief_rule": "best"},
        {"questioner": "human"},
    ],
)
def test_an_unknown_choice_is_refused(kw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        tool_spec(**kw)


# ----------------------------------------------------------------------------- SeekTool


def test_a_call_sends_need_context_and_the_format_and_returns_the_services_text() -> None:
    rec = Recorder(ok(CITING))
    tool = sync_tool(rec)
    text = tool.run({"need": "Who founded Tesla?", "context": "for a history essay"})
    assert text == TEXT["citing"]
    (body,) = rec.bodies()
    assert body.keys() == {"need", "context", "want", "idempotency_key"}
    assert body["need"] == "Who founded Tesla?" and body["context"] == "for a history essay"
    assert body["want"] == {"format": "citing"}


def test_a_brief_tool_sends_its_rule_and_renders_the_brief() -> None:
    rec = Recorder(ok(BRIEF))
    tool = sync_tool(rec, answer_format="brief", brief_rule="best")
    assert tool.run({"need": "n"}) == TEXT["brief"]
    assert rec.bodies()[0]["want"] == {"format": "brief", "brief_rule": "best"}
    assert tool.description == tool_description(answer_format="brief", brief_rule="best")


LINKED = {
    "status": "partial",
    "found": 2,
    "shown": 2,
    "note": "1 reference was not looked up: the deadline.",
    "links": [
        {
            "cue": "subject to the conditions in Travel Policy",
            "kind": "subject_to",
            "target": "Travel Policy",
            "source_evidence_id": "e-1",
            "source_doc_id": "d-1",
            "cue_span": "0:42",
            "resolved": True,
            "status": "found",
            "target_title": "Travel Policy",
            "target_evidence_id": "e-9",
            "quote": "Trips over EUR 500 need approval.",
        },
        {
            "cue": 'see Refund Rules"',
            "kind": "pointer",
            "target": 'Refund Rules"',
            "source_evidence_id": "e-1",
            "source_doc_id": "d-1",
            "cue_span": "50:67",
            "resolved": False,
            "status": "not_searched",
            "reason": "the deadline",
        },
    ],
}


def test_a_linked_tool_asks_for_linked_and_shows_it() -> None:
    rec = Recorder(ok({**CITING, "linked": LINKED}))
    tool = sync_tool(rec, linked=True)
    text = tool.run({"need": "n"})
    assert rec.bodies()[0]["want"] == {"format": "citing", "linked": "on"}
    assert text == TEXT["citing"] + (
        "\n\nLinked:\n"
        '- "subject to the conditions in Travel Policy" -> "Travel Policy": '
        '"Trips over EUR 500 need approval." [e-9]\n'
        '- "see Refund Rules\\"" -> "Refund Rules": not looked up: the deadline\n'
        "Note: 1 reference was not looked up: the deadline."
    )
    assert "It also returns linked:" in tool.description
    assert tool.spec("openai")["function"]["description"] == tool.description
    assert "linked=True" in repr(tool)


def test_a_tool_without_linked_neither_asks_for_it_nor_mentions_it() -> None:
    rec = Recorder(ok(CITING))
    tool = sync_tool(rec)
    tool.run({"need": "n"})
    assert "linked" not in rec.bodies()[0]["want"] and "linked" not in tool.description


def test_mcp_config_can_ask_for_linked() -> None:
    def url(**kw: Any) -> str:
        return mcp_config("https://s.example", **kw)["mcpServers"]["qd-seek"]["url"]

    assert url(linked=True) == "https://s.example/mcp?format=citing&listing=agent&linked=on"
    assert "linked" not in url()


def test_the_operators_limits_are_sent_and_the_agent_cannot_set_them() -> None:
    rec = Recorder(ok())
    tool = sync_tool(rec, limits=Limits(deadline_ms=30000, max_questions=4))
    tool.run({"need": "n"})
    assert rec.bodies()[0]["limits"] == {"deadline_ms": 30000, "max_questions": 4}


def test_arguments_may_be_a_json_string() -> None:
    rec = Recorder(ok())
    assert sync_tool(rec).run('{"need": "n", "context": "c"}') == TEXT["citing"]
    assert rec.bodies()[0]["context"] == "c"


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({}, refusal(MISSING)),
        ({"context": "c"}, refusal(MISSING)),
        ({"need": "n", "sources": []}, refusal(extra("sources"))),
        ({"zeta": 1, "need": "x", "alpha": 2}, refusal(extra("zeta"), extra("alpha"))),
        ({"sources": [], "limits": {}}, refusal(MISSING, extra("sources"), extra("limits"))),
        (
            {"need": "n", "want": {"format": "brief"}, "idempotency_key": "k"},
            refusal(extra("want"), extra("idempotency_key")),
        ),
    ],
)
def test_arguments_the_listing_does_not_offer_are_refused_without_a_request(
    arguments: dict[str, Any], expected: str
) -> None:
    rec = Recorder(ok())
    assert sync_tool(rec).run(arguments) == expected
    assert rec.requests == []


@pytest.mark.parametrize(
    ("arguments", "loc_type"),
    [("{not json", "json_invalid"), ("[1, 2]", "model_type"), ('"need"', "model_type")],
)
def test_arguments_that_are_not_a_json_object_are_refused(arguments: str, loc_type: str) -> None:
    rec = Recorder(ok())
    error = json.loads(sync_tool(rec).run(arguments))["error"]
    assert error["code"] == "validation" and rec.requests == []
    ((entry),) = error["errors"]
    assert entry["loc"] == [] and entry["type"] == loc_type


def test_values_are_the_servers_to_judge_and_its_refusal_is_the_text() -> None:
    answer = err(
        422,
        "validation",
        errors=[{"loc": ["need"], "msg": "Input should be a valid string", "type": "string_type"}],
    )
    rec = Recorder(answer)
    text = sync_tool(rec).run({"need": 5, "context": None})
    assert json.loads(text) == json.loads(answer.content)
    assert text == json.dumps(json.loads(answer.content))
    assert rec.bodies()[0]["need"] == 5 and rec.bodies()[0]["context"] is None


def test_a_failure_is_text_by_default_and_raised_on_request() -> None:
    rec = Recorder(err(401, "unauthorized"))
    assert json.loads(sync_tool(rec).run({"need": "n"})) == {
        "error": {"code": "unauthorized", "message": "unauthorized message"}
    }
    with pytest.raises(AuthError):
        sync_tool(Recorder(err(401, "unauthorized")), raise_errors=True).run({"need": "n"})
    with pytest.raises(ValidationFailed) as info:
        sync_tool(Recorder(ok()), raise_errors=True).run({"need": "n", "sources": []})
    assert info.value.errors == (
        {"loc": ["sources"], "msg": "Extra inputs are not permitted", "type": "extra_forbidden"},
    )
    assert info.value.status is None  # refused by the client: no HTTP status


def test_a_broken_connection_is_text_with_the_clients_code() -> None:
    rec = Recorder(httpx.ConnectError("refused"))
    tool = sync_tool(rec, retry=RetryPolicy(max_attempts=2))
    error = json.loads(tool.run({"need": "n"}))["error"]
    assert error["code"] == "transport_error" and len(rec.requests) == 2
    assert KEY not in json.dumps(error)


def test_the_async_call_uses_the_async_client() -> None:
    rec = Recorder(ok())

    async def main() -> str:
        async with AsyncSeekClient(BASE, KEY, transport=httpx.MockTransport(rec)) as c:
            return await SeekTool(c).arun({"need": "n"})

    assert asyncio.run(main()) == TEXT["citing"]
    assert rec.bodies()[0]["want"] == {"format": "citing"}


def test_a_sync_client_serves_async_calls_in_a_thread_and_both_clients_may_be_given() -> None:
    rec = Recorder(ok())
    tool = sync_tool(rec)
    assert asyncio.run(tool.arun({"need": "n"})) == TEXT["citing"]
    arec = Recorder(ok())

    async def main() -> str:
        async with AsyncSeekClient(BASE, KEY, transport=httpx.MockTransport(arec)) as c:
            both = SeekTool(tool.client, async_client=c)
            return await both.arun({"need": "n"})

    assert asyncio.run(main()) == TEXT["citing"]
    assert len(rec.requests) == 1 and len(arec.requests) == 1


def test_an_async_only_tool_refuses_a_sync_call_clearly() -> None:
    tool = SeekTool(AsyncSeekClient(BASE, KEY, transport=httpx.MockTransport(Recorder(ok()))))
    with pytest.raises(TypeError, match="AsyncSeekClient"):
        tool.run({"need": "n"})
    with pytest.raises(TypeError):
        SeekTool(None)  # type: ignore[arg-type]


def test_the_tool_exposes_its_spec_and_never_its_key() -> None:
    tool = sync_tool(Recorder(ok()), answer_format="brief", brief_rule="strict")
    assert tool.name == TOOL_NAME
    assert tool.parameters == AGENT_INPUT_SCHEMA and tool.parameters is not AGENT_INPUT_SCHEMA
    assert tool.spec("anthropic") == tool_spec(
        "anthropic", answer_format="brief", brief_rule="strict"
    )
    assert KEY not in repr(tool)


# ----------------------------------------------------------------------------- mcp_config


def test_mcp_config_names_the_key_variable_and_never_the_key() -> None:
    config = mcp_config("https://seek.example.com/")
    assert config == {
        "mcpServers": {
            "qd-seek": {
                "type": "http",
                "url": "https://seek.example.com/mcp?format=citing&listing=agent",
                "headers": {"Authorization": "Bearer ${SEEK_API_KEY}"},
                "timeout": 120000,
            }
        }
    }
    variable = "ACME_SEEK_KEY"  # a variable's name, not a key
    brief = mcp_config(
        "http://localhost:8080",
        api_key_env=variable,
        answer_format="brief",
        brief_rule="best",
        name="seek",
    )
    entry = brief["mcpServers"]["seek"]
    assert entry["url"] == "http://localhost:8080/mcp?format=brief&rule=best&listing=agent"
    assert entry["headers"] == {"Authorization": "Bearer ${ACME_SEEK_KEY}"}
    # the full listing (six arguments, for a developer's client), on request
    full = mcp_config("https://seek.example.com", agent_listing=False)
    assert full["mcpServers"]["qd-seek"]["url"] == "https://seek.example.com/mcp?format=citing"


@pytest.mark.parametrize("env", [KEY, "sk-live-abc", "", "1KEY", "A B", "${X}"])
def test_mcp_config_refuses_anything_but_a_variable_name(env: str) -> None:
    with pytest.raises(ValueError) as info:
        mcp_config("https://seek.example.com", api_key_env=env)
    assert env == "" or env not in str(info.value)


def test_mcp_config_is_a_fresh_document() -> None:
    a = mcp_config("https://seek.example.com")
    b = copy.deepcopy(a)
    a["mcpServers"]["qd-seek"]["headers"]["X"] = "y"
    assert mcp_config("https://seek.example.com") == b
