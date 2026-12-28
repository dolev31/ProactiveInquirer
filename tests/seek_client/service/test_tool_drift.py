"""The client's tool against the service's MCP agent listing: the same name, title,
description, schema and annotations for every answer format, rule and Questioner, and the
same refusal text for arguments the listing does not offer.

The live listing (`tools/list` over `/mcp?...&listing=agent` of the running app) is compared
in test_integration.py; here the service's own functions are.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pinq_seek_client import tool as client_tool
from pinq_seek_client import tool_spec
from tests.seek_client.test_tool import VARIANTS

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import mcp_server
from pinq_service.api.errors import error_object
from pinq_service.settings import Settings


def service_tool(
    answer_format: str, rule: str | None, questioner: str, linked: str | None = None
) -> dict[str, Any]:
    if questioner == "prompted":
        settings = Settings(profile="gateway")
    else:
        settings = Settings(questioner_model="q", self_hosted_models=("q",))
    assert settings.questioner_on_gateway is (questioner == "prompted")
    return mcp_server.tool_definition(
        settings, answer_format, rule, "agent", linked=linked
    ).model_dump(mode="json", exclude_none=True)


@pytest.mark.parametrize(("answer_format", "rule", "questioner"), VARIANTS)
def test_the_mcp_spec_is_the_services_agent_listing_less_its_output_schema(
    answer_format: str, rule: str | None, questioner: str
) -> None:
    listed = service_tool(answer_format, rule, questioner)
    assert listed.pop("outputSchema")  # the structured result: not an agent's input
    ours = tool_spec("mcp", answer_format=answer_format, brief_rule=rule, questioner=questioner)
    assert ours == listed


@pytest.mark.parametrize("linked", ["on", "off"])
@pytest.mark.parametrize(
    ("answer_format", "rule", "questioner"), [*VARIANTS, ("evidence", None, "prompted")]
)
def test_a_linked_tool_is_the_listing_of_a_linked_connection(
    answer_format: str, rule: str | None, questioner: str, linked: str
) -> None:
    listed = service_tool(answer_format, rule, questioner, linked)
    del listed["outputSchema"]
    ours = tool_spec(
        "mcp",
        answer_format=answer_format,
        brief_rule=rule,
        questioner=questioner,
        linked=linked == "on",
    )
    assert ours == listed


def test_the_server_default_settings_list_a_prompted_questioner() -> None:
    """`Settings()` (no profile) lists "A prompted Questioner model": the default."""
    listed = mcp_server.tool_definition(Settings(), "citing", None, "agent")
    assert listed.description == client_tool.tool_description()


def test_the_constants_are_the_services() -> None:
    assert client_tool.TOOL_NAME == mcp_server.TOOL_NAME
    assert client_tool.AGENT_ARGUMENTS == mcp_server.AGENT_ARGUMENTS
    assert client_tool.AGENT_INPUT_SCHEMA == mcp_server.agent_input_schema()
    assert json.dumps(client_tool.AGENT_INPUT_SCHEMA) == json.dumps(
        mcp_server.agent_input_schema()
    )  # the key order too: a listing is handed to models as bytes
    assert client_tool.BRIEF_RULE_SENTENCES == mcp_server.BRIEF_RULE_SENTENCES
    assert client_tool.LINKED_SENTENCE == mcp_server.LINKED_SENTENCE
    assert set(client_tool.ANSWER_FORMATS) == set(mcp_server.REQUEST_FORMATS)  # + evidence
    assert set(client_tool.BRIEF_RULES) == set(mcp_server.BRIEF_RULES)


ARGUMENTS: list[Any] = [
    {},
    {"context": "c"},
    {"need": "n", "sources": []},
    {"zeta": 1, "need": "x", "alpha": 2},
    {"sources": [], "limits": {}},
    {"need": "n", "want": {"format": "brief"}, "idempotency_key": "k"},
    {"need": "n", "listing": "agent"},
]


@pytest.mark.parametrize("arguments", ARGUMENTS)
def test_a_refused_argument_reads_as_the_agent_listing_refuses_it(arguments: Any) -> None:
    try:
        mcp_server.agent_arguments(arguments)
    except Exception as e:
        expected = json.dumps({"error": error_object(e)[1]})
    else:
        raise AssertionError("the service accepted it")
    with pytest.raises(Exception) as info:
        client_tool._arguments(arguments)
    assert info.value.tool_text() == expected
