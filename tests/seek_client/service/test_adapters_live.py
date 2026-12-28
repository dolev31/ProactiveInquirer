"""Each adapter end to end: the framework's own entry point, over a real socket, against the
real service (`live`), run by `SEEK_CLIENT_PYTHON` with the INSTALLED client and the real
framework (_client_python). No model is called: the OpenAI Agents SDK's `Runner.run` is driven
by a scripted `Model` that asks for the tool once and then answers with its output.

Every text an agent gets must be the text the MCP agent listing gives for the same arguments
(run ids aside), and a refusal must be the listing's refusal.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from tests.seek_client.service._client_python import mcp_tool_text, require, run_python
from tests.seek_client.service.conftest import NEED, Live

AGENT = "format=citing&listing=agent"
BRIEF = "format=brief&rule=best&listing=agent"
REFUSED_ARGUMENTS = {"need": NEED, "sources": [{"type": "hosted", "collection": "wiki"}]}

PRELUDE = f"""
import asyncio, json, os
from pinq_seek_client import AsyncSeekClient, SeekClient
URL, KEY = os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]
NEED = {NEED!r}
REFUSED = {REFUSED_ARGUMENTS!r}
out = {{}}
"""

LANGCHAIN = """
from pinq_seek_client.adapters.langchain import seek_tool

with SeekClient(URL, KEY) as client:
    tool = seek_tool(client)
    call = {"name": tool.name, "args": {"need": NEED}, "id": "call_1", "type": "tool_call"}
    out["sync"] = tool.invoke(call).content              # a ToolMessage, as ToolNode gets it
    out["refused"] = tool.invoke(REFUSED)

async def native():
    async with AsyncSeekClient(URL, KEY) as aclient:
        tool = seek_tool(aclient, answer_format="brief", brief_rule="best")
        return await tool.ainvoke({"need": NEED})

out["brief"] = asyncio.run(native())
try:
    with SeekClient(URL, "wrong-key-" + "w" * 30) as bad:
        seek_tool(bad, raise_errors=True).invoke({"need": NEED})
except Exception as e:
    out["raised"] = type(e).__name__
print(json.dumps(out))
"""

OPENAI_AGENTS = """
from agents import Agent, Runner, UserError, set_tracing_disabled
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.tool_context import ToolContext
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText,
)
from pinq_seek_client.adapters.openai_agents import seek_tool

set_tracing_disabled(True)


class Scripted(Model):
    # asks for seek_information once, then answers with the tool's output, verbatim
    def __init__(self, arguments):
        self.arguments = arguments

    async def get_response(self, system_instructions, input, *args, **kwargs):
        done = [i for i in input if isinstance(i, dict) and i.get("type") == "function_call_output"]
        if not done:
            call = ResponseFunctionToolCall(
                type="function_call", call_id="call_1", name="seek_information",
                arguments=json.dumps(self.arguments), id="fc_1", status="completed",
            )
            return ModelResponse(output=[call], usage=Usage(), response_id=None)
        text = ResponseOutputText(type="output_text", text=done[-1]["output"], annotations=[])
        message = ResponseOutputMessage(
            type="message", id="msg_1", role="assistant", status="completed", content=[text],
        )
        return ModelResponse(output=[message], usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


async def run(tool, arguments):
    agent = Agent(name="researcher", tools=[tool], model=Scripted(arguments))
    return (await Runner.run(agent, NEED)).final_output


async def main():
    async with AsyncSeekClient(URL, KEY) as aclient:
        out["sync"] = await run(seek_tool(aclient), {"need": NEED})
        out["refused"] = await run(seek_tool(aclient), REFUSED)
        brief = seek_tool(aclient, answer_format="brief", brief_rule="best")
        args = json.dumps({"need": NEED})
        context = ToolContext(
            context=None, tool_name=brief.name, tool_call_id="call_2", tool_arguments=args
        )
        out["brief"] = await brief.on_invoke_tool(context, args)
    async with AsyncSeekClient(URL, "wrong-key-" + "w" * 30) as bad:
        try:
            await run(seek_tool(bad, raise_errors=True), {"need": NEED})
        except UserError as e:  # the Runner's wrapper; the SeekError is its cause
            out["raised"] = type(e.__cause__).__name__

asyncio.run(main())
print(json.dumps(out))
"""

LLAMAINDEX = """
from pinq_seek_client.adapters.llamaindex import seek_tool

with SeekClient(URL, KEY) as client:
    tool = seek_tool(client)
    out["sync"] = tool.call(need=NEED).content
    out["refused"] = tool.call(**REFUSED).content

async def native():
    async with AsyncSeekClient(URL, KEY) as aclient:
        tool = seek_tool(aclient, answer_format="brief", brief_rule="best")
        return (await tool.acall(need=NEED)).content

out["brief"] = asyncio.run(native())
try:
    with SeekClient(URL, "wrong-key-" + "w" * 30) as bad:
        seek_tool(bad, raise_errors=True).call(need=NEED)
except Exception as e:
    out["raised"] = type(e).__name__
print(json.dumps(out))
"""

SCRIPTS = {
    "langchain": (LANGCHAIN, ("langchain_core",)),
    "openai_agents": (OPENAI_AGENTS, ("agents",)),
    "llamaindex": (LLAMAINDEX, ("llama_index.core",)),
}


def same_text(ours: str, theirs: str) -> bool:
    run_id = re.compile(r"run_[0-9a-f]{32}")
    return bool(run_id.search(ours)) and run_id.sub("R", ours) == run_id.sub("R", theirs)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_adapter_end_to_end_gives_the_mcp_agent_listings_text(live: Live, name: str) -> None:
    script, modules = SCRIPTS[name]
    require(*modules)
    out: dict[str, Any] = json.loads(run_python(PRELUDE + script, live))
    citing, citing_error = mcp_tool_text(live, {"need": NEED}, AGENT)
    brief, brief_error = mcp_tool_text(live, {"need": NEED}, BRIEF)
    refused, refused_error = mcp_tool_text(live, REFUSED_ARGUMENTS, AGENT)
    assert not citing_error and not brief_error and refused_error
    assert "Martin Eberhard" in out["sync"] and same_text(out["sync"], citing)
    assert out["brief"].startswith("Seek result.") and same_text(out["brief"], brief)
    assert out["refused"] == refused
    assert out["raised"] == "AuthError"
