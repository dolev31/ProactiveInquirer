"""The framework adapters (LangChain, OpenAI Agents SDK, LlamaIndex) over a MockTransport.

Each framework's tests skip, naming the extra, when the framework is not importable (the
repository's environment has none of them; the release check installs all three: see
docs/SEEK_CLIENT.md). Each tool is called through the framework's own entry point (what its
agents call): LangChain `invoke`/`ainvoke` with a tool call, the Agents SDK's
`on_invoke_tool` with the model's JSON arguments, LlamaIndex `call`/`acall`.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
from typing import Any

import httpx
import pytest
from pinq_seek_client import (
    AGENT_INPUT_SCHEMA,
    TOOL_NAME,
    AsyncSeekClient,
    AuthError,
    SeekClient,
    tool_description,
    tool_spec,
)
from tests.seek_client._helpers import BASE, KEY, Recorder, err, ok
from tests.seek_client._samples import BRIEF, TEXT

ADAPTERS = {
    # adapter module: (framework module, the extra)
    "langchain": ("langchain_core", "langchain"),
    "openai_agents": ("agents", "openai-agents"),
    "llamaindex": ("llama_index.core", "llamaindex"),
}
EXTRA_REFUSED = json.dumps(
    {
        "error": {
            "code": "validation",
            "message": "the request is invalid",
            "errors": [
                {
                    "loc": ["sources"],
                    "msg": "Extra inputs are not permitted",
                    "type": "extra_forbidden",
                }
            ],
        }
    }
)
UNAUTHORIZED = json.dumps({"error": {"code": "unauthorized", "message": "unauthorized message"}})


def framework(name: str) -> Any:
    module, extra = ADAPTERS[name]
    pytest.importorskip(module, reason=f"{module} is not installed (pinq-seek-client[{extra}])")
    return importlib.import_module(f"pinq_seek_client.adapters.{name}")


def client(*answers: Any) -> tuple[SeekClient, Recorder]:
    rec = Recorder(*answers)
    return SeekClient(BASE, KEY, transport=httpx.MockTransport(rec)), rec


def async_client(*answers: Any) -> tuple[AsyncSeekClient, Recorder]:
    rec = Recorder(*answers)
    return AsyncSeekClient(BASE, KEY, transport=httpx.MockTransport(rec)), rec


# ----------------------------------------------------------------------------- every adapter


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_a_missing_framework_is_an_import_error_naming_the_extra(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module, extra = ADAPTERS[name]
    adapter = importlib.import_module(f"pinq_seek_client.adapters.{name}")  # imports no framework
    for loaded in [m for m in sys.modules if m == module or m.startswith(module + ".")]:
        monkeypatch.delitem(sys.modules, loaded)
    monkeypatch.setitem(sys.modules, module, None)  # `import module` raises ImportError
    with pytest.raises(ImportError, match=rf"pip install 'pinq-seek-client\[{extra}\]'"):
        adapter.seek_tool(client(ok())[0])


def test_importing_the_adapters_imports_no_framework() -> None:
    import subprocess

    code = (
        "import sys\n"
        "import pinq_seek_client.adapters.langchain, pinq_seek_client.adapters.openai_agents,"
        " pinq_seek_client.adapters.llamaindex\n"
        "loaded = [m for m in ('langchain_core', 'agents', 'llama_index') if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    import os
    from pathlib import Path

    import pinq_seek_client

    where = str(Path(pinq_seek_client.__file__).parents[1])  # the package as this run sees it
    env = dict(os.environ, PYTHONPATH=where)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr


@pytest.mark.parametrize("name", ADAPTERS)
def test_every_adapter_passes_linked_on(name: str) -> None:
    adapter = framework(name)
    c, rec = client(ok())
    tool = adapter.seek_tool(c, linked=True)
    described = tool.metadata.description if name == "llamaindex" else tool.description
    assert described == tool_description(linked=True)
    if name == "langchain":
        tool.invoke({"need": "n"})
    elif name == "llamaindex":
        tool.call(need="n")
    else:
        asyncio.run(tool.on_invoke_tool(tool_context('{"need": "n"}'), '{"need": "n"}'))
    assert rec.bodies()[0]["want"] == {"format": "citing", "linked": "on"}


# ----------------------------------------------------------------------------- LangChain


def test_langchain_structured_tool() -> None:
    adapter = framework("langchain")
    from langchain_core.messages import ToolMessage
    from langchain_core.utils.function_calling import convert_to_openai_tool

    c, rec = client(ok())
    tool = adapter.seek_tool(c)
    assert tool.name == TOOL_NAME and tool.description == tool_description()
    assert tool.args == AGENT_INPUT_SCHEMA["properties"]
    # what a model is given: the OpenAI spec, less the "title" keys LangChain drops
    expected = tool_spec("openai")
    for prop in expected["function"]["parameters"]["properties"].values():
        del prop["title"]
    del expected["function"]["parameters"]["title"]
    assert convert_to_openai_tool(tool) == expected
    assert tool.invoke({"need": "n", "context": "c"}) == TEXT["citing"]
    call = {"name": TOOL_NAME, "args": {"need": "n"}, "id": "call_1", "type": "tool_call"}
    message = tool.invoke(call)
    assert isinstance(message, ToolMessage)
    assert message.content == TEXT["citing"] and message.tool_call_id == "call_1"
    assert asyncio.run(tool.ainvoke({"need": "n"})) == TEXT["citing"]  # in a thread
    assert tool.invoke({"need": "n", "sources": []}) == EXTRA_REFUSED
    assert len(rec.requests) == 3
    assert rec.bodies()[0] == {
        "need": "n",
        "context": "c",
        "want": {"format": "citing"},
        "idempotency_key": rec.bodies()[0]["idempotency_key"],
    }


def test_langchain_errors_async_client_and_brief() -> None:
    adapter = framework("langchain")
    c, _ = client(err(401, "unauthorized"))
    assert adapter.seek_tool(c).invoke({"need": "n"}) == UNAUTHORIZED
    with pytest.raises(AuthError):
        adapter.seek_tool(c, raise_errors=True).invoke({"need": "n"})
    ac, arec = async_client(ok(BRIEF))
    tool = adapter.seek_tool(ac, answer_format="brief", brief_rule="best")
    assert tool.description == tool_description(answer_format="brief", brief_rule="best")
    assert asyncio.run(tool.ainvoke({"need": "n"})) == TEXT["brief"]
    assert arec.bodies()[0]["want"] == {"format": "brief", "brief_rule": "best"}
    with pytest.raises(TypeError, match="AsyncSeekClient"):
        tool.invoke({"need": "n"})


# ----------------------------------------------------------------------------- Agents SDK


def tool_context(arguments: str) -> Any:
    from agents.tool_context import ToolContext

    return ToolContext(
        context=None, tool_name=TOOL_NAME, tool_call_id="call_1", tool_arguments=arguments
    )


def test_openai_agents_function_tool() -> None:
    adapter = framework("openai_agents")
    from agents import FunctionTool

    c, rec = client(ok())
    tool = adapter.seek_tool(c)
    assert isinstance(tool, FunctionTool)
    assert tool.name == TOOL_NAME and tool.description == tool_description()
    assert tool.params_json_schema == AGENT_INPUT_SCHEMA and tool.strict_json_schema is False

    def invoke(arguments: str) -> str:
        return asyncio.run(tool.on_invoke_tool(tool_context(arguments), arguments))

    assert invoke('{"need": "n", "context": "c"}') == TEXT["citing"]  # a sync client, in a thread
    assert invoke('{"need": "n", "sources": []}') == EXTRA_REFUSED
    assert json.loads(invoke("{not json"))["error"]["errors"][0]["type"] == "json_invalid"
    assert len(rec.requests) == 1 and rec.bodies()[0]["context"] == "c"


def test_openai_agents_errors_and_async_client() -> None:
    adapter = framework("openai_agents")
    c, _ = client(err(401, "unauthorized"))
    args = '{"need": "n"}'
    assert (
        asyncio.run(adapter.seek_tool(c).on_invoke_tool(tool_context(args), args)) == UNAUTHORIZED
    )
    with pytest.raises(AuthError):
        raising = adapter.seek_tool(c, raise_errors=True)
        asyncio.run(raising.on_invoke_tool(tool_context(args), args))

    ac, arec = async_client(ok(BRIEF))
    tool = adapter.seek_tool(ac, answer_format="brief", brief_rule="strict")
    assert tool.description == tool_description(answer_format="brief", brief_rule="strict")

    async def main() -> str:
        async with ac:
            return await tool.on_invoke_tool(tool_context(args), args)

    assert asyncio.run(main()) == TEXT["brief"]
    assert arec.bodies()[0]["want"] == {"format": "brief", "brief_rule": "strict"}


# ----------------------------------------------------------------------------- LlamaIndex


def test_llamaindex_function_tool() -> None:
    adapter = framework("llamaindex")
    from llama_index.core.tools import FunctionTool

    c, rec = client(ok())
    tool = adapter.seek_tool(c)
    assert isinstance(tool, FunctionTool)
    assert tool.metadata.name == TOOL_NAME and tool.metadata.description == tool_description()
    assert tool.metadata.fn_schema.model_json_schema() == AGENT_INPUT_SCHEMA
    listed = tool.metadata.to_openai_tool()
    assert listed["function"]["parameters"]["properties"] == AGENT_INPUT_SCHEMA["properties"]
    assert listed["function"]["parameters"]["required"] == ["need"]
    out = tool.call(need="n", context="c")
    assert out.content == TEXT["citing"] and out.tool_name == TOOL_NAME
    assert asyncio.run(tool.acall(need="n")).content == TEXT["citing"]  # in a thread
    assert tool.call(need="n", sources=[]).content == EXTRA_REFUSED
    assert len(rec.requests) == 2


def test_llamaindex_errors_and_async_client() -> None:
    adapter = framework("llamaindex")
    c, _ = client(err(401, "unauthorized"))
    assert adapter.seek_tool(c).call(need="n").content == UNAUTHORIZED
    with pytest.raises(AuthError):
        adapter.seek_tool(c, raise_errors=True).call(need="n")
    ac, arec = async_client(ok(BRIEF))
    tool = adapter.seek_tool(ac, answer_format="brief", brief_rule="best")
    assert tool.metadata.description == tool_description(answer_format="brief", brief_rule="best")
    assert asyncio.run(tool.acall(need="n")).content == TEXT["brief"]
    assert arec.bodies()[0]["want"] == {"format": "brief", "brief_rule": "best"}
    with pytest.raises(TypeError, match="AsyncSeekClient"):
        tool.call(need="n")
