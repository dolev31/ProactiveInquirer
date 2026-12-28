"""OpenAI Agents SDK: Seek as a `FunctionTool` (openai-agents;
`pinq-seek-client[openai-agents]`).

    from agents import Agent
    from pinq_seek_client import AsyncSeekClient
    from pinq_seek_client.adapters.openai_agents import seek_tool

    agent = Agent(name="researcher", tools=[seek_tool(AsyncSeekClient(url, key))])

The SDK calls a tool with the model's arguments as JSON text; `SeekTool` reads it. The
schema is not strict (`context` is optional, as on the agent listing).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pinq_seek_client.adapters import require
from pinq_seek_client.client import AsyncSeekClient, SeekClient
from pinq_seek_client.request import LimitsLike
from pinq_seek_client.tool import SeekTool

if TYPE_CHECKING:  # pragma: no cover
    from agents import FunctionTool


def seek_tool(
    client: SeekClient | AsyncSeekClient,
    *,
    async_client: AsyncSeekClient | None = None,
    answer_format: str = "citing",
    brief_rule: str | None = None,
    questioner: str = "prompted",
    linked: bool = False,
    limits: LimitsLike | None = None,
    raise_errors: bool = False,
) -> FunctionTool:
    """A FunctionTool named `seek_information` over `client` (`SeekTool` for the
    arguments). A failure is the tool's text (`{"error": {...}}`) unless `raise_errors`. A
    sync client is called in a thread: the SDK's tools are awaited."""
    agents = require("agents", "openai-agents", "openai-agents")
    core = SeekTool(
        client,
        async_client=async_client,
        answer_format=answer_format,
        brief_rule=brief_rule,
        questioner=questioner,
        linked=linked,
        limits=limits,
        raise_errors=raise_errors,
    )

    async def on_invoke_tool(ctx: Any, arguments: str) -> str:
        return await core.arun(arguments)

    return agents.FunctionTool(
        name=core.name,
        description=core.description,
        params_json_schema=core.parameters,
        on_invoke_tool=on_invoke_tool,
        strict_json_schema=False,
    )
