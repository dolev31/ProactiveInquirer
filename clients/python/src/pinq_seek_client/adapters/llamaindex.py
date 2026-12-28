"""LlamaIndex: Seek as a `FunctionTool` (llama-index-core; `pinq-seek-client[llamaindex]`).

    from pinq_seek_client import SeekClient
    from pinq_seek_client.adapters.llamaindex import seek_tool

    tool = seek_tool(SeekClient(url, key))
    tool.call(need="Who founded Tesla?").content  # the MCP agent listing's text

`call` and `acall` both work: a sync client serves `acall` in a thread; pass `async_client=`
for a native one. The schema (`fn_schema`) is the agent listing's, as a pydantic model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pinq_seek_client.adapters import require
from pinq_seek_client.client import AsyncSeekClient, SeekClient
from pinq_seek_client.request import LimitsLike
from pinq_seek_client.tool import AGENT_INPUT_SCHEMA, SeekTool

if TYPE_CHECKING:  # pragma: no cover
    from llama_index.core.tools import FunctionTool


def _arguments_model() -> Any:
    """The agent listing's schema as the pydantic model LlamaIndex lists (`fn_schema`): its
    JSON schema is `AGENT_INPUT_SCHEMA`."""
    import pydantic  # llama-index-core's dependency

    need = AGENT_INPUT_SCHEMA["properties"]["need"]
    context = AGENT_INPUT_SCHEMA["properties"]["context"]
    return pydantic.create_model(
        AGENT_INPUT_SCHEMA["title"],
        __config__=pydantic.ConfigDict(extra="forbid"),
        need=(
            str,
            pydantic.Field(
                min_length=need["minLength"], max_length=need["maxLength"], title=need["title"]
            ),
        ),
        context=(
            str,
            pydantic.Field(
                context["default"], max_length=context["maxLength"], title=context["title"]
            ),
        ),
    )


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
    arguments). A failure is the tool's text (`{"error": {...}}`) unless `raise_errors`."""
    tools = require("llama_index.core.tools", "llamaindex", "llama-index-core")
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

    def seek_information(**arguments: Any) -> str:
        return core.run(arguments)

    async def aseek_information(**arguments: Any) -> str:
        return await core.arun(arguments)

    return tools.FunctionTool(
        fn=seek_information,
        async_fn=aseek_information,
        metadata=tools.ToolMetadata(
            name=core.name, description=core.description, fn_schema=_arguments_model()
        ),
    )
