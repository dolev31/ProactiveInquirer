"""LangChain: Seek as a `StructuredTool` (langchain-core; `pinq-seek-client[langchain]`).

    from pinq_seek_client import SeekClient
    from pinq_seek_client.adapters.langchain import seek_tool

    tool = seek_tool(SeekClient(url, key))
    tool.invoke({"need": "Who founded Tesla?"})  # the MCP agent listing's text

`invoke` and `ainvoke` both work: a sync client serves `ainvoke` in a thread; pass
`async_client=` for a native one. The arguments schema is the agent listing's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pinq_seek_client.adapters import require
from pinq_seek_client.client import AsyncSeekClient, SeekClient
from pinq_seek_client.request import LimitsLike
from pinq_seek_client.tool import SeekTool

if TYPE_CHECKING:  # pragma: no cover
    from langchain_core.tools import StructuredTool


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
) -> StructuredTool:
    """A StructuredTool named `seek_information` over `client` (`SeekTool` for the
    arguments). A failure is the tool's text (`{"error": {...}}`) unless `raise_errors`."""
    tools = require("langchain_core.tools", "langchain", "langchain-core")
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

    return tools.StructuredTool.from_function(
        func=seek_information,
        coroutine=aseek_information,
        name=core.name,
        description=core.description,
        args_schema=core.parameters,
    )
