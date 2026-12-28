"""CUGA (cuga 0.4.7; `pinq-seek-client[cuga]`; docs/SEEK_CUGA.md).

    from cuga import CugaAgent
    from pinq_seek_client.adapters.cuga import proactive

    agent = proactive(CugaAgent(tools=my_tools, enable_knowledge=True))
    result = await agent.invoke("...", thread_id="t1")  # as before

What the agent's own documents say for this person and the reply does not is added below the reply.
Its parts, for a use of their own: `AgentKnowledge` lends Seek the agent's knowledge base, `SeekReview`
reviews a reply, `seek_tools` lets the agent call Seek. Without `knowledge` the last two search the
documents of Seek's own index. CUGA is imported only when one of
them is built.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from pinq_seek_client.adapters import require
from pinq_seek_client.adapters.cuga_knowledge import AgentKnowledge
from pinq_seek_client.adapters.cuga_proactive import proactive
from pinq_seek_client.adapters.cuga_review import SeekReview
from pinq_seek_client.client import SeekClient
from pinq_seek_client.request import seek_body
from pinq_seek_client.review import _beside
from pinq_seek_client.tool import SeekTool

if TYPE_CHECKING:  # pragma: no cover
    from langchain_core.tools import BaseTool

__all__ = ["AgentKnowledge", "SeekReview", "proactive", "seek_tools"]

SUGGESTED_LIMIT_S = 120


def seek_tools(
    client: SeekClient, *, knowledge: AgentKnowledge | None = None, **options: Any
) -> list[BaseTool]:
    """Seek as CUGA's tool `seek_information(need, context="")`, for `CugaAgent(tools=...)` or
    `agent.add_tools(...)`.

    `knowledge`: search the agent's own documents and the files of the conversation that calls, in
    place of the service's sources. Which conversation that is, CUGA's run says, not the agent.
    `options` are those of `SeekTool` (`answer_format`, here "dossier" unless given; `limits`; ...).
    Raises ValueError when CUGA would stop a call before Seek must have
    answered: CUGA stops a whole step, all its tool calls included, after
    `advanced_features.sandbox_execution_timeout` (30 s), in both execution modes. The message
    names the setting to change. Without the check the agent would only see "Execution timed out".
    """
    _check_limit(client, options.get("limits"))
    core = SeekTool(client, **{"answer_format": "dossier", **options})
    pydantic = require("pydantic", "cuga", "cuga")
    tools = require("langchain_core.tools", "cuga", "cuga")

    # CUGA's generated code calls the coroutine itself, often with positional arguments, and maps
    # them by the fields of a pydantic schema: the LangChain adapter's dict schema has none.
    def seek_information(need: str, context: str = "") -> str:
        return core.run({"need": need, "context": context})

    async def ask(arguments: Mapping[str, Any], sources: Any) -> str:
        if core.async_client is not None:
            return await core.arun(arguments, sources=sources)
        # a thread of its own: the loop's own pool has few, and CUGA's search needs one meanwhile
        return await asyncio.wrap_future(_beside(lambda: core.run(arguments, sources=sources)))

    async def aseek_information(need: str, context: str = "") -> str:
        arguments = {"need": need, "context": context}
        if knowledge is None:
            return await ask(arguments, None)
        with knowledge.source(_running_thread()) as documents:
            return await ask(arguments, [documents])

    schema = pydantic.create_model("SeekArguments", need=(str, ...), context=(str, ""))
    return [
        tools.StructuredTool.from_function(
            # the agent's documents are searched in the loop of its run: no call without one
            func=seek_information if knowledge is None else None,
            coroutine=aseek_information,
            name=core.name,
            description=core.description,
            args_schema=schema,
        )
    ]


def _running_thread() -> str | None:
    """The conversation of the CUGA run that this call belongs to, as CUGA's own knowledge tools are
    told it (cuga_graph/utils/thread_ids.py); None outside of a run."""
    config = require("langchain_core.runnables.config", "cuga", "cuga").ensure_config()
    said = config.get("configurable") or {}
    return said.get("logical_thread_id") or said.get("thread_id")


def _check_limit(client: SeekClient, limits: Any) -> None:
    settings = require("cuga.config", "cuga", "cuga").settings
    limit = settings.advanced_features.sandbox_execution_timeout
    # what the client itself allows one call: the deadline, and what a run may take beyond it
    body = seek_body({}, limits=limits, default_deadline_ms=client.default_deadline_ms)
    needed = math.ceil(client._seek_timeout(body))
    if limit < needed:
        set_to = max(needed, SUGGESTED_LIMIT_S)
        raise ValueError(
            f"CUGA stops a step of the agent after {limit} s, its tool calls included, and one "
            f"Seek call may take {needed} s. Before CUGA is imported, set "
            f"DYNACONF_ADVANCED_FEATURES__SANDBOX_EXECUTION_TIMEOUT={set_to} in the environment; "
            "or, in Python, before seek_tools(): from cuga.config import settings; "
            f"settings.advanced_features.sandbox_execution_timeout = {set_to}"
        )
