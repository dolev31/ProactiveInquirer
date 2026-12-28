"""Seek in an agent framework: `langchain`, `openai_agents`, `llamaindex`, `cuga`.

The first three have one function, `seek_tool(client, ...)`, which wraps `SeekTool` (the
arguments, the description and the text the MCP agent listing gives) in the framework's own
tool type. `cuga` has `seek_tools`, `SeekReview`, a review of the agent's draft reply, and
`AgentKnowledge`, the agent's own documents for both. A module imports its framework only when
its function is called; without it, the ImportError names the extra to install
(`pip install 'pinq-seek-client[langchain]'`).
"""

from __future__ import annotations

import importlib
from types import ModuleType


def require(module: str, extra: str, package: str) -> ModuleType:
    """`module`, or an ImportError naming the extra that installs `package`."""
    try:
        return importlib.import_module(module)
    except ImportError as e:
        raise ImportError(
            f"this adapter needs {package}: pip install 'pinq-seek-client[{extra}]'"
        ) from e
