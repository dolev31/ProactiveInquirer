# pinq-seek-client

A Python client for Q&D Seek, a service that searches your documents for an AI agent and returns an answer with
cited evidence. It also builds Seek as a tool for LangChain, the OpenAI Agents SDK, LlamaIndex and CUGA. You need a
running service first: [the quick start](../../docs/SEEK_QUICKSTART.md).

One runtime dependency (`httpx`). Python 3.10 or later. Each framework is an optional extra.
The longer guide, with the MCP configuration and the table of every error, is
[docs/SEEK_CLIENT.md](../../docs/SEEK_CLIENT.md).

Every code block below is either run by `tests/seek_client/service/test_docs.py` against the
real service (fake models, no model call) or says why it is not.

## Install

<!-- not-run: installs packages (the package is not on PyPI: install it from this repository) -->
```bash
pip install ./clients/python                      # the client
pip install './clients/python[langchain]'         # + langchain-core
pip install './clients/python[openai-agents]'     # + openai-agents
pip install './clients/python[llamaindex]'        # + llama-index-core
pip install './clients/python[cuga]'              # + cuga (Python 3.11 or later)
```

Run it from the top directory of this repository, in your agent's environment (not in the service's).

## Quickstart

The snippets read the service's URL and your tenant key from `SEEK_URL` and `SEEK_API_KEY`.

<!-- check: quickstart -->
```python
import os

from pinq_seek_client import SeekClient

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    result = seek.seek(
        "Who founded the company that makes the Model S?", context="for a history essay"
    )
    print(result.answer.text)
    for item in result.evidence:
        print(item.id, item.title)
```

`result` is a frozen `SeekResult`: `answer`, `evidence`, `trail`, `usage`, `stop_reason`,
`warnings`, and `brief`, `dossier`, `also_needed` and `linked` when the request asked for them. Every object keeps
the JSON it was read from on `.raw`, so a field this version does not know is still there.

Watch a run as it happens:

<!-- check: stream -->
```python
import os

from pinq_seek_client import AnswerEvent, QuestionEvent, SeekClient

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    for event in seek.seek_stream("Who founded the company that makes the Model S?"):
        if isinstance(event, QuestionEvent):
            print("asked:", event.text)
        elif isinstance(event, AnswerEvent):
            print(event.result.answer.text)
```

Or concurrently, with `AsyncSeekClient` (the same methods, awaited):

<!-- check: async -->
```python
import asyncio
import os

from pinq_seek_client import AsyncSeekClient


async def main() -> None:
    async with AsyncSeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
        needs = ["Who founded Tesla?", "Which company makes the Model S?"]
        for result in await asyncio.gather(*(seek.seek(need) for need in needs)):
            print(result.run_id, result.answer.text)


asyncio.run(main())
```

One `SeekClient` is safe to share between threads, and one `AsyncSeekClient` between tasks;
each keeps a pool of connections. Close it when you are done (`with`, or `close()` /
`aclose()`).

## Seek as an agent's tool

The tool is the one the service publishes on its MCP agent listing (`/mcp?listing=agent`). It
is named `seek_information` and takes two arguments: `need` (what the agent wants to find out)
and `context` (what it already knows). It returns the text an agent reads over MCP. The
operator chooses everything else when building the tool:
- `answer_format`: `"citing"` (the default), `"brief"`, `"evidence"` (passages, no answer) or
  `"dossier"` (an answer, and what else the documents require in the user's situation);
- `brief_rule`: `"strict"` or `"best"`, required with `"brief"`;
- `questioner`: `"prompted"` (the default; the `gateway` profile) or `"trained"`;
- `linked`: `True` adds the documents the evidence names ([docs/SEEK_LINKED.md](../../docs/SEEK_LINKED.md));
- `limits`: the limits sent with every call;
- `raise_errors`: raise instead of returning the error text.

The agent cannot name a source: the tenant's default sources are read.

On a failure the tool returns the error as JSON text (`{"error": {"code": ..., "message":
...}}`), the same text the MCP tool returns, so the agent can read it and decide.
`raise_errors=True` raises the typed error instead.

### LangChain

<!-- check: langchain -->
```python
import os

from pinq_seek_client import SeekClient
from pinq_seek_client.adapters.langchain import seek_tool

client = SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"])
tool = seek_tool(client)  # a StructuredTool; invoke and ainvoke both work
print(tool.invoke({"need": "Who founded the company that makes the Model S?"}))
client.close()
```

<!-- not-run: calls a model; needs the langchain package, which is not one of the extras -->
```python
from langchain.agents import create_agent

agent = create_agent(model, tools=[tool])  # model: any tool-calling chat model
```

### OpenAI Agents SDK

<!-- check: openai-agents -->
```python
import asyncio
import os

from agents import Agent, Runner
from pinq_seek_client import AsyncSeekClient
from pinq_seek_client.adapters.openai_agents import seek_tool


async def main() -> None:
    async with AsyncSeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
        agent = Agent(
            name="researcher",
            instructions="Answer from what Seek finds, and cite it.",
            tools=[seek_tool(seek)],
        )
        result = await Runner.run(agent, "Who founded the company that makes the Model S?")
        print(result.final_output)


asyncio.run(main())
```

The test runs this snippet as it is, with the SDK's model provider replaced by a scripted
model: it calls `seek_information` once, then answers with the tool's output. With
`raise_errors=True`, `Runner.run` raises `agents.UserError`, whose `__cause__` is the
`SeekError`.

### LlamaIndex

<!-- check: llamaindex -->
```python
import os

from pinq_seek_client import SeekClient
from pinq_seek_client.adapters.llamaindex import seek_tool

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as client:
    tool = seek_tool(client)  # a FunctionTool; call and acall both work
    print(tool.call(need="Who founded the company that makes the Model S?").content)
```

<!-- not-run: calls a model -->
```python
from llama_index.core.agent.workflow import FunctionAgent

agent = FunctionAgent(tools=[tool], llm=llm)  # llm: any function-calling LLM
```

### CUGA

`pinq_seek_client.adapters.cuga` has `proactive(agent)`: the same agent, whose replies are followed by what its own documents
say for this person and the reply does not, in the page's own words. Its parts are there too: `SeekReview`, `seek_tools` and
`AgentKnowledge`. The guide: [docs/SEEK_CUGA.md](../../docs/SEEK_CUGA.md).

### A review of any agent's reply

`SeekReviewer` is that review without a framework. It sends the agent's draft reply to Seek. `message` is empty when the
draft is fine; otherwise it is what the agent should be told: the points that the draft leaves out, with their sources. For
the OpenAI Agents SDK:

<!-- not-run: calls a model; tests/seek_client/test_cuga_docs.py runs it with a stand-in for the SDK -->
```python
import asyncio
import os

from agents import Runner
from pinq_seek_client import SeekClient, SeekReviewer

reviewer = SeekReviewer(SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]))


async def reply(agent, messages):  # [{"role": "user", "content": "..."}, ...]
    result = await Runner.run(agent, messages)
    said = [m["content"] for m in messages if m["role"] == "user"]
    review = await asyncio.to_thread(reviewer.review, said, result.final_output)
    if review.message:
        again = [*result.to_input_list(), {"role": "user", "content": review.message}]
        result = await Runner.run(agent, again)
    return result.final_output
```

### Any other API

`tool_spec` gives the definition in the shape an API takes (`"openai"`, `"anthropic"` or
`"mcp"`), and `SeekTool` runs the call the model asks for:

<!-- check: tool-spec -->
```python
import os

from pinq_seek_client import SeekClient, SeekTool, tool_spec

tools = [tool_spec("openai")]  # pass to the Chat Completions or Responses API
print(tools[0]["function"]["name"])

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    tool = SeekTool(seek)
    # the model called seek_information with these arguments (JSON text or a dict):
    print(tool.run('{"need": "Who founded the company that makes the Model S?"}'))
```

An MCP client (Claude Code, Cursor, an agent framework's MCP support) can connect to the
service directly. `mcp_config` writes its configuration: see
[docs/SEEK_CLIENT.md](../../docs/SEEK_CLIENT.md#mcp-clients).

## Errors

Every error is a `SeekError` with `.code`, `.status`, `.run_id` and `.retry_after`. Its class
follows the service's error code (`AuthError` for `unauthorized`, `RateLimited` for
`rate_limited`, `ValidationFailed` for `validation`, ...). A response that is not a Seek error
(a proxy's HTML page, a plain-text 400) still gets a class, by its status.

<!-- check: errors -->
```python
import os

from pinq_seek_client import AuthError, SeekClient, ValidationFailed

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    try:
        seek.seek("")  # an empty need: the service refuses it
    except ValidationFailed as e:
        print(e.code, e.status, [error["loc"] for error in e.errors])

with SeekClient(os.environ["SEEK_URL"], "not-the-key") as seek:
    try:
        seek.seek("Who founded Tesla?")
    except AuthError as e:
        print(e.code, e.status)
```

The key is never in an error, a `repr` or a log line.

## Retries and idempotency

Every seek carries an idempotency key, generated when you do not give one, and every retry of
that seek sends the same key and the same bytes. If a response is lost, the retry therefore
returns the first run instead of starting a second one.

The client retries only what is safe:
- connection errors and timeouts;
- 408, 429, 502, 503 and 504;
- 409 `idempotency_in_progress`.

It never retries 400, 401, 403, 404, 413, 422, 500 or `idempotency_conflict`.

Waits use full-jitter backoff, raised to the server's `Retry-After` when one is given. A
`Retry-After` longer than `max_retry_after` (60 s) is raised at once, with `.retry_after` set.
Retries stop at `max_attempts` (4, the first attempt included) or when the next wait would pass
`total_timeout` (default: twice one attempt's timeout).

<!-- check: idempotency -->
```python
import os

from pinq_seek_client import Limits, RetryPolicy, SeekClient

retry = RetryPolicy(max_attempts=5, max_retry_after=30)
with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"], retry=retry) as seek:
    limits = Limits(deadline_ms=30000)
    first = seek.seek("Who founded Tesla?", limits=limits, idempotency_key="report-7-q1")
    again = seek.seek("Who founded Tesla?", limits=limits, idempotency_key="report-7-q1")
    print(first.run_id == again.run_id)  # the same run, not a second one
```

The same key with another body is an `IdempotencyConflict`. The service keeps a key for a day
(its setting `PINQ_SEEK_IDEMPOTENCY_TTL_S`); after that, the same key runs again.

## Deadline and timeout

`limits.deadline_ms` is the service's budget for the run: the default is 60000, and it must
exceed the server's floor (12 s by default). The client's HTTP timeout for one seek attempt is
derived from it: the deadline plus 35 s (`DEADLINE_GRACE_S`). Those 35 s are the service's
answer grace (2 s), its allowance for storing the run (30 s) and 3 s of network. So the client
never gives up on a run the service may still legally finish.

The other calls (`get_run`, `health`, `ready`) use `timeout` (30 s); connecting uses
`connect_timeout` (10 s). A stream's timeout applies to each read, and heartbeats arrive every
10 s.

## What the client does not do

- It does not cache results. `get_run(run_id)` reads a stored run back from the service.
- It does not reconnect a broken stream. The error carries the `run_id`: `get_run` returns
  the run once it is stored.
- It does not validate a request before sending it, apart from the idempotency key's format.
  The service judges, and its refusal is the error.
- It has no CLI and does not manage tenants, keys, collections or sources.
- It does not follow redirects, and it sends the key only to `base_url`.
