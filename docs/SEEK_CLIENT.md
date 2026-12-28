# The Seek Python client (`pinq-seek-client`)

`clients/python` is a client for the Q&D Seek service: typed results, typed
errors, safe retries, a stream of the run's steps, and Seek as an agent's tool for LangChain,
the OpenAI Agents SDK, LlamaIndex, CUGA, any tool-calling API, and MCP clients. The README
([clients/python/README.md](../clients/python/README.md)) is the short version; this is the
reference. You need a running service first: [SEEK_QUICKSTART.md](SEEK_QUICKSTART.md).

Every code block here and in the README is run by `tests/seek_client/service/test_docs.py`
against the real service app (fake model roles, no model call) or is marked with why it is
not. The error table is checked against the client's code.

## Contents

- [Install](#install)
- [The client](#the-client)
- [Results](#results)
- [The stream](#the-stream)
- [Seek as an agent's tool](#seek-as-an-agents-tool)
- [MCP clients](#mcp-clients)
- [Errors](#errors)
- [Retries, idempotency, deadline and timeout](#retries-idempotency-deadline-and-timeout)
- [What the client does not do](#what-the-client-does-not-do)
- [How it is checked](#how-it-is-checked)

## Install

The package is `clients/python` in this repository: Python 3.10 or later, and one runtime
dependency, `httpx>=0.27`. The frameworks are extras: `langchain` (langchain-core
0.3.36 or later), `openai-agents` (openai-agents 0.18.1 or later), `llamaindex` (llama-index-core) and `cuga` (cuga 0.4.7 or later, which needs
Python 3.11 or later). Install it in your agent's environment, not in the service's.

<!-- not-run: installs packages (the package is not on PyPI) -->
```bash
pip install './clients/python[langchain,openai-agents,llamaindex]'
```

Nothing in the package imports this repository's other code (`pinq_service`, `pinq`,
`pinq_adapters`, `pi_*`); `tests/seek_client/test_package.py` checks every module's imports.

## The client

`SeekClient(base_url, api_key, *, ...)` and `AsyncSeekClient` (the same, awaited):

| argument | default | |
|---|---|---|
| `base_url` | | the service, e.g. `https://seek.example.com` |
| `api_key` | | the tenant key, or a `Secret` |
| `timeout` | 30.0 | seconds, for `get_run`, `health`, `ready` |
| `connect_timeout` | 10.0 | seconds, for connecting |
| `retry` | `RetryPolicy()` | see [Retries](#retries-idempotency-deadline-and-timeout); `NO_RETRY` for none |
| `default_deadline_ms` | 60000 | the deadline the client assumes when a request names none (the service's default) |
| `deadline_grace_s` | 35.0 | added to the deadline to make a seek attempt's timeout |
| `transport` | | an httpx transport (a proxy, a mock, an ASGI app) |

| method | does |
|---|---|
| `seek(need, *, context="", want=None, sources=None, limits=None, idempotency_key=None, draft=None)` | `POST /v1/seek`: a `SeekResult` |
| `seek_stream(...)` (the same arguments, without `draft`) | `POST /v1/seek/stream`: an iterator of events, the last an `AnswerEvent` |
| `get_run(run_id)` | `GET /v1/runs/{id}`: the stored `SeekResult`, or `RunInProgress` |
| `health()` | `GET /healthz`: the body (`{"status": "ok"}`); one attempt, no key sent |
| `ready()` | `GET /readyz`: a `Readiness` (`ready`, `detail`, `profile`); one attempt, no key sent |

`want` and `limits` take a `Want` / `Limits` or a plain mapping. A field left `None` is not
sent, so the service's default applies; `context=""` and `sources=None` (the tenant's default
sources) are not sent either. `sources` is a list of mappings
([SEEK.md, Sources](SEEK.md#sources-and-the-read-only-policy)). `draft` is a mapping too: the agent's own reply, to be
reviewed in the `dossier` format ([SEEK_DOSSIER.md](SEEK_DOSSIER.md#a-draft-reply)).

The key is held in a `Secret`: it never appears in a `repr`, an exception, or a log line. A
proxy's error page that echoes the request has the key removed before it reaches an
exception. Every request sends `User-Agent: pinq-seek-client/<version>` (`__version__`).
Retries are logged at INFO on the `pinq_seek_client` logger: method, path, error class,
status, code, attempt and delay.

## Results

A `SeekResult` mirrors the service's `SeekResponse` ([SEEK.md](SEEK.md#seekresponse)). Every object
is a frozen dataclass and keeps the JSON it was read from on `.raw`. A field the service adds
later is ignored by the typed view and kept in `.raw`; the client adds no field the service
does not send.

| field | |
|---|---|
| `run_id` | `run_<32 hex>` |
| `answer` | `text`, `citations` (evidence ids), `hedged`, `citation_map` (`E1` -> id), `produced`, `claims`, and the attribution coverages when the server computes them |
| `evidence` | `Evidence(id, source, doc_id, text, found_by_question, title, uri)`; empty when `want.include_evidence` is false (`evidence_omitted` is then true) |
| `trail` | one `TrailStep` per question: `question`, `tool_calls`, `new_evidence_ids`, `grounding` |
| `open_questions`, `stop_reason`, `warnings` | as the service sends them |
| `usage` | `questions`, `tool_calls`, `tokens_by_role`, `cost_usd`, `latency_ms_by_stage`, `models`, ... |
| `brief` | the brief format's block (`want.format="brief"`): `status`, `complete`, `answer`, `answer_basis`, `findings`, `unknown`, `sources` |
| `also_needed` | the also_needed block (`want.anticipate`): `status`, `mode`, `items`, `evidence` |
| `linked` | the linked block (`want.linked`; None when not asked for): `Linked(status, found, shown, cut, note, links, ...)`, each link a `Link(cue, target, status, target_title, target_evidence_id, quote, reason, ...)` ([SEEK_LINKED.md](SEEK_LINKED.md)) |
| `retrieval` | the evidence format's block (`want.format="evidence"`; None for every other format): `Retrieval(complete, items_available, items_returned, chars_available, chars_returned, budget_chars, answer, incomplete_cause)`. The response has no answer then: `answer.produced` is false and `evidence` is the service's bounded digest ([SEEK_EVIDENCE_FORMAT.md](SEEK_EVIDENCE_FORMAT.md)) |
| `dossier` | the dossier format's block (`want.format="dossier"`; None for every other format): `Dossier(status, complete, not_done, settled, checks, missing, unverified_values, ...)`, each check a `DossierCheck(verdict, instruction, quote, evidence_id, label, doc_id, title)`; `how_to` is None unless the operator turned `PINQ_SEEK_DOSSIER_HOW_TO_PAGES` on, then `HowTo(pages)`, each a `HowToPage(step, doc_id, title, labels, evidence_ids, cut)`; `left_out` is None unless the request had a `draft`, then `LeftOut(status, points, judged, why, questions, ...)`, each point a `LeftOutPoint(reason, text, quote, evidence_id, label, doc_id, title, heading, page_words, ...)`. With `status` `fallback`, `evidence` and `retrieval` are as in the evidence format ([SEEK_DOSSIER.md](SEEK_DOSSIER.md)) |

`render_summary(result)` is the text the service's MCP tool returns for the same response,
byte for byte. It is what an agent reads, and what the tools below return.
`tests/seek_client/service/test_parity.py` renders the samples and 800 generated responses
through both and requires equality.

## The stream

`seek_stream` yields typed events as the run goes. It ends with the `AnswerEvent`, which the
service sends after the run is stored:

| event | fields |
|---|---|
| `StartedEvent` | `run_id` |
| `QuestionEvent` | `index`, `text`, `grounding` (the service's own ask from your context) |
| `EvidenceEvent` | `index`, `ids`, `n_new` |
| `DraftEvent` | `index`, `sha`, `cached`, `cut` |
| `StoppedEvent` | `reason` |
| `AnswerEvent` | `result` (a `SeekResult`) |
| `UnknownEvent` | an event this version does not know: `event`, `raw` |

A refusal before the stream opens is raised (and retried) as for `seek`. A failure after it
opens (the service's `error` event) is raised as its typed error with the `run_id`. A broken
connection or a stream that ends without its answer is a `TransportError` carrying the
`run_id`. The client does not reconnect: `get_run(run_id)` returns the run once it is stored.
The parser follows the SSE rules (comments are heartbeats, multi-line `data`, CR, LF and
CRLF line ends, a leading BOM).

## Seek as an agent's tool

The tool is the service's MCP **agent listing** (`/mcp?format=...&listing=agent`,
[SEEK.md](SEEK.md#the-agent-listing-listingagent)), built client-side. In the measurements with agents
([SEEK_RESULTS.md](SEEK_RESULTS.md)) the agents had that listing:
- the name `seek_information`;
- two arguments: `need` (what the agent wants to find out) and `context` (what it already
  knows);
- the listing's description;
- as its result, the MCP tool's text.

`tests/seek_client/service/test_tool_drift.py` compares the descriptions, the schema bytes and
the annotations with the service's for every format, rule and Questioner.
`test_integration.py` compares them with the running app's `tools/list` and `tools/call`.

The operator chooses what the agent cannot:

| option | values | |
|---|---|---|
| `answer_format` | `citing` (default), `brief`, `evidence`, `dossier` | sent as `want.format` with every call; `evidence` returns passages and no answer; `dossier` returns an answer and what else the sources require in the user's situation |
| `brief_rule` | `strict`, `best` | required with `brief`, refused with every other format; sent as `want.brief_rule` |
| `questioner` | `prompted` (default), `trained` | the description's Questioner: `prompted` for a gateway model (the `gateway` profile), `trained` for the self-hosted adapter |
| `linked` | False | True: sent as `want.linked="on"`; the result ends with a `Linked:` section, the documents the evidence names ([SEEK_LINKED.md](SEEK_LINKED.md)), and the description gains one sentence. Refused with `dossier`, which follows them itself. The description stays within 1,024 characters, which is what some model APIs accept: with `brief` it says the same in fewer words |
| `limits` | `Limits` or a mapping | sent with every call |
| `raise_errors` | False | True: raise the `SeekError` instead of returning its text |

The description states what the service does for this format and rule, and the tool sends
that format and rule. The result therefore always has the format the description promises,
whatever the server's own default.

What the tool returns:
- **a result**: `render_summary` of it, the MCP tool's text;
- **an error**: `{"error": {"code": ..., "message": ..., ...}}`, the MCP tool's error text
  (for a client-side failure, the client's code, such as `transport_error`).

Arguments are handled as the agent listing handles them:
- An argument the listing does not offer (`sources`, `limits`, `want`, `idempotency_key`, or
  any other) is refused before any request. The refusal is the listing's validation error,
  byte for byte. It reports a missing `need` first, then each unknown argument in order.
- The values of `need` and `context` are sent as given, and the service judges them. Its 422
  is the same text the listing returns.
- One difference: a call with both an unknown argument and a bad value reports only the
  unknown argument, where the listing reports both.

| | built by | the agent framework calls |
|---|---|---|
| LangChain | `pinq_seek_client.adapters.langchain.seek_tool` | `StructuredTool.invoke` / `ainvoke` (a `ToolCall` gives a `ToolMessage`) |
| OpenAI Agents SDK | `pinq_seek_client.adapters.openai_agents.seek_tool` | `FunctionTool.on_invoke_tool` (non-strict schema; `Runner.run` wraps a raised error in `agents.UserError`) |
| LlamaIndex | `pinq_seek_client.adapters.llamaindex.seek_tool` | `FunctionTool.call` / `acall` (`fn_schema` is the listing's schema) |
| CUGA | `pinq_seek_client.adapters.cuga`: `proactive`, `SeekReview`, `seek_tools`, `AgentKnowledge` | the agent with its replies reviewed; the review by itself, `StructuredTool`s, and the agent's own documents for both: [SEEK_CUGA.md](SEEK_CUGA.md). As tools of the agent: `agent.add_tools(seek_tools(seek, knowledge=AgentKnowledge(agent)))` |
| any API | `tool_spec("openai" \| "anthropic" \| "mcp")` and `SeekTool(client).run(arguments)` | your loop |
| no framework, a review of a finished reply | `SeekReviewer(client).review(messages, draft)` | your code, before the reply is sent ([README](../clients/python/README.md#a-review-of-any-agents-reply)) |

Each `seek_tool(client, *, async_client=None, ...)` takes a `SeekClient` or an
`AsyncSeekClient`, plus the options above:
- **A `SeekClient` only**: the tool's async entry point runs it in a thread.
- **An `AsyncSeekClient` only**: the tool's sync entry point raises `TypeError`, since an async
  client cannot be driven from another event loop.
- **Both** (`client=` a `SeekClient`, `async_client=` an `AsyncSeekClient`): native calls both
  ways.

An adapter imports its framework only when `seek_tool` is called. Without the framework, the
`ImportError` names the extra to install. The README has a runnable snippet for each.

## MCP clients

An MCP client can connect to the service itself, with no Python in between. `mcp_config`
writes the `.mcp.json` document. The key is not in it: the header names an environment
variable, which clients such as Claude Code expand when they connect.

<!-- check: mcp-config -->
```python
import json
import os

from pinq_seek_client import mcp_config

print(json.dumps(mcp_config(os.environ["SEEK_URL"]), indent=2))  # write this to .mcp.json
```

For `https://seek.example.com` it is exactly:

<!-- check: mcp-json -->
```json
{
  "mcpServers": {
    "qd-seek": {
      "type": "http",
      "url": "https://seek.example.com/mcp?format=citing&listing=agent",
      "headers": {
        "Authorization": "Bearer ${SEEK_API_KEY}"
      },
      "timeout": 120000
    }
  }
}
```

Its options:
- `api_key_env`: the variable's name, in upper case. Anything else, a key included, is
  refused.
- `name`: the server's name in the document.
- `answer_format` and `brief_rule`: the connection's format and rule
  (`format=brief&rule=best`; `format=evidence`; `format=dossier`).
- `linked=True`: adds `linked=on`.
- `agent_listing=False`: the full listing (six arguments), for a developer's client.
- `timeout_ms`: 120000 by default, above a run's default deadline plus the service's grace.
  Claude Code's own limit for an HTTP server's request is 60 s unless `MCP_TOOL_TIMEOUT` is
  raised ([SEEK_QUICKSTART.md](SEEK_QUICKSTART.md#claude-code)).

The test runs the `mcp-config` snippet against the live app, expands the header, and lists
the tool through the URL it wrote. The tool listed must equal `tool_spec("mcp")`.

## Errors

Every error is a `SeekError`. Its attributes:
- `.code`: the service's code, or the client's own;
- `.status`: the HTTP status, None when no response came;
- `.run_id`: when a run was started;
- `.retry_after`: in seconds, from `Retry-After`;
- `.idempotency_key`: the key the request carried;
- `.body`: the parsed error object, or the text of a response that was not one.

`tool_text()` is the error as an agent's tool returns it. The classes follow the code; a
response with no known code gets its class from its status (`GatewayError` for a 502 or 504
from a proxy, `UnknownError` for anything else).

<!-- error-table -->
| code | status | exception | retried |
|---|---|---|---|
| `bad_request` | 400 | `BadRequest` | no |
| `unauthorized` | 401 | `AuthError` | no |
| `forbidden` | 403 | `Forbidden` | no |
| `not_found` | 404 | `RunNotFound` | no |
| `run_lost` | 404 | `RunLost` (a `RunNotFound`) | no |
| `method_not_allowed` | 405 | `MethodNotAllowed` | no |
| `request_timeout` | 408 | `RequestTimeout` | yes |
| `idempotency_conflict` | 409 | `IdempotencyConflict` | no |
| `idempotency_in_progress` | 409 | `IdempotencyInProgress` | yes |
| `too_large` | 413 | `PayloadTooLarge` | no |
| `validation` | 422 | `ValidationFailed` (`.errors`) | no |
| `limits` | 422 | `LimitsRefused` | no |
| `format` | 422 | `FormatRefused` | no |
| `no_usable_sources` | 422 | `NoUsableSources` (`.warnings`) | no |
| `rate_limited` | 429 | `RateLimited` | yes |
| `internal` | 500 | `ServerError` | no |
| `not_ready` | 503 | `NotReady` | yes |
| `busy` | 503 | `Busy` | yes |
| `store_unavailable` | 503 | `StoreUnavailable` | yes |
| `shutting_down` | 503 | `ShuttingDown` | yes |
| `upstream_unavailable` | 503 | `UpstreamUnavailable` (`.stage`) | yes |
| `http_error` | 4xx | by its status, as a response without a code: `BadRequest`, `AuthError`, ..., else `UnknownError` | by its status |
| none (a proxy's 502 or 504) | 502, 504 | `GatewayError` | yes |
| `transport_error` | none | `TransportError` (connection failed or broke) | yes |
| `client_timeout` | none | `ClientTimeout` (a `TransportError`) | yes |
| `invalid_response` | 200, 202, or none | `InvalidResponse` (a success, or a stream event, the client cannot read) | no |

The 422s share the base class `Unprocessable`, and the 503s `ServiceUnavailable`. Every class
of the service's errors is an `ApiError`. A stream's `error` event raises the same class, with
no status. `/readyz`'s 503 is not an error: `ready()` returns `Readiness(ready=False,
detail=...)`.

## Retries, idempotency, deadline and timeout

`RetryPolicy(max_attempts=4, initial_backoff=0.5, max_backoff=8.0, max_retry_after=60.0,
total_timeout=None)`. The rules:
- The waits are full jitter: uniform between 0 and `min(max_backoff, initial_backoff * 2^n)`.
- A wait is raised to `Retry-After` when the response gives one. A `Retry-After` above
  `max_retry_after` is raised at once, carrying `.retry_after`.
- Retries stop at `max_attempts` (the first attempt counts), or when the next wait would end
  past `total_timeout`. Its default is twice one attempt's timeout: a retry after a lost
  response may need one more run's life.
- An attempt's timeout is cut to the budget left.
- What is retried is in the table above. `health` and `ready` are one attempt each.

**Idempotency.** Every seek and stream carries an `idempotency_key`: yours, or a generated
`pinq-<32 hex>`. Its body is serialised once, and every attempt sends those exact bytes,
because the service fingerprints the raw body. The consequences:
- A retry after a lost response returns the first run, with the same `run_id`.
- A duplicate sent while the first is still running waits for it.
- The same key with another body is an `IdempotencyConflict`.
- A failed run releases its key.
- Keys are scoped per transport: the same key over HTTP and over MCP is two runs.

The service keeps a key for `PINQ_SEEK_IDEMPOTENCY_TTL_S` (a day by default).

**Deadline and timeout.** `limits.deadline_ms` is the service's budget for the run (default
60000). It must exceed the server's floor, `answer_reserve_s + turn_estimate_s` (12 s by
default); a shorter one is a `LimitsRefused`. A seek attempt's HTTP read timeout is the
deadline plus `DEADLINE_GRACE_S` (35 s): the answer call's grace (2 s), the service's
allowance for closing sources and storing the run (30 s), and 3 s of network. Within that
time the service may still legally answer, so the client does not give up earlier.

A stream applies the same timeout to each read: heartbeats arrive every 10 s, so a silent
connection is a dead one. Retries of a stream happen only before it opens.

## What the client does not do

- **No caching.** `get_run` reads a stored run back from the service (stored runs are kept
  30 days by default).
- **No reconnecting** a broken stream.
- **No local validation** of a request, beyond the idempotency key's format and the tool's
  argument names. The service judges, and its refusal is the error.
- **No CLI, and no administration** (tenants, keys, collections, sources): that is the
  service's `pinq-seek` command ([SEEK_CONTROLS.md](SEEK_CONTROLS.md)).
- **No following redirects**, and no sending the key anywhere but `base_url`.
- **No model calls**: the client only talks to the service.

## How it is checked

| what | where |
|---|---|
| requests, retries, errors, the key, timeouts, the stream parser (MockTransport) | `tests/seek_client/test_client.py`, `test_stream.py`, `test_async_client.py` |
| results tolerate unknown fields and keep `.raw` | `tests/seek_client/test_models.py` |
| `render_summary` equals the service's MCP text | `tests/seek_client/service/test_parity.py` |
| the tool equals the agent listing | `tests/seek_client/service/test_tool_drift.py`, `test_integration.py` |
| the client against the real app (seek, stream, get_run, 401, 422, 429, replay, conflict, no evidence, brief) | `tests/seek_client/service/test_integration.py` |
| each adapter, with the real framework | `tests/seek_client/test_adapters.py`; end to end, installed, against the live app: `service/test_adapters_live.py` |
| the import rule and the one dependency | `tests/seek_client/test_package.py` |
| these documents | `tests/seek_client/service/test_docs.py` |

The adapters' tests need the frameworks. This repository's environment has none, so there
they skip and name the extra. The release check installs the package with its extras into a
fresh environment and points the tests at it:

<!-- not-run: creates an environment and installs packages; the commands the release check runs -->
```bash
uv venv /tmp/seek-client-venv --python 3.12
uv pip install --python /tmp/seek-client-venv/bin/python \
  './clients/python[langchain,openai-agents,llamaindex]' pytest
/tmp/seek-client-venv/bin/python -m pytest -o pythonpath= -q tests/seek_client \
  --ignore=tests/seek_client/service
SEEK_CLIENT_PYTHON=/tmp/seek-client-venv/bin/python \
  .venv/bin/python -m pytest -q tests/seek_client/service
```
