# Q&D Seek in ten minutes: an API key, your documents, your agent

Q&D Seek is a read-only search service for AI agents. Your agent sends what it needs to find out. Seek asks
the questions behind it, searches your documents, and returns:
- an answer whose sentences carry `[E1]`, `[E2]` marks;
- the passages that the marks point to (`evidence`);
- the questions Seek asked itself on the way (`trail`), and the ones that stayed open (`open_questions`).

This page takes you from a folder of documents to your own agent calling Seek, over HTTP, Python or MCP.

**You need:**
- macOS or Linux, with Python 3.12 or 3.13. No GPU;
- the URL and the key of a model provider with an OpenAI-compatible API. (No key yet? Try it
  [with a stand-in](#without-a-key-a-stand-in-for-the-provider) first);
- a folder of documents: `.txt`, `.md`, `.jsonl`, `.html` or `.pdf`;
- a clone of this repository. Run every command below from its top directory.

---

## 1. Run the service

### One command

<!-- check: setup-up -->
```bash
sh deploy/install.sh .venv-seek .                # once; needs access to PyPI
export LITELLM_API_KEY=...                       # your provider's key
.venv-seek/bin/pinq-seek up ./my-docs --base-url https://your-provider.example/v1 --model a-model-it-has --price unknown
```

`up` checks the provider, makes an API key for your agent, publishes the folder, and starts the service on
`http://127.0.0.1:8080`. Then it prints what to paste: two `export` lines, the MCP configuration, a Python
snippet and a `curl` line. It runs until you press Ctrl-C.

**Ask your first question.** Open a second terminal in the same directory. Paste the two `export` lines that
`up` printed. Then ask something that your documents answer (the printed snippets have the placeholder
"What do these documents say about ...?" in its place):

```bash
curl -s "$SEEK_URL/v1/seek" -H "Authorization: Bearer $SEEK_API_KEY" \
  -H "Content-Type: application/json" -d '{"need": "How long before parental leave do I tell the HR desk?"}'
```

The reply is JSON. This one, shortened, is from a trial with two small pages about leave and travel. A stand-in took
the place of the models, so it shows the form of a reply and not the quality of the answers:

```json
{
  "run_id": "run_5a59c6cb04a143f4898f2aed32c9c2a4",
  "answer": {
    "text": "Tell the HR desk ten weeks before it starts. [E2]",
    "citation_map": {"E2": "2b975dc5..."}
  },
  "evidence": [
    {
      "id": "2b975dc5...",
      "doc_id": "leave.md#2",
      "title": "leave.md: Parental leave",
      "text": "Parental leave is 20 weeks. Tell the HR desk ten weeks before it starts."
    }
  ],
  "trail": [{"index": 0, "question": "How long before parental leave do I tell the HR desk?"}],
  "open_questions": [],
  "stop_reason": "done"
}
```

`citation_map` leads from a mark in the answer to the `id` of its passage.

**Next:** [connect your agent](#3-connect-your-agent-over-mcp), or read on for the options of `up`.
- Something failed: [section 4](#4-when-something-fails).
- Every setting, its default and its cost: [SEEK_CONTROLS.md](SEEK_CONTROLS.md).
- The Python client: [SEEK_CLIENT.md](SEEK_CLIENT.md). The operator and API guide: [SEEK.md](SEEK.md).
- When Seek helps, and when it does not: [section 6](#6-what-was-measured).

**After you change the documents**, run the same command again. It keeps the key and publishes what changed.
Its files are in `var/seek/`, which git ignores.

**These flags depend on your provider:**
- `--model` is the model's name as the provider lists it. It is used for every role (a role is a job that Seek
  gives to a model, such as asking or answering). Without the flag, `up` tries the names of its default models;
  if the provider does not list them, it stops and prints the names that the provider has.
- `--price unknown` says that you have not told Seek what the model costs. Its calls are then counted in
  `usage.cost_unknown_calls` and not in `cost_usd`. Use `--price free` for a model that costs nothing, or
  set its rates in `PINQ_SEEK_MODEL_PRICES`. A model in the packaged price table needs no flag.
- `--api-key-env NAME` reads the key from another variable, and `--api-key-header NAME` sends it in a
  header of that name instead of `Authorization: Bearer`.

**What else applies to this person.** Add `--format dossier`, and the printed snippets ask for the *dossier*: the
answer, and what else your documents require in the user's situation although nobody asked. On its first run
`up` then also makes an index of whom each passage applies to: one model call per four passages, and it prints
the number of calls before and the cost after ([SEEK_DOSSIER.md](SEEK_DOSSIER.md)).

**Search by meaning.** The search matches words. In a larger folder (roughly a hundred pages or more) it should
also match by meaning, so that a question finds a rule that is written in other words. `up` turns that on by
itself when the package for it is there. The package adds a small model that runs on your machine, downloaded
once (67 MB). To install it: `.venv-seek/bin/python -m pip install fastembed`. `--embed none` keeps it off
([SEEK_HYBRID.md](SEEK_HYBRID.md)).

**An agent that has its own documents.** `pinq-seek up --agent`, with the flags for your provider and no folder, is
for an agent that lends its documents with each request, such as a CUGA agent with its knowledge base
([SEEK_CUGA.md](SEEK_CUGA.md)). Nothing is published or indexed. The caller is named `agent` and has no default
source. Seek may call one more address, where the agent answers its searches: `127.0.0.1:8440`, or the one in
`--agent HOST:PORT` (a `PINQ_SEEK_EGRESS_ALLOW_HOSTS` of your own is kept). It prints the two `export` lines and the
lines of Python for a CUGA application. If the model that would judge is one that did badly in our trial, it says so
and what to set ([SEEK_DOSSIER.md](SEEK_DOSSIER.md#which-model-judges)).

A provider with a different URL for each model needs `PINQ_SEEK_ROLE_BASE_URLS`
([SEEK_CONTROLS.md, Models and the provider](SEEK_CONTROLS.md#models-and-the-provider)).

A running service costs next to nothing while nobody uses it: its readiness check reads the provider's list
of models every minute, which is free, and sends 4 very short completions an hour
([what a request costs](SEEK_CONTROLS.md#what-a-request-costs)).

### Without a key: a stand-in for the provider

`scripts/seek/fake_gateway.py` answers in the place of a model provider, on your machine and at no cost. It copies
the sentence that shares the most words with the question. So it shows you the whole path, and nothing about the
quality of the answers.

```bash
python3 scripts/seek/fake_gateway.py --port 8000      # in a terminal of its own

export LITELLM_API_KEY=any-text
.venv-seek/bin/pinq-seek up ./my-docs --base-url http://127.0.0.1:8000/v1
```

It lists the default models, so `up` needs no `--model` and no `--price`. The `cost_usd` in its replies is computed
from those models' prices; nothing was paid.

### With Docker Compose

<!-- check: setup-docker -->
```bash
cp deploy/seek.env.example deploy/seek.env
$EDITOR deploy/seek.env     # PINQ_SEEK_LLM_BASE_URL, LITELLM_API_KEY, PINQ_SEEK_ANSWER_NONCE_SECRET, and the
                            # model names and prices of your provider (see below)

# a tenant is a caller with its own API key, limits and documents; only the key's sha256 is stored
(umask 077; python3 -c "import secrets; print(secrets.token_urlsafe(32))" > dev.key)
docker compose -f deploy/compose.yaml run --rm -T api tenants add --id dev --key-file /dev/stdin < dev.key

# your documents (.txt, .md, .jsonl, .html, .pdf) as the collection "my-docs", read when a request names no source
docker compose -f deploy/compose.yaml run --rm -v "$PWD/my-docs:/docs:ro" api index /docs --tenant dev --name my-docs --default

docker compose -f deploy/compose.yaml run --rm api doctor     # every check, and how to fix it
docker compose -f deploy/compose.yaml up -d --build
curl -s localhost:8080/readyz                                 # 200 {"ready": true, ..., "profile": "gateway"}
```

The default model names (`openai/aws/...`) are those of the gateway that Seek was measured on. Your provider most
likely has other names. Set `PINQ_SEEK_QUESTIONER_MODEL`, `PINQ_SEEK_DRAFTER_MODEL`, `PINQ_SEEK_ANSWERER_MODEL`,
`PINQ_SEEK_ROUTER_MODEL` and `PINQ_SEEK_MODEL_PRICES` in `deploy/seek.env`; its comments show how. `doctor` names
each one that is missing and the value to set.

The files in `my-docs` must be readable by the image's user (uid 10001), so a mode such as 0600 on
Linux stops `index`.

Right after the service starts, `/readyz` gives no connection and then may answer 503 for a few seconds
(section 4 has the reason). Wait for a 200 before you send traffic. The Kubernetes base does: its readinessProbe
polls `/readyz`. Compose does not: `deploy/compose.yaml` has no healthcheck for `api`, and the
image's own HEALTHCHECK polls `/healthz`, which answers before `/readyz` does. With Compose,
poll `/readyz` yourself.

### Step by step, without Docker

What `up` does, one command at a time. Use this for a service that other people call.

<!-- check: setup-local -->
```bash
sh deploy/install.sh .venv-seek .                # a service-only environment, from the hash-locked requirements
export PINQ_SEEK_PROFILE=gateway
export PINQ_SEEK_LLM_BASE_URL=https://your-provider.example/v1
export LITELLM_API_KEY=...                       # the provider's key
export PINQ_SEEK_ANSWER_NONCE_SECRET="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
export PINQ_SEEK_QUESTIONER_MODEL=a-model-it-has PINQ_SEEK_DRAFTER_MODEL=a-model-it-has
export PINQ_SEEK_ANSWERER_MODEL=a-model-it-has PINQ_SEEK_ROUTER_MODEL=a-model-it-has
export PINQ_SEEK_MODEL_PRICES='{"a-model-it-has": "unknown"}'    # or "free", or its rates

.venv-seek/bin/pinq-seek tenants add --id dev --key-file dev.key --generate-key   # your agent's API key
.venv-seek/bin/pinq-seek index ./my-docs --tenant dev --name my-docs --default    # read it when a request names no source
.venv-seek/bin/pinq-seek doctor
.venv-seek/bin/pinq-seek serve --port 8080
```

The three lines with model names and prices are for a provider of your own. The defaults (`openai/aws/...`) are
the names of the gateway that Seek was measured on, a LiteLLM proxy. A provider's name that has a `/` in it needs
`openai/` in front, here and in the prices. `doctor` names each value that is missing or wrong, and what to set.

`--default` matters for an agent. An agent's tool has two arguments, `need` and `context`, and cannot name
a source. Without a default source every call is refused (422 `no_usable_sources`). To set it later:
`.venv-seek/bin/pinq-seek collections default --tenant dev --name my-docs`.

`deploy/install.sh VENV SOURCE_DIR` is the script the Dockerfile runs. It does four things:
- installs every third-party package from `deploy/requirements.service.lock`, hash-checked and
  without resolving anything;
- installs this project;
- deletes the research-only packages (`pi_eval`, the gold scorer; `pi_run`; `pinq_train`) and
  the `pi` entry point, which the service does not import;
- checks that the API and the CLI import and that those three packages do not, and prints
  `install ok: ...`.

It takes the first Python 3.12 or 3.13 that it finds (`python3`, `python3.13`, `python3.12`, then one that
`uv` installed) unless `PYTHON` names another. With none, it says so and installs nothing:
`uv python install 3.12` gets one. It needs access to PyPI. Do not use `pip install ".[service]"` for a
service: it also installs `pi_eval`, `pi_run` and `pinq_train`, because the wheel holds every package
under `src/`. That command is for development.

`pinq-seek index` reads a directory recursively, or a single file. It makes one document per
`.txt` file, one per Markdown or HTML section, one per `.jsonl` row, and one per PDF page with
text. Hidden paths and symlinks are skipped. The command is deterministic: the same files give
the same collection sha256 (for PDF, with the same pypdf). A file it cannot read stops it, with
nothing published; `--keep-going` publishes the others and names it. `--sync` prints what
changed since the last publish, and `--dry-run` writes nothing. The rules, and
`pinq-seek collections list | show | delete`: [SEEK.md, Tenants and collections](SEEK.md#tenants-and-collections).

`pinq-seek doctor` runs its checks in this order:
- configuration, offline (`--offline` stops here);
- the provider's `/models` listing, which is free;
- with `--probe`, one tiny completion per role. This costs a few tokens, and the output says
  so.

Every failure prints the variable to set. Doctor never prints a key, only the first 8
characters of its sha256.

Set the agent side's variables for the snippets below (any names work except the reserved
`PINQ_SEEK_` prefix). After `up`, paste the two lines it printed instead:

```bash
export SEEK_URL=http://localhost:8080
export SEEK_API_KEY="$(cat dev.key)"
```

---

## 2. Call it over HTTP

A snippet marked *checked* is run by `tests/seek/test_quickstart_docs.py` against a local server, with stand-ins
for the models. So the wiring is tested, and answer quality is not. The snippets ask about a page of the test's
own: put your question in its place.

*checked*

<!-- check: curl -->
```bash
curl -s "$SEEK_URL/v1/seek" \
  -H "Authorization: Bearer $SEEK_API_KEY" -H "Content-Type: application/json" \
  -d '{"need": "How do I configure the gateway profile?"}'
```

Without `sources` the request reads your tenant's default source. To name one instead:

*checked*

<!-- check: python-http -->
```python
import os

import httpx

response = httpx.post(
    f"{os.environ['SEEK_URL']}/v1/seek",
    headers={"Authorization": f"Bearer {os.environ['SEEK_API_KEY']}"},
    json={
        "need": "How do I configure the gateway profile?",
        "sources": [{"type": "hosted", "collection": "my-docs"}],
        "limits": {"deadline_ms": 60000},
    },
    timeout=120,  # a run takes up to its deadline (60 s by default) plus a little
)
response.raise_for_status()
seek = response.json()
print(seek["answer"]["text"])  # with [E1], [E2] ... markers
for item in seek["evidence"]:  # what each marker points to: seek["answer"]["citation_map"]
    print(item["id"], item["doc_id"], item["text"][:80])
```

Other sources work too: an MCP server or an HTTP search API the service may reach. See
`sources` in [SEEK.md](SEEK.md#sources-and-the-read-only-policy).

---

## 3. Connect your agent over MCP

First, if your agent is written in Python and you do not need MCP, use the client. It gives you the tool's
definition and runs the call.

*checked*

<!-- check: python-client -->
```python
import os

# pip install ./clients/python (Python 3.10 or later)
from pinq_seek_client import SeekClient, SeekTool

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as client:
    tool = SeekTool(client)
    definition = tool.spec("openai")  # or "anthropic": pass it to your model's API
    # your model asks for seek_information with these arguments; return this text to it
    print(tool.run({"need": "How do I configure the gateway profile?"}))
```

[SEEK_CLIENT.md](SEEK_CLIENT.md) has the options, typed results and errors, streaming, and adapters for
LangChain, the OpenAI Agents SDK and LlamaIndex.

Over MCP, the service is a server at `$SEEK_URL/mcp` (streamable HTTP, stateless) with one read-only tool,
`seek_information`. The address chooses what the agent sees:
- `?format=citing&listing=agent`, used below: the tool has two arguments, `need` and `context`. The sources
  and limits are yours, so your tenant needs a default source (`--default` above; `up` sets it).
- no parameters: the full tool, with `sources` and `limits`, for a developer's own client. Models often
  fill those in wrongly ([SEEK.md, The agent listing](SEEK.md#the-agent-listing-listingagent)).
- the other parameters: [SEEK_CONTROLS.md](SEEK_CONTROLS.md#parameters-of-the-mcp-address).

A call can take up to the request's deadline (60 s by default). That is longer than several clients'
default tool timeout, so every snippet below raises it.

### Claude Code

```bash
claude mcp add --transport http qd-seek "$SEEK_URL/mcp?format=citing&listing=agent" \
  --header 'Authorization: Bearer ${SEEK_API_KEY}' --scope project
export MCP_TOOL_TIMEOUT=120000     # Claude Code's per-request limit for HTTP servers is 60 s
```

Keep the single quotes around the header. With double quotes the shell puts the key itself into
`.mcp.json`, a file that is meant to be committed.

Or write the `.mcp.json` yourself; it reads the key from the environment. *checked*: the test expands
it and calls the tool with exactly its URL and headers.

<!-- check: mcp-json -->
```json
{
  "mcpServers": {
    "qd-seek": {
      "type": "http",
      "url": "${SEEK_URL:-http://localhost:8080}/mcp?format=citing&listing=agent",
      "headers": {"Authorization": "Bearer ${SEEK_API_KEY}"},
      "timeout": 120000
    }
  }
}
```

### Claude Desktop

Claude Desktop reaches remote MCP servers as **custom connectors**, and they connect from
Anthropic's side. So the service must be reachable at a public HTTPS URL, for example behind
your ingress (see [SEEK.md, Deployment](SEEK.md#deployment)). To add it:

1. Open Settings > Connectors > Add custom connector.
2. Set the URL to `https://seek.your-domain.example/mcp?format=citing&listing=agent`.
3. Under Request headers, add a Custom header `Authorization` with the value
   `Bearer <your tenant key>`.

A `localhost` server cannot be added this way. Third-party stdio bridges exist (for example
`npx mcp-remote <url> --header "Authorization:Bearer <key>"`), but they are not documented by
Anthropic and were not tested here.

### Any MCP client from Python (the `mcp` SDK)

`pip install mcp` installs version 2 today. *checked*, by an interpreter that has that version:

<!-- check: mcp-python-2 -->
```python
import asyncio
import os

import httpx2  # installed with mcp 2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

URL = f"{os.environ['SEEK_URL']}/mcp?format=citing&listing=agent"
HEADERS = {"Authorization": f"Bearer {os.environ['SEEK_API_KEY']}"}


async def seek(need: str) -> dict:
    async with httpx2.AsyncClient(headers=HEADERS, timeout=120) as http:
        transport = streamable_http_client(URL, http_client=http)
        async with Client(transport, read_timeout_seconds=120) as client:
            result = await client.call_tool("seek_information", {"need": need})
            if result.is_error:
                raise RuntimeError(result.content[0].text)  # the JSON error object
            return result.structured_content  # a SeekResponse


answer = asyncio.run(seek("How do I configure the gateway profile?"))
print(answer["answer"]["text"])
```

With version 1 (`mcp<2`), which has other names for the same things. *checked*:

<!-- check: mcp-python-1 -->
```python
import asyncio
import os

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

URL = f"{os.environ['SEEK_URL']}/mcp?format=citing&listing=agent"
HEADERS = {"Authorization": f"Bearer {os.environ['SEEK_API_KEY']}"}


async def seek(need: str) -> dict:
    async with streamablehttp_client(URL, headers=HEADERS) as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool("seek_information", {"need": need})
            if result.isError:
                raise RuntimeError(result.content[0].text)  # the JSON error object
            return result.structuredContent  # a SeekResponse


answer = asyncio.run(seek("How do I configure the gateway profile?"))
print(answer["answer"]["text"])
```

### OpenAI Agents SDK

*checked* (MCP part only): the test runs this code with `Runner.run` replaced by a direct
call of the tool through `seek`, so it checks the server connection and its timeouts without
a model call. The agent's own model is not called.

<!-- check: openai-agents -->
```python
import asyncio
import os

from agents import Agent, Runner
from agents.mcp import MCPServerStreamableHttp


async def main() -> None:
    async with MCPServerStreamableHttp(
        name="qd-seek",
        params={
            "url": f"{os.environ['SEEK_URL']}/mcp?format=citing&listing=agent",
            "headers": {"Authorization": f"Bearer {os.environ['SEEK_API_KEY']}"},
            "timeout": 30,
            "sse_read_timeout": 300,
        },
        client_session_timeout_seconds=120,  # the SDK's default (5 s) cuts every seek short
        cache_tools_list=True,
        # use_structured_content=True would show the model the whole SeekResponse (the
        # evidence too) instead of the short text summary: more tokens
    ) as seek:
        agent = Agent(
            name="researcher",
            instructions=(
                "Before answering, call seek_information with the user's question. Answer from "
                "its evidence and keep its [E#] citations."
            ),
            mcp_servers=[seek],
        )
        result = await Runner.run(agent, "How do I configure the gateway profile?")
        print(result.final_output)


asyncio.run(main())
```

### LangChain / LangGraph (`langchain-mcp-adapters`)

*checked* (MCP part only): the test replaces `create_react_agent` and calls the loaded
`seek_information` tool directly. The LLM is not called.

<!-- check: langchain -->
```python
import asyncio
import os
from datetime import timedelta

from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent


async def main() -> None:
    client = MultiServerMCPClient(
        {
            "qd-seek": {
                "transport": "streamable_http",
                "url": f"{os.environ['SEEK_URL']}/mcp?format=citing&listing=agent",
                "headers": {"Authorization": f"Bearer {os.environ['SEEK_API_KEY']}"},
                "timeout": timedelta(seconds=30),
                "sse_read_timeout": timedelta(seconds=300),
            }
        }
    )
    tools = await client.get_tools()  # [seek_information]
    agent = create_react_agent("openai:gpt-4.1-mini", tools)
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": "How do I configure the gateway profile?"}]}
    )
    print(result["messages"][-1].content)


asyncio.run(main())
```

---

## 4. When something fails

In this table `pinq-seek` stands for `.venv-seek/bin/pinq-seek` or, with Docker Compose, for
`docker compose -f deploy/compose.yaml run --rm api`.

| symptom | cause | fix |
|---|---|---|
| `install.sh: Q&D Seek needs Python 3.12 or 3.13` | the machine's `python3` is another version | `uv python install 3.12`, then the same command; or `PYTHON=/path/to/python3.12 sh deploy/install.sh .venv-seek .` |
| `no price for <model>` | the packaged price table does not have it, and its calls would count as USD 0 | `--price unknown` or `--price free` with `up`; else `PINQ_SEEK_MODEL_PRICES` ([SEEK_CONTROLS.md](SEEK_CONTROLS.md#models-and-the-provider)) |
| `doctor`: `... cannot be sent` or `is sent as ...` | the model's name has a `/`, and the part before it is read as a protocol | the value that `doctor` prints: the provider's name with `openai/` in front |
| 422 `no_usable_sources`, or the agent says that your documents do not cover anything | the tenant has no default source, and an agent's tool cannot name one | `pinq-seek collections default --tenant dev --name my-docs` |
| `port 8080 on 127.0.0.1 is in use` | another program, often an earlier `serve` | `--port 8081`, or stop the other one |
| 422 `limits` | `limits.deadline_ms` is not above the server's floor (12000) | a longer deadline; the default is 60000 |
| `ImportError: cannot import name 'streamablehttp_client'` | your `mcp` package is version 2 | the version 2 snippet in section 3 |
| `doctor`: `TLS: ... CERTIFICATE_VERIFY_FAILED` | the gateway's certificate chains to a CA your Python does not trust (a corporate proxy) | `cat "$(python3 -m certifi)" corp-ca.pem > ca-bundle.pem; export SSL_CERT_FILE=$PWD/ca-bundle.pem`. Inside Docker, mount the bundle and set `SSL_CERT_FILE` in `deploy/seek.env`. litellm (the model roles) and httpx (probe, sources) both read `SSL_CERT_FILE`; litellm ignores `SSL_CERT_DIR` and `REQUESTS_CA_BUNDLE`, and silently ignores an `SSL_CERT_FILE` that names no file |
| `doctor`: `key rejected (HTTP 401, token_not_found_in_db ...)` | the gateway does not know the key (revoked, mistyped, another gateway's) | a valid key in `LITELLM_API_KEY` (or the variable `PINQ_SEEK_LLM_API_KEY_ENV` names); the row shows the key's sha256 prefix, so you can tell which key was used |
| `doctor`: `the gateway's own infrastructure failed (HTTP 401 ...)` | the gateway's database or connector, not your key | retry later |
| `doctor`: `listed questioner ... is not listed` | the gateway does not serve that model name | set `PINQ_SEEK_QUESTIONER_MODEL` (and the other role models) to names the gateway serves; `doctor --probe` confirms |
| `/readyz` 503 with `"reason": "the questioner probe has not run yet"` | the service just started: `/healthz` answers before the first readiness probe has finished, and the probe takes a few seconds. This is normal | nothing: it turns 200 by itself. Send traffic only after it does (the Kubernetes base's readinessProbe waits for it; Compose does not) |
| `/readyz` 503 with any other `reason` | the readiness probe ran and failed, or the run store is not writable; for a failed probe, `reason` names the failing role | `pinq-seek doctor --probe` |
| a request 403 `forbidden` naming a collection | the tenant does not have that collection enabled | `pinq-seek index ... --tenant <that tenant>` |
| the agent's tool call times out at 5 s, 30 s or 60 s | the client's default tool timeout | raise it as in the snippets above |

---

## 5. The trained Questioner instead (`selfhosted`, a GPU)

The *Questioner* is the role that decides what to ask next. By default it is a prompted model of your provider.
With `PINQ_SEEK_PROFILE=selfhosted` it is the paper's trained model, which you serve with vLLM on a GPU. The other
roles stay at your provider. [Section 6](#6-what-was-measured) compares the two.

The trained model is Qwen3-8B with a LoRA adapter (a small file of extra weights). The default is the adapter that
Seek was measured with:
- name `qwen3-8b-dpo-stacked-notdone-both-s1` (seed 1);
- `sha256(adapter_model.safetensors)` =
  `c33d3e6e0b7fd666ef99f102e4714849367d55dcbbfc3862a906caf3ec59f5b0`;
- published on Hugging Face as `dolev31/ProactiveInquirer-Qwen3-8B`, with seed 1 at the
  repository root.

This section is not executed by the test, because it needs a GPU and a download.

```bash
# 1. The adapter files at the repository root (seed 1).
python3 -m venv .venv-hf && .venv-hf/bin/python -m pip install huggingface_hub
.venv-hf/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('dolev31/ProactiveInquirer-Qwen3-8B', local_dir='hf-adapter', allow_patterns=['adapter_config.json', 'adapter_model.safetensors'])"

# 2. The bytes must be the measured adapter's. Stop here if this check fails.
export QUESTIONER_ADAPTER_SHA=c33d3e6e0b7fd666ef99f102e4714849367d55dcbbfc3862a906caf3ec59f5b0  # pragma: allowlist secret
echo "$QUESTIONER_ADAPTER_SHA  hf-adapter/adapter_model.safetensors" | shasum -a 256 -c

# 3. Put it under a directory named <served-name>-<sha>. vLLM reports that path, and the
#    readiness probe and doctor look for the sha in it.
D=deploy/adapters/qwen3-8b-dpo-stacked-notdone-both-s1-$QUESTIONER_ADAPTER_SHA
mkdir -p "$D" && cp hf-adapter/adapter_config.json hf-adapter/adapter_model.safetensors "$D"/

# 4a. With Docker Compose: the API plus vLLM, which serves Qwen3-8B with the LoRA. Uncomment the `deploy:`
#     block of deploy/compose.selfhosted.yaml first: it gives vLLM the GPU.
docker compose -f deploy/compose.yaml -f deploy/compose.selfhosted.yaml up -d --build

# 4b. Or vLLM yourself (pip install vllm, on the machine with the GPU), with the arguments that the compose file
#     and the Kubernetes base use too.
vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b-base \
  --enable-lora --max-lora-rank 32 --max-model-len 32768 \
  --lora-modules qwen3-8b-dpo-stacked-notdone-both-s1=$PWD/$D
unset PINQ_SEEK_QUESTIONER_MODEL    # if you set it in section 1: the profile names the trained model
export PINQ_SEEK_PROFILE=selfhosted PINQ_SEEK_QUESTIONER_BASE_URL=http://localhost:8000/v1
.venv-seek/bin/pinq-seek doctor     # then `serve`, with the other variables of section 1
```

**What `doctor` verifies about the adapter, and what it does not.** The selfhosted profile
sets `PINQ_SEEK_QUESTIONER_ADAPTER_SHA` to the measured sha. Doctor reads vLLM's
`/v1/models`, which is free, and checks two things:
- that vLLM serves `qwen3-8b-dpo-stacked-notdone-both-s1`;
- that the entry vLLM reports for it contains that sha.

vLLM reports the adapter's directory path, so this checks the name of the served path, not
the bytes. The readiness probe makes the same check. The bytes are checked by step 2, and on
Kubernetes by the base's init container, which runs `sha256sum -c` before vLLM starts.
`doctor --probe` also sends one tiny completion to the Questioner. It checks that thinking is
off, which is how the adapter was trained.

If you serve another adapter, set `PINQ_SEEK_QUESTIONER_MODEL` to its served name. The
measured sha is then not applied; set `PINQ_SEEK_QUESTIONER_ADAPTER_SHA` to the new adapter's
sha.

---

## 6. What was measured

[SEEK_RESULTS.md](SEEK_RESULTS.md) has every number, with its limits and the negative results. This is what you need
in order to choose. The runs are from November and December 2026. A number in brackets is a 95% interval; "open" means
that the interval includes zero.

**The models that were measured** are the defaults of `PINQ_SEEK_PROFILE=gateway`, all at one provider:
- the Questioner is Claude Haiku 5.5, prompted, with JSON mode, one second try after a malformed reply, and low
  reasoning effort;
- the Drafter, which keeps a running draft, and the Answerer are gpt-oss-120b at low effort.

With `--model` your own model has every role. These numbers do not cover it.

**Against one search with the same question, Seek answers more.** Right answers, Seek minus plain retrieval, on 200
tasks and two seeds of each benchmark: +0.238 [+0.183, +0.295] on MuSiQue, +0.155 [+0.090, +0.218] on StrategyQA,
+0.278 [+0.210, +0.348] on 2WikiMultiHopQA. With as many documents for the plain retrieval as Seek gathered: +0.155
[+0.103, +0.210], +0.105 [+0.045, +0.165], +0.205 [+0.138, +0.273].

**Against an agent that already searches for itself, Seek mostly gains nothing on such questions, and some agents do
worse.** The agents used the MCP address of section 3 (`format=citing`). On 2WikiMultiHopQA (200 tasks) one of four
agents did better with Seek than with its own search (qwen3-next, +0.075 [+0.005, +0.135]), two did worse
(gpt-oss-120b, -0.065 [-0.125, -0.020], and Claude Haiku 5.5, -0.070 [-0.130, -0.025]), and gpt-5-mini is open. On
StrategyQA (181 tasks) two of five did worse and three are open.

**Against an agent with no search at all, Seek gains a lot** where the answer must be looked up: +0.220 to +0.650 on
2WikiMultiHopQA, for each of the four agents.

**The trained Questioner against the prompted one.** Prompted Claude Haiku 5.5 tied with the trained Questioner or beat
it on StrategyQA and 2WikiMultiHopQA, and gathered less of the needed evidence on MuSiQue.

So give Seek to an agent that has no good search of its own, or for what an agent would not think to look up. For the
second there is the dossier, which has its own measurements: [SEEK_DOSSIER.md](SEEK_DOSSIER.md).

To measure your own deployment: [SEEK_EVALUATION.md](SEEK_EVALUATION.md).
