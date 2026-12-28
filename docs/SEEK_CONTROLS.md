# Q&D Seek: every control on one page

What you can set, its default, where you set it, and what it costs. To run the service first, use
[SEEK_QUICKSTART.md](SEEK_QUICKSTART.md). The reasons behind a setting are in [SEEK.md](SEEK.md), and what was
measured is in [SEEK_RESULTS.md](SEEK_RESULTS.md). `tests/seek/test_controls_page.py` compares this page with
the code: a control without a row here, or with another default, fails the test.

Four names of roles come up often. A role is a job that Seek gives to a model. The *Questioner* decides what to ask
next, the *Drafter* keeps a running draft of what is known, the *Answerer* writes the answer, and the *router*
chooses the tool of a source that has several.

- [Where a control is set](#where-a-control-is-set)
- [The choices most people make](#the-choices-most-people-make)
- [What a request costs](#what-a-request-costs)
- [Models and the provider](#models-and-the-provider)
- [Fields of a request](#fields-of-a-request)
- [Parameters of the MCP address](#parameters-of-the-mcp-address)
- [A tenant](#a-tenant)
- [Commands](#commands)
- [The Python client](#the-python-client)
- [What it records](#what-it-records)
- [Settings of the service](#settings-of-the-service)

## Where a control is set

| who sets it | where | when it takes effect |
|---|---|---|
| the operator of the service | environment variables, `PINQ_SEEK_<NAME>`; a list or a mapping is JSON, in single quotes in a shell | at the next start |
| the operator, per caller | the tenants file, through `pinq-seek tenants` and `pinq-seek collections` | within about a second |
| the developer, over HTTP | the fields of each request | that request |
| the developer, over MCP | the address the client connects to: `/mcp?format=citing&listing=agent` | that connection |
| the developer, in Python | arguments of `SeekClient`, `SeekTool` and `mcp_config` | that object |

The agent's model sets only `need` and `context` when the address has `listing=agent`, or when the
tool comes from the Python client. An unknown variable, field, parameter or flag is refused; it is
never ignored. No `.env` file is read.

## The choices most people make

| choice | default | over HTTP | over MCP | in the Python tool | cost |
|---|---|---|---|---|---|
| what to read when the caller names no source | nothing: the request is refused | `sources` | the tenant's default source (`pinq-seek index --default`) | the tenant's default source | nothing |
| an answer with citations, quoted findings, passages only, or an answer with what else applies | `citing` | `want.format` | `?format=` | `answer_format=` | `evidence` saves the answer call; `dossier` makes 2 calls instead of it |
| find the rules that a person's situation brings them under | off | `want.format` `dossier`, over a collection published with `--applies-to` | `?format=dossier` | `answer_format="dossier"` | the index: one call per 4 passages, once |
| the documents that the evidence names | off | `want.linked` | `?linked=on` | `linked=True` | up to 12 searches, no model call |
| questions the caller did not ask (`also_needed`) | off | `want.anticipate` | `?anticipate=on` | none | up to 2 model calls and 3 more questions' searches |
| how long a request may take | 60 s | `limits.deadline_ms` | the server's default | `limits=` | a longer one can ask more questions |
| how many questions it may ask | 8 | `limits.max_questions` | the server's default | `limits=` | about 3 model calls each |
| the most money one request may spend | USD 1 | `limits.max_cost_usd` | the tenant's `max_cost_usd` | `limits=` | none |

## What a request costs

A run asks questions one at a time. Each question is one Questioner call, one search, and one or two
drafter calls. The run ends with one Questioner call that says stop, and one answer call. A run that
asks one question therefore makes 5 model calls. Three things add calls:
- `context`: the service asks one question of its own first (up to 2 drafter calls, no Questioner
  call). `CONTEXT_GROUNDING=false` turns it off.
- a source with tools other than search: one router call per question. `ROUTER_CALLS=0` turns it off.
- a reply that cannot be read: one more call for that Questioner reply. An answer whose citations are
  wrong: one more answer call.

`usage` in every response has the calls' tokens per role, `cost_usd`, `cost_unknown_calls` and the time
of each stage.

**A service that nobody calls costs next to nothing.** Its readiness check has two parts:
- Every `PROBE_INTERVAL_S` (60 s) it reads the provider's list of models, which is free. An outage, a
  rejected key or a model that is no longer listed shows there.
- It sends one very short completion to each role (Questioner, drafter, answerer, router) at the start,
  when that list changes, after a request whose model call failed or was cut, and otherwise every
  `PROBE_COMPLETION_INTERVAL_S` (one hour): 96 calls a day. They are in no response's `usage`.

Only the completions decide what `/readyz` says. While they fail they are repeated, first after 5 s and
in the end every `PROBE_INTERVAL_S`. So `/readyz` turns to 503 within about 70 s of an outage (later when
the provider hangs instead of refusing). What the list does not show, such as a key whose budget is used up,
is noticed soon after the first request that meets it, or within the hour. `PROBE_COMPLETION_INTERVAL_S=86400` makes 4 calls a day; `60` calls the models every
minute (5,760 calls a day).

## Models and the provider

Any provider with an OpenAI-compatible URL works. `pinq-seek up` has a flag for each of the common
cases; `serve` reads the variables.

| your provider | set |
|---|---|
| one URL, key as a bearer token | `PINQ_SEEK_LLM_BASE_URL`, and the key in `LITELLM_API_KEY` or in the variable that `PINQ_SEEK_LLM_API_KEY_ENV` names |
| the key in a header of its own | also `PINQ_SEEK_LLM_API_KEY_HEADER=X-Api-Key` (the header's name, not the key) |
| a URL per model | `PINQ_SEEK_ROLE_BASE_URLS='{"questioner": "https://.../v1", "drafter": "https://.../v1"}'`; a role that is not named uses `PINQ_SEEK_LLM_BASE_URL` |

The roles are `questioner`, `drafter`, `answerer` and `router`, and, only when a mode needs them,
`attributor`, `anticipator`, `reader`, `planner`, `screener` and `assessor`. The first three use the answerer's model
and URL unless you give them their own. The last three are the `dossier` format's: the
planner and the assessor use the Questioner's, or the answerer's when you serve the Questioner yourself, and
the screener uses the assessor's. Their backup model (`DOSSIER_BACKUP_MODEL`) runs as
`planner_backup`, `screener_backup` and `assessor_backup`, at the answerer's URL when it is the answerer's model. The gateway key goes to every URL in `ROLE_BASE_URLS`.

**A model's name.** A name without a `/` is sent as it is. In a name with a `/`, the part before the
first `/` is the protocol and is not sent. For a provider that lists `Qwen/Qwen3-8B`, set
`openai/Qwen/Qwen3-8B`. `pinq-seek up --model` takes the name as the provider lists it, and
`pinq-seek doctor` prints the value to set when a name would not arrive whole.

**A model that thinks unless it is told not to.** Several open models do (DeepSeek, GLM, Qwen3.5), and the
steps that read many passages then take a minute where they could take ten seconds. A reasoning effort of
`none` sends nothing, so say it the way that your provider reads it:

```bash
export PINQ_SEEK_MODEL_EXTRA_BODY='{"openai/deepseek-4-1-flash": {"reasoning_effort": "none"},
  "openai/Qwen/Qwen3.5-9B": {"chat_template_kwargs": {"enable_thinking": false}}}'
```

The fields go with every request to that model, over the reasoning effort of the step.
They are stored with each run (`seek_model_extra_body`), so put no secret in them.
`usage.tokens_by_role` in a reply shows what it saves.

**A model's price.** `serve` does not start with a model that has no price, because its calls would
count as USD 0. The packaged table has the models that were measured. For any other model, use one of:

| what you know | set |
|---|---|
| it costs nothing | `PINQ_SEEK_MODEL_PRICES='{"my-model": "free"}'` |
| you do not know the price | `PINQ_SEEK_MODEL_PRICES='{"my-model": "unknown"}'` |
| the price, in USD per million tokens | `PINQ_SEEK_MODEL_PRICES='{"my-model": {"input": 0.5, "output": 2, "cached_input": 0.1}}'` |
| prices for many models | `PINQ_SEEK_PRICE_TABLE=/path/to/prices.json`: `{"version": "mine", "models": {"my-model": {"input": 0.5, "cached_input": 0.1, "output": 2}}}` |

- With `"unknown"`, the calls are left out of `cost_usd`, counted in `cost_unknown_calls`, and named in
  a warning. `max_cost_usd` cannot stop a run on calls whose price is `"free"` or `"unknown"`.
- `cached_input` left out of `MODEL_PRICES` is billed as `input`. Left out of a price table, it counts
  as 0: write it there.
- The key of a price is the model's name as you set it, with its protocol (`openai/Qwen/Qwen3-8B`).

## Fields of a request

The body of `POST /v1/seek` and `POST /v1/seek/stream`, and the arguments of the full MCP tool. Over MCP
`want.format`, `want.brief_rule`, `want.anticipate` and `want.linked` are refused as arguments: the
address sets them.

| field | default | what it does | cost |
|---|---|---|---|
| `need` | `required` | what to find out; 1 to 4,000 characters | the run |
| `context` | `""` | what the caller knows or is doing; up to 16,000 characters; never obeyed as an instruction | one more question, and its text in the prompts |
| `sources` | the tenant's default sources | 1 to 8 places to read: `hosted`, `http` or `mcp` ([SEEK.md, Sources](SEEK.md#sources-and-the-read-only-policy)) | searches |
| `idempotency_key` | `none` | the same key and body give the stored result, not a second run | none; it saves a repeated run |
| `draft` | `none` | `dossier` only: a reply about to go out, `{"text": ..., "mode": "review"}`, up to 16,000 characters; the result's `left_out` says which points it leaves out ([SEEK_DOSSIER.md, A draft reply](SEEK_DOSSIER.md#a-draft-reply)). `mode` `questions` decides first whether to look at all. `ask` makes two calls of its own and gives points but no answer; the CUGA client uses it. Not listed as an argument over MCP | one more model call; with `questions` two, or that first one alone when there is nothing to ask |
| `want.answer_style` | `short` | `short`, `paragraph` or `list` | none |
| `want.max_words` | `60` | 1 to 400; the longest answer (`dossier`: only when the request names it) | output tokens |
| `want.include_evidence` | `true` | `false` leaves the evidence text out of the response; the stored run keeps it | none |
| `want.format` | `none` | `citing`, `brief`, `evidence` or `dossier`; unset is the server's `ANSWERER_MODE` | `evidence` saves the answer call; `dossier` makes 2 calls instead of it |
| `want.brief_rule` | `none` | `strict` or `best`, for `brief` only; unset is the server's `BRIEF_ANSWER_RULE` | none |
| `want.anticipate` | `none` | `on` adds `also_needed`; unset is off; `control` is for measurements only | up to 2 model calls and 3 questions' searches; in our measurements 4.0 to 4.6 s on top of the run |
| `want.linked` | `none` | `on` adds `linked`, the documents the evidence names; unset is off | up to 12 searches, no model call |
| `limits.max_questions` | `DEFAULT_MAX_QUESTIONS` (8) | 1 to 16 questions | about 3 model calls each |
| `limits.max_tool_calls` | twice the questions | 1 to 64 searches and tool calls in the run | searches |
| `limits.deadline_ms` | `DEFAULT_DEADLINE_MS` (60000) | 2,000 to 300,000, and more than the server's floor (12,000 by default) | time |
| `limits.max_cost_usd` | the tenant's `max_cost_usd` | the run asks no more questions once this is spent; the answer comes on top | none |

On StrategyQA and 2WikiMultiHopQA, two public question sets, `also_needed` was not shown to help an agent, and `linked`
was not run. What is known of `linked` is in [SEEK_LINKED.md](SEEK_LINKED.md#what-was-measured).

`linked` finds a document by its exact title or id. A Markdown or HTML section that `pinq-seek index`
published has the title `<path>: <heading>`, so a sentence such as "see Refund Policy" does not find
the section `refunds.md: Refund Policy`: the link comes back `not_found`. It works for collections whose
titles are the names your documents use, such as a JSONL file with a `title` per row.

## Parameters of the MCP address

`https://seek.example.com/mcp?format=citing&listing=agent&linked=on`, in any order. An unknown
parameter is refused.

| parameter | default | what it does | cost |
|---|---|---|---|
| `format` | the server's `ANSWERER_MODE` | as `want.format` | as `want.format` |
| `rule` | the server's `BRIEF_ANSWER_RULE` | as `want.brief_rule` | none |
| `listing` | the full tool (6 arguments) | `agent` lists `need` and `context` only, so the model cannot name sources or limits; the tenant then needs a default source | none; a shorter tool definition in the agent's prompt |
| `anticipate` | off | as `want.anticipate` | as `want.anticipate` |
| `linked` | off | as `want.linked` | as `want.linked` |
| `context` | off | `user` words the tool's `context` argument as the user's situation ([SEEK.md](SEEK.md#context-guidance-contextuser-opt-in)) | none |

## A tenant

A tenant is one caller: a key, the collections it may read, and its limits. They are in the tenants file
(`PINQ_SEEK_TENANTS_FILE`), which is a secret.

| field | default | set with | cost |
|---|---|---|---|
| `id` | required | `tenants add --id` | none |
| `key_sha256` | required | `tenants add --key-file`; the key itself is not stored | none |
| `collections` | none | `index` and `collections register` add to it | none |
| `default_sources` | none | `index --default`, `collections default`; edit the file for a URL source | none |
| `rpm` | `60` | `tenants add --rpm`: requests per minute; past it, HTTP 429 | none |
| `max_cost_usd` | `1.0` | `tenants add --max-cost-usd`: per request, when the request names no limit; `null` in the file is no limit | none |

## Commands

`pinq-seek <command> --help` prints the same flags. "Free" means no model call.

| command | flags | what it does | cost |
|---|---|---|---|
| `up` | `--base-url`, `--api-key-env`, `--api-key-header`, `--model`, `--price`, `--format` (`citing`), `--embed` (`auto`), `--name`, `--tenant` (`local`; `agent` with `--agent`), `--port` (8080), `--keep-going`, `--log-level` (`warning`), `--agent [HOST:PORT]` (`127.0.0.1:8440`) | from a folder and a key to a running local service, and the snippets to paste. With `--agent` there is no folder: the service is for an agent that lends its own documents with each request; it publishes nothing, adds HOST:PORT to the egress allowlist unless `EGRESS_ALLOW_HOSTS` is set, and prints what a CUGA application needs. `--format` (then `dossier` only), `--name`, `--embed` and `--keep-going` are about a folder. `--embed auto` also searches a larger folder by meaning, when fastembed is installed ([SEEK_HYBRID.md](SEEK_HYBRID.md)) | that of a running service; `--format dossier` also calls a model once per 4 passages; `--embed` with `litellm:` calls an embedding model |
| `serve` | `--host` (127.0.0.1), `--port` (8080), `--log-level` (`info`), `--llm-log-level` (`warning`) | runs the service | next to nothing until a request comes (above) |
| `doctor` | `--offline`, `--probe` | checks the configuration and names each fix | free; `--probe` sends short completions |
| `probe` | none | runs the readiness check once | 4 short completions |
| `index` | `--tenant`, `--name`, `--sync`, `--dry-run`, `--default`, `--embed`, `--applies-to`, `--applies-max-usd`, `--keep-going` | publishes a folder or file as a collection | free; `--embed` with `litellm:` calls an embedding model; `--applies-to` calls a model once per 4 passages |
| `collections register` | `--tenant`, `--name`, `--file` | publishes a JSONL file | free |
| `collections list` | `--tenant` | what is published and who may read it | free |
| `collections show` | `--tenant`, `--name` | one collection's record | free |
| `collections default` | `--tenant`, `--name`, `--remove` | reads it when a request names no source | free |
| `collections delete` | `--tenant`, `--name`, `--yes` | deletes it; without `--yes` it only lists | free |
| `tenants add` | `--id`, `--key-file`, `--generate-key`, `--rpm`, `--max-cost-usd` | adds a caller | free |
| `tenants rotate-key` | `--id`, `--key-file` | replaces a caller's key | free |
| `tenants remove` | `--id` | removes a caller; its runs and collections stay | free |

## The Python client

`pip install ./clients/python`; the reference is [SEEK_CLIENT.md](SEEK_CLIENT.md). The first eight rows
are arguments of `SeekClient` and `AsyncSeekClient`. The next seven are arguments of `SeekTool`. The last
four are arguments of `mcp_config`, which also takes `base_url`, `answer_format`, `brief_rule` and `linked`.

| option | default | what it does | cost |
|---|---|---|---|
| `base_url` | required | the service's address (`mcp_config` takes it too) | none |
| `api_key` | required | the tenant's key | none |
| `timeout` | `30` | seconds for the calls that are not a seek | none |
| `connect_timeout` | `10` | seconds to connect | none |
| `retry` | 4 attempts | `RetryPolicy(...)` or `NO_RETRY`; a retry returns the first run, not a second one | none |
| `default_deadline_ms` | `60000` | the deadline the client expects when a request names none; set it if the server's differs | none |
| `deadline_grace_s` | `35` | seconds it waits past the deadline | none |
| `transport` | none | an httpx transport | none |
| `async_client` | none | an `AsyncSeekClient` for native `await` | none |
| `answer_format` | `citing` | `citing`, `brief`, `evidence` or `dossier` | as `want.format` |
| `brief_rule` | none | `strict` or `best`; required with `brief` | none |
| `questioner` | `prompted` | what the tool's description says asks the questions; `trained` for the `selfhosted` profile | none |
| `linked` | `false` | as `want.linked` | as `want.linked` |
| `limits` | none | the `limits` of every call | as `limits` |
| `raise_errors` | `false` | raise an error instead of returning its text to the agent | none |
| `api_key_env` | `SEEK_API_KEY` | `mcp_config`: the variable that holds the key | none |
| `name` | `qd-seek` | `mcp_config`: the server's name in the file | none |
| `agent_listing` | `true` | `mcp_config`: `listing=agent` | none |
| `timeout_ms` | `120000` | `mcp_config`: the client's limit for one call | none |

## What it records

| what | where | control |
|---|---|---|
| logs | standard error | `--log-level` (`info` has one line per run, with its id, tenant, stop reason, questions and time, and one per HTTP request). A run that a failed model call stopped, or cut short, has a line with the role and the error; `debug` adds the traceback. Keys and URL queries are removed from every line. `--llm-log-level info` adds the model library's own lines, 3 per model call |
| metrics | `GET /metrics`, Prometheus | always on; with `METRICS_TOKEN` set, a request needs that bearer token ([SEEK.md, Metrics](SEEK.md#metrics-and-alerts)) |
| runs | files under `RUNSTORE_DIR`; `GET /v1/runs/{run_id}` reads one | kept `RUN_TTL_S` (30 days); they hold the need, the context and the evidence text |
| readiness | `GET /readyz` | `PROBE_INTERVAL_S`, `PROBE_COMPLETION_INTERVAL_S` ([what it costs](#what-a-request-costs)) |

There is no tracing: the service has no OpenTelemetry or other trace exporter. A stored run has the
question trail, every model call's tokens and time, and the time of each stage.

No key is written to any of these. Neither is a source's header value.

## Settings of the service

Each is the environment variable `PINQ_SEEK_<NAME>`. A "none" under cost means that it changes no model
call. [SEEK.md, Configuration reference](SEEK.md#configuration-reference) has the detail.

### Models and calls

| setting | default | what it does | cost |
|---|---|---|---|
| `PROFILE` | `custom` | `gateway` (an API key only) or `selfhosted` (the trained Questioner on your GPU) sets every role's defaults; your own variables win | the models it names |
| `LLM_BASE_URL` | `""` | the provider's OpenAI-compatible URL | none |
| `LLM_API_KEY_ENV` | `LITELLM_API_KEY` | the NAME of the variable that holds the key | none |
| `LLM_API_KEY_HEADER` | `""` | the header that carries the key; empty is `Authorization: Bearer` | none |
| `ROLE_BASE_URLS` | `{}` | JSON, role to URL, for a provider with a URL per model | none |
| `MODEL_PRICES` | `{}` | JSON, model to `"free"`, `"unknown"` or its rates | none; decides `cost_usd` |
| `MODEL_EXTRA_BODY` | `{}` | JSON, model to the fields that each request to it carries as well | what the fields change |
| `PRICE_TABLE` | `""` | a price table file; empty is the packaged one | none; decides `cost_usd` |
| `SELF_HOSTED_MODELS` | `[]` | JSON list; the Questioner you serve yourself, priced at 0 | your GPU |
| `QUESTIONER_MODEL` | `""` | the model that asks the questions; a profile sets it | one call per question, and one to stop |
| `QUESTIONER_BASE_URL` | `""` | your own server for a self-hosted Questioner | none |
| `QUESTIONER_API_KEY_ENV` | `""` | the NAME of the variable with that server's key | none |
| `QUESTIONER_ADAPTER_SHA` | `""` | refuse to be ready unless that server names this adapter | none |
| `QUESTIONER_REASONING_EFFORT` | `auto` | `none`, `low`, `medium` or `high`; `auto` is `low` on a gateway | output tokens and time |
| `QUESTIONER_JSON_MODE` | `auto` | ask the provider for JSON replies; `auto` is on for a gateway; set `off` if yours refuses it | none |
| `QUESTIONER_REASK` | `true` | ask again once when the reply cannot be read | one call, when it happens |
| `DRAFTER_MODEL` | `openai/aws/gpt-oss-120b` | keeps the running draft | up to 2 calls per question |
| `DRAFTER_REASONING_EFFORT` | `low` | as the Questioner's; `none` sends nothing | output tokens and time |
| `OVERLAP_DRAFTER` | `false` | send a question's two drafter calls together | none; no time saving was shown |
| `ANSWERER_MODEL` | `openai/aws/gpt-oss-120b` | writes the answer | one call, two with a repair |
| `ANSWERER_REASONING_EFFORT` | `low` | as above | output tokens and time |
| `ROUTER_MODEL` | `openai/aws/gpt-oss-120b` | chooses calls of tools that are not search tools | see `ROUTER_CALLS` |
| `ROUTER_REASONING_EFFORT` | `none` | as above | output tokens and time |
| `ROUTER_CALLS` | `1` | tool calls it may propose per question; 0 turns it off | one call per question, with such a source |
| `LLM_TIMEOUT_S` | `25` | seconds for one attempt of a model call | time |
| `LLM_MAX_ATTEMPTS` | `2` | attempts per model call | a retried call may be billed twice |
| `LLM_RETRY_INITIAL_WAIT_S` | `0.5` | seconds before the first retry | time |
| `LLM_MAX_ABANDONED_CALLS` | `64` | model calls alive in the process, besides those that a dossier sends side by side (`POOL_SIZE` × 9 more at the defaults); at least `POOL_SIZE` | threads |

### The answer

| setting | default | what it does | cost |
|---|---|---|---|
| `ANSWERER_MODE` | `citing` | the format when a request names none: `citing` or `brief`; `frozen` and `attributed` are for research and refuse a request's own format | `attributed` adds up to 2 calls |
| `ANSWER_TEMPLATE` | `citing_v2` | the citing prompt; `citing_v1` is the earlier one | none |
| `ATTRIBUTION_MODEL` | `""` | `attributed` only: its model; empty is the answerer's | one call |
| `ATTRIBUTOR_REASONING_EFFORT` | `low` | `attributed` only | output tokens and time |
| `ATTRIBUTION_REASK` | `true` | `attributed` only: ask once more about unresolved claims | one call, when it happens |
| `ATTRIBUTION_JSON_MODE` | `auto` | `attributed` only: `on` or `off` | none |
| `BRIEF_ANSWER_RULE` | `strict` | `brief`: `strict` gives no answer that the sources do not support; `best` gives the best one the findings point to | none |
| `BRIEF_JSON_MODE` | `auto` | `brief`: ask for JSON replies; `auto` is on for Claude Haiku 5.5 only | none |
| `BRIEF_SOURCE_CHARS` | `240` | `brief`: characters of each source in the MCP text; 0 lists titles only | the agent's input tokens |
| `BRIEF_SOURCES_BUDGET_CHARS` | `6000` | `brief`: characters of the whole source list in the MCP text | the agent's input tokens |
| `EVIDENCE_DIGEST_CHARS` | `6000` | `evidence`: characters of passages returned | the agent's input tokens |

### The search

| setting | default | what it does | cost |
|---|---|---|---|
| `DEFAULT_MAX_QUESTIONS` | `8` | when a request names none | about 3 model calls per question |
| `MAX_QUESTIONS_LIMIT` | `16` | the most a request may ask for | as above |
| `REPEAT_ALLOWANCE` | `0` | times a question may be repeated before the run stops | the repeated question |
| `CONTEXT_GROUNDING` | `true` | with `context`, the service asks one question of its own first | up to 2 drafter calls |
| `CONTEXT_GROUNDING_MAX_ASKS` | `1` | 1 or 2 such questions | as above, each |
| `K` | `5` | passages kept per question | input tokens |
| `UNIT_CHARS` | `1200` | the longest passage | input tokens |
| `CALL_TIMEOUT_S` | `8` | seconds for one search or tool call | time |
| `MAX_TOOL_OUTPUT_BYTES` | `65536` | bytes read from one tool call | memory |

### The deadline

| setting | default | what it does | cost |
|---|---|---|---|
| `DEFAULT_DEADLINE_MS` | `60000` | when a request names none | time |
| `ANSWER_RESERVE_S` | `6` | seconds kept for the answer; with `TURN_ESTIMATE_S`, the shortest deadline a request may name | fewer questions |
| `TURN_ESTIMATE_S` | `6` | seconds a question is expected to take, before one was measured | fewer questions |
| `ANSWER_GRACE_S` | `2` | seconds the answer may run past the deadline | time |
| `ANSWER_REPAIR_MIN_S` | `3` | seconds that must be left to repair citations | none |

### also_needed and linked

Read only when a request asks for the block.

| setting | default | what it does | cost |
|---|---|---|---|
| `ANTICIPATOR_MODEL` | `""` | `also_needed`: the model that proposes the questions; empty is the answerer's | one call |
| `ANTICIPATOR_REASONING_EFFORT` | `low` | its effort | output tokens and time |
| `READER_MODEL` | `""` | `also_needed`: the model that picks the quotes; empty is the answerer's | one call |
| `READER_REASONING_EFFORT` | `low` | its effort | output tokens and time |
| `ANTICIPATE_QUESTIONS` | `3` | 1 to 5 questions | searches |
| `ANTICIPATE_MIN_S` | `12` | seconds that must be left, or the block is skipped | none |
| `LINKED_MAX_LINKS` | `3` | 1 to 10 documents shown | the agent's input tokens |
| `LINKED_MAX_CHARS` | `2000` | characters over all of them | the agent's input tokens |
| `LINKED_QUOTE_CHARS` | `600` | the longest quote | the agent's input tokens |
| `LINKED_K` | `10` | results read per lookup | none |
| `LINKED_MIN_S` | `8` | seconds that must be left, or nothing is looked up | none |

### The dossier

Read only when a request or a connection asks for `format=dossier` ([SEEK_DOSSIER.md](SEEK_DOSSIER.md)).

| setting | default | what it does | cost |
|---|---|---|---|
| `DOSSIER_ASSESSOR_MODEL` | `""` | gives every passage a verdict and writes the answer; empty is the Questioner's model on a gateway, else the answerer's | one call, two when a reply cannot be read |
| `DOSSIER_BACKUP_MODEL` | `""` | the model asked once when the planner's or the assessor's own fails or sends an empty reply; empty is the answerer's, `none` is no second model | cost |
| `DOSSIER_ASSESSOR_REASONING_EFFORT` | `low` | its effort | output tokens and time |
| `DOSSIER_PLANNER_MODEL` | `""` | names the follow-up searches; empty as above | one call |
| `DOSSIER_PLANNER_REASONING_EFFORT` | `low` | its effort | output tokens and time |
| `DOSSIER_SCREENER_MODEL` | `""` | sorts what was found before it is judged, when `DOSSIER_SCREEN_PASSAGES` is set; empty is the assessor's model | one call per 30 passages beyond the first 20, side by side |
| `DOSSIER_SCREENER_REASONING_EFFORT` | `low` | its effort | output tokens and time |
| `DOSSIER_SCREEN_PASSAGES` | `0` | the most passages sorted by a short model call before the assessor judges what is left; 0: no sort, all that was found is judged. For an assessor that is dear to run, with a lower `DOSSIER_MAX_PASSAGES` | one call per 30 |
| `DOSSIER_QUESTIONER` | `directed` | when the Questioner asks. `auto`: only when a first reading of what the lookups found does not settle the request; `always`: first, before any reading; `directed`: what is missing is searched for at once and read in one last call, and it asks only when a document would state what is missing after that, when there is no answer, or when that call failed | time and cost |
| `DOSSIER_MISSING_ROUNDS` | `1` | with `DOSSIER_QUESTIONER=directed`: how often what is missing may be searched for, 1 to 4, each time read by one more last call; it ends sooner when the request is settled or nothing new is named or found. What is named for the first time after the last round is not searched for: `missing` shows it | one model call in a row and its searches for each round over the first |
| `DOSSIER_MAX_QUESTIONS` | none | the most questions the Questioner asks in this format; 0 asks none, which is faster. Not set: 0 with `DOSSIER_QUESTIONER=directed`, 8 with `auto` and `always` | about 3 model calls each |
| `DOSSIER_SITUATION_QUERIES` | `12` | the most circumstances of `context` (a sentence, or each part of one that lists several) looked up in the applicability index; 0 looks up none | searches, no model call |
| `DOSSIER_FOLLOW_UPS` | `6` | the planner's searches about the person's case; up to 3 more are for the request itself; 0 makes no planner call (the documents that the passages name are still looked up) | searches |
| `DOSSIER_MAX_PASSAGES` | `300` | the most passages the assessor judges. At 100 or fewer without a sort, every search returns only its first few | input and output tokens |
| `DOSSIER_ASSESS_PART` | `40` | the most of those one verdict call reads; more are judged by several calls side by side (0: always one call) | a smaller part is faster and dearer: each call reasons for itself |
| `DOSSIER_MAX_CHECKS` | `10` | checks returned, those that could change the outcome first; the rest are counted | the agent's input tokens |
| `DOSSIER_PASSAGE_CHARS` | `8000` | characters of the cited passages returned | the agent's input tokens |
| `DOSSIER_OTHER_CHARS` | `0` | characters of the other passages returned; 0 returns none | the agent's input tokens |
| `DOSSIER_HOW_TO_PAGES` | `0` | the most pages added after the result, in a part of their own, that tell how to do a step it requires ([how](SEEK_DOSSIER.md#pages-that-tell-how)); 0 adds none and calls no model | one call of the planner's model, a search per page, and up to 3,000 characters a page for the agent to read |
| `DOSSIER_ASK_ASKERS` | `1` | `draft.mode` `ask`: 2 has the planner of the other modes ask at the same time, without the reply before it: the same subject in other words finds other pages | one model call, searches |
| `DOSSIER_ASK_QUESTIONS` | `8` | `draft.mode` `ask`: the most searches about the person's case; up to 3 more are for the request itself | searches, the Drafter's input tokens |
| `DOSSIER_ASK_PASSAGES` | `60` | `draft.mode` `ask`: the most passages that the Drafter reads | the Drafter's input tokens |
| `DOSSIER_ASK_LOOKS` | `1` | `draft.mode` `ask`: 2 looks once more, with a third call, when the Drafter names a document that it misses | a call |
| `DOSSIER_ASK_DRAFTER` | `assessor` | `draft.mode` `ask`: whose model drafts, `assessor` or `drafter` | that model's price and speed |
| `DOSSIER_CHECK_POINTS` | `true` | with a `draft`: its points go out only after a check, sentence by sentence, against the page that each rests on; it leaves, corrects or drops one. Without its reply no point is given | one call of the assessor's model, about 2,500 tokens and 3 seconds |
| `DOSSIER_RESERVE_S` | `25` | seconds before the deadline at which the questions stop; at most half of the deadline | fewer questions |
| `DOSSIER_ASSESS_RESERVE_S` | `25` | seconds before the deadline kept for the verdicts, at most half of it: the follow-up's model call, the sort and the format's own searches stop then. After questions, at most half of `DOSSIER_RESERVE_S` | fewer follow-up searches |
| `DOSSIER_LLM_TIMEOUT_S` | `45` | seconds for one attempt of a planner or assessor call | time |

### The applicability index

Read by `pinq-seek index` only ([SEEK_APPLIES.md](SEEK_APPLIES.md)).

| setting | default | what it does | cost |
|---|---|---|---|
| `APPLIES_MODEL` | `""` | the model that writes the index when `--applies-to` is not given; empty is no index | one call per 4 passages, once |
| `APPLIES_REASONING_EFFORT` | `low` | its effort | output tokens and time |
| `APPLIES_CONCURRENCY` | `4` | its calls in flight at once | none |

### How much it serves at once

| setting | default | what it does | cost |
|---|---|---|---|
| `POOL_SIZE` | `32` | runs at once in the process | threads, and requests at the provider |
| `MAX_RUNS_PER_TENANT` | `8` | of those, per tenant | none |
| `MAX_INFLIGHT_PER_TENANT` | `64` | tool calls at once, per tenant | none |
| `MAX_MCP_SESSIONS` | `64` | open sessions to MCP sources | connections |
| `MAX_MCP_SESSIONS_PER_TENANT` | `16` | of those, per tenant | none |
| `IO_THREADS` | `16` | threads for files | threads |
| `MAX_CONNECTIONS` | `none` | open HTTP connections; unset is 1,024, or what the file limit allows | file descriptors |

### Files and how long they are kept

| setting | default | what it does | cost |
|---|---|---|---|
| `TENANTS_FILE` | `var/seek/tenants.json` | the tenants; a secret | none |
| `COLLECTIONS_DIR` | `var/seek/collections` | published documents | disk |
| `RUNSTORE_DIR` | `var/seek/runs` | stored runs | disk |
| `RUN_TTL_S` | `2592000` | seconds a run is kept (30 days) | disk |
| `IDEMPOTENCY_TTL_S` | `86400` | seconds an idempotency key is remembered | disk |
| `SWEEP_INTERVAL_S` | `3600` | seconds between clean-ups | none |
| `HOSTED_GC_GRACE_S` | `600` | seconds a replaced collection's file is kept | disk |
| `HOSTED_CACHE_BYTES` | `1610612736` | memory for loaded collections, estimated | memory |
| `HOSTED_MAX_COLLECTION_BYTES` | `67108864` | the largest collection, in bytes of documents | memory, about 16 times this |

### Hybrid search

Off unless a collection is published with it: `index --embed`, or `up` for a larger folder
([SEEK_HYBRID.md](SEEK_HYBRID.md)).

| setting | default | what it does | cost |
|---|---|---|---|
| `EMBEDDER` | `none` | what `index` and `up` use without `--embed`: `fastembed` or `litellm:<model>@<dimension>` | CPU, or the embedding provider's price |
| `EMBED_CACHE_DIR` | `none` | where fastembed keeps its model; unset is a temporary directory, and `models` beside the tenants file for `up` | disk |
| `EMBED_THREADS` | `none` | the threads fastembed computes with, for the index and the queries. Unset: the cores the process may use (its CPU set, or the container's CPU limit), and one for each core of the machine when nothing limits it. Set it where a batch system gives you cores without enforcing them. `doctor` prints the number ([SEEK_HYBRID.md](SEEK_HYBRID.md#threads)) | CPU; too many are slower, not faster |
| `EMBED_API_BASE` | `none` | the URL of a `litellm:` embedder | none |
| `EMBED_API_KEY_ENV` | `none` | the NAME of the variable with its key | none |

### Security and the network

| setting | default | what it does | cost |
|---|---|---|---|
| `ANSWER_NONCE_SECRET` | a development value | a random secret that marks evidence in the prompts; `serve` refuses the default, `up` makes one | none |
| `METRICS_TOKEN` | `none` | the bearer token that `/metrics` then needs | none |
| `EGRESS_ALLOW_HOSTS` | `[]` | JSON list of hosts that a source URL may name although their address is private | widens what a caller can reach |
| `EGRESS_ALLOW_PRIVATE` | `false` | allow every private address as a source | widens what a caller can reach |
| `EGRESS_ALLOW_PORTS` | `[]` | more ports for source URLs | widens what a caller can reach |
| `DNS_RESOLVER` | `dnspython` | `system` also reads `/etc/hosts` | none |
| `MAX_BODY_BYTES` | `262144` | the largest request | memory |
| `BODY_READ_TIMEOUT_S` | `10` | seconds for a request's body to arrive | none |
| `MAX_HEADER_BYTES` | `16384` | the largest request header | memory |
| `KEEP_ALIVE_TIMEOUT_S` | `5` | seconds an idle connection stays open | none |

### Starting and stopping

| setting | default | what it does | cost |
|---|---|---|---|
| `PROBE_INTERVAL_S` | `60` | seconds between readiness checks that read the provider's list of models | none |
| `PROBE_COMPLETION_INTERVAL_S` | `3600` | the longest time between two that send a completion to each role | 4 short model calls each time |
| `PROBE_FAILURES_TO_UNREADY` | `3` | failed checks in a row before `/readyz` says 503 | none |
| `SHUTDOWN_GRACE_S` | `330` | seconds that running requests get at a stop | a slow stop |

Two variables that are not the service's own matter too: `SSL_CERT_FILE` names a certificate bundle for a
provider behind a company certificate ([SEEK_QUICKSTART.md, When something
fails](SEEK_QUICKSTART.md#4-when-something-fails)), and `LITELLM_LOCAL_MODEL_COST_MAP`, which
the service sets to `True` when it is not set: the model library would otherwise fetch a price list from
GitHub at start, and the service has its own.
