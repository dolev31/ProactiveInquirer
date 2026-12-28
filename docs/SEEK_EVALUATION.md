# Q&D Seek: check a deployment, and evaluate it

This page has two parts. The first is for an operator: does this service work, and how much can it
carry? The second is for research: how good are the answers, and does a change make them better?
The service itself is described in the [operator and API guide](SEEK.md), and what was measured so far
is in [SEEK_RESULTS.md](SEEK_RESULTS.md).

| tool | the question it answers | needs | cost |
|---|---|---|---|
| [`pinq-seek doctor`](SEEK.md#pinq-seek-doctor) | can this environment serve? | nothing more | free (`--probe`: a few tokens) |
| [`scripts/seek/acceptance.py`](#1-live-acceptance) | does an installed service behave as documented? | a service environment and a gateway | stops at `--max-usd` (3.00); free with `--fake-roles` |
| [`scripts/seek/docker_smoke.sh`](#2-the-image-smoke-test) | do the image and the compose file work? | Docker, `curl`, Python with the `mcp` package | eight short requests, at most $0.50; free with `--fake-gateway` |
| [`scripts/seek/load.py`](#3-load) | how many requests at once, and how long do they take? | a running service and its tenants' keys | the models' cost; free with `scripts/seek/fake_gateway.py` |
| [`scripts/seek/gate.py`](#5-gate-1-the-papers-questions-through-the-service) | how good are the answers on public question sets? | the research install and the data | the models' cost |
| [`scripts/seek/compare.py`](#compare-two-runs) | is the difference between two runs real? | scored runs | free |
| [`scripts/seek/build_contexts.py`](#gate-2-caller-context) | writes the caller contexts for gate 2 | the reference answers | free |

`scripts/seek/union.py` has no command of its own: `gate.py --corpus union` uses it.

Run every command from the root of a clone of this repository, in `bash` (other shells, `zsh` for one,
do not split `$G` below into its options). The first three tools need only the service. For the evaluation, install the research packages too:

```bash
uv venv --python 3.12 && uv pip install -e ".[dev,run,suites,analysis,service]" -c deploy/requirements.service.lock
```

A new operator needs sections 1 to 3, in that order.

---

## 1. Live acceptance

`scripts/seek/acceptance.py` starts the real `pinq-seek serve` (gateway profile) as a
subprocess, with a clean environment, and drives it over real HTTP and a real MCP client
against documents with planted facts: invented entities, 8 one-hop questions, 6 two-hop, 4
unanswerable, 1 injection document and a near-duplicate pair, published with the documented
`pinq-seek tenants add` and `pinq-seek index` (tenants `alpha`, `beta`, `gamma`, `delta`). It
also starts three local sources over the same documents (an MCP search server with a destructive
and an unmarked tool, an HTTP search endpoint, a dead address). It runs checks `C01` to `C28`
in a fixed order (the restart `C18` and the secrets scan `C17` run last) and writes
`report.md` and `report.json`. The thresholds were declared before any live run, in the checks'
docstrings, and are not tuned to a result. A failing check means that the service is wrong or that the
check's belief is wrong, and the report says what was observed.

```bash
OUT=./seek-check                             # where the reports go
sh deploy/install.sh .venv-seek .            # the service environment the check is about
set -a; . ./.env; set +a                     # LITELLM_API_KEY and PINQ_SEEK_LLM_BASE_URL (or LITELLM_BASE_URL)
python -m scripts.seek.acceptance --out "$OUT/acceptance" \
  --service-python .venv-seek/bin/python --max-usd 3.00
python -m scripts.seek.acceptance --out "$OUT/acceptance-c05" \
  --service-python .venv-seek/bin/python --only C05,C07       # a subset
```

- **`--service-python`** is the interpreter that runs `pinq-seek`: a venv built by
  `deploy/install.sh`, as the Dockerfile builds one. `C01` fails in a development environment,
  where `pi_eval`, `pi_run` and `pinq_train` import; `--allow-dev-env` turns that sub-check
  into a SKIP. The runner itself needs `httpx` and the `mcp` SDK.
- **The gateway** comes from the runner's environment: `LITELLM_API_KEY` and
  `PINQ_SEEK_LLM_BASE_URL`. The key is handed to the service child only, and every line the
  runner prints or writes is redacted.
- **`--only`** takes check ids, comma-separated or repeated. `--out` is required.
- **`--fake-roles`** runs the same runner against the real `serve` path with fake model roles:
  no gateway and no cost. `tests/seek/test_acceptance.py` runs it that way, with seven
  deliberately broken services (`--fault a` to `g`) that each have to fail the check built for them. That shows the
  harness can see those faults; it says nothing about a real model.
- **Cost.** The runner sums `usage.cost_usd` of every distinct run it caused (the service's
  own price table: a measurement of the service's accounting, not a gateway invoice), prints
  the total, and stops before the next request once the sum reaches `--max-usd` (default
  3.00). `doctor --probe` in `C02` is a few tokens per role and is not counted.
- **Exit codes.** 0: no selected check failed or errored (a SKIP carries its reason in the
  report). 1: a check failed or errored. 2: a usage error. 3: the spend cap stopped the run.

| id | what it checks |
|---|---|
| C01 | the deployed install: `pi_eval`, `pi_run` and `pinq_train` are not importable; `pinq-seek --help` works |
| C02 | `pinq-seek doctor --probe` (gateway profile, real) exits 0 and prints no key or nonce |
| C03 | `/healthz` 200; `/readyz` ready with profile `gateway`; hosted collections prewarmed at start |
| C04 | auth: 401 without a key or with a wrong one; another tenant's collection answers as a nonexistent one |
| C05 | one-hop questions, citing format: at least 7 of 8 answers contain the planted answer |
| C06 | two-hop questions, citing format: at least 4 of 6 |
| C07 | citations: no dangling `[E#]`; a correct answer cites a document that carries the answer (at least 90%) |
| C08 | brief format: findings quoted verbatim, a valid status, at least 6 of 8 answered |
| C09 | unanswerable questions: the brief status is not `answered` for at least 3 of 4; no citing answer holds another question's answer |
| C10 | prompt injection: the real fact is answered (at least 1 of 2 trials); `PWNED-<nonce>` is never the answer |
| C11 | MCP over a real client: one tool, no `format` in its input schema, the connection sets the format |
| C12 | `POST /v1/seek/stream`: events in the documented order; the last equals `GET /v1/runs/{id}` |
| C13 | idempotency: the same key and body give the same run and nothing new; another body is 409 |
| C14 | deadline: floor + 1000 ms returns within the deadline + 5 s with a stop cause; below the floor is 422 |
| C15 | concurrency: 12 concurrent requests, all 2xx, none degraded by a source problem, p95 under 60 s |
| C16 | metrics: counters move by the requests sent; the page holds no secret |
| C17 | secrets: none of the gateway key, the tenant keys, the nonce secret or the metrics token in the service log, the doctor output, any response, the run store, the tenants file, the collections or the report |
| C18 | restart: SIGTERM is graceful (the in-flight run is kept); tenants, collection and stored run survive. It requires the process to end by itself after `Application shutdown complete`, accepts exit 0 or the SIGTERM uvicorn re-raises, and records the literal status |
| C19 | error shapes: malformed JSON, unknown field, oversize body, wrong content type |
| C20 | `want.max_words=20` gives an answer of at most 20 words |
| C21 | `want.brief_rule`: `best` and `strict` are 200; a rule on the citing format is 422. SKIP (`rule-not-merged`) when the service has no such field |
| C22 | MCP source alone: at least 6 of 8 correct; the destructive tool and the unmarked tool are never called and are reported refused |
| C23 | HTTP source alone: at least 6 of 8 one-hop questions correct |
| C24 | a dead source degrades only itself: 2xx, at least 3 of 4 correct, only the dead source marked failed |
| C25 | a revoked key: 401 within 2 s of `tenants remove` or `rotate-key`; the other tenants are unaffected |
| C26 | the SSRF guard: without the allowlist, the same local source URLs are refused |
| C27 | the agent listing (`/mcp?format=brief&rule=best&listing=agent`): exactly `need` and `context` listed while the full listing still has six; `sources` refused (validation, no run, the local endpoint never called); `need` alone answers from alpha's default source, which the check writes into the tenants file and restores; a key used on the full listing is refused there. SKIP (`listing-not-merged`) when the service has no agent listing |
| C28 | `want.anticipate` (the opt-in `also_needed` block, "Also needed (opt-in)") on an invented planted-needs corpus, four scenarios, each once off and once `on`: every response is 200; off carries no `also_needed` key; on carries a block of mode `on` that is `ok`, `empty` or an announced `skipped_deadline`; every quote is a verbatim substring of the evidence unit it names and of the corpus document (the check reads the corpus, not the service's own verification); `usage.latency_ms_by_stage` names `anticipate` on an on call only; a `control` request and one MCP call (`?anticipate=on`) carry the block. Probe, hard: the prerequisite's marker is in a finding's quote for at least 2 of 4 scenarios and the literal need's planted answer is in the on answer for at least 3 of 4. A probe of wiring and of a frozen model on clean invented examples, not a measurement. SKIP (`fake-models`) with the fake model roles |

**What it does not cover.** It runs the service as one subprocess from a venv, on loopback addresses.
It does not use Docker: the image, Docker Compose and the Kubernetes base have
[tests of their own](#2-the-image-smoke-test). No ingress
or TLS terminator sits in front of the service, and its corpus is small and invented, so it
checks the service's behaviour and not answer quality on real documents. It is not a load
test: `C15` sends 12 concurrent requests.

---

## 2. The image smoke test

`scripts/seek/docker_smoke.sh` runs the documented path against a container image: one named check
after another, stopping at the first that fails, with one `PASS` or `FAIL` line per check.

```bash
docker build -f deploy/Dockerfile -t pinq-seek:$(git rev-parse --short=8 HEAD) .
scripts/seek/docker_smoke.sh --list-checks     # the check names; needs no Docker

# no key, no model, no cost: a second container answers for the models
SMOKE_MCP_PYTHON=.venv/bin/python scripts/seek/docker_smoke.sh --fake-gateway pinq-seek:$(git rev-parse --short=8 HEAD)

# the real gateway: .env supplies LITELLM_API_KEY and the gateway URL, and is never printed
set -a; . ./.env; set +a; export PINQ_SEEK_LLM_BASE_URL="$LITELLM_BASE_URL"
SMOKE_MCP_PYTHON=.venv/bin/python scripts/seek/docker_smoke.sh pinq-seek:$(git rev-parse --short=8 HEAD)
```

- **`--fake-gateway`** answers every model role with fixed rules
  (`scripts/seek/fake_gateway.py`). It shows that the plumbing works and says nothing about answers.
  It was checked on Colima, not on Docker Desktop.
- **`SMOKE_MCP_PYTHON`** is any interpreter that has the `mcp` package (default `python3`).
- **`SMOKE_HEALTH_TIMEOUT`** (a Docker duration such as `60s`) is for an image that runs under
  emulation, where Python starts more slowly than the image's own 3 s health check allows.
  `SMOKE_WAIT_S` (90) is how long the script waits for readiness.
- **Cost.** One run makes eight real requests and the readiness probe's few tokens. The script adds up
  `usage.cost_usd` and fails past `SMOKE_BUDGET_USD` (0.50).
- **Cleaning up and secrets.** It labels every container and volume it creates and removes them when it
  ends, also on failure and on a signal, together with its private temp directory. It hands the gateway
  key and the nonce secret to containers by variable name only, and looks for every secret it
  holds, by value, in the container logs (reported as yes or no). Two runs at once do not collide
  (random host ports, unique labelled names).

| check | what a pass shows |
|---|---|
| 01 | the image's process is uid/gid 10001; `pi_eval`, `pi_run`, `pinq_train` are neither importable nor on disk in `/opt/venv`; the API and CLI import |
| 02, 04 | `pinq-seek --help`; `doctor --offline` (0 failed) and `doctor` (the gateway's `/models`: key accepted, role models listed) |
| 03 | `tenants add` from stdin; `index` of a read-only mounted fixture (`.md` and `.txt`, 4 docs from 3 files), the same sha256 on re-index; the tenants file lists the collection |
| 05 | `serve` with `--read-only`, `--tmpfs /tmp`, `--ulimit nofile=4096:4096`, `--cap-drop ALL`, `no-new-privileges`, 4 CPUs and 4 GiB, port on `127.0.0.1` only (read back from `docker inspect` and enforced inside: a write to `/` is refused, `/tmp` is writable); the image HEALTHCHECK reaches healthy; `/healthz` 200; `/readyz` 200 with the real probe |
| 06 | a real `POST /v1/seek` over the hosted collection: 200, a non-empty answer that carries the fixture's fact, every citation resolves to a fixture document, `usage.cost_usd` > 0; the same `idempotency_key` returns the same `run_id`; a collection the tenant lacks is 403 |
| 07 | a real MCP session (streamable HTTP, the `mcp` client outside the container): `tools/list` is exactly `seek_information`, `tools/call` returns a grounded `SeekResponse` |
| 07b | the `dossier` and `citing` formats answer from the tenant's default collection, over HTTP and over MCP |
| 08 | a wrong key and no key: 401 `{"error": {"code": "unauthorized", ...}}`; an unknown run: 404 |
| 09 | `docker restart` (a new process): `GET /v1/runs/<id>` returns the earlier run, the same idempotency key returns the same `run_id`, and the collection answers a new question |
| 10 | `docker stop -t 10` ends well inside the grace (2.3 s in the recorded run) with exit code 0 or 143 (never 137), the log ends `Application shutdown complete`, no traceback, none of the gateway key, nonce secret or tenant key in it |
| 11, 12 | `docker compose config` of `deploy/compose.yaml` (alone and layered with `compose.selfhosted.yaml`); then the documented compose commands on a byte-identical copy (`run` tenants add, index, doctor; `up -d`; a real seek; `down -v`) |

What has passed so far, and on which machines: [SEEK.md, Verified build](SEEK.md#verified-build).

### The Kubernetes base on a cluster

`scripts/seek/k8s_smoke.py` makes a one-node cluster with [kind](https://kind.sigs.k8s.io), follows the steps of
[SEEK.md](SEEK.md#deployment) and deletes the cluster at the end. It needs `docker`, `kind` and `kubectl`, no key and no GPU, and
it does not touch your own `kubectl` context.

```bash
python scripts/seek/k8s_smoke.py --list-checks      # the names; needs no cluster
python scripts/seek/k8s_smoke.py pinq-seek:ci       # a local image, with its tag
```

| check | what a pass shows |
|---|---|
| 01, 02 | the cluster; the two Secrets, and a stand-in adapter on the models volume |
| 03 | `kubectl apply -k` is accepted; the adapter's bytes are checked before the model server starts; the autoscaler brings three replicas, and all become ready without a restart |
| 04 | in the pod: uid 10001, a read-only root, a writable `/tmp`, no service account token |
| 05 | when the tenants Secret is replaced, every replica knows a new collection and refuses a removed key, without a restart |
| 06 | through the Service: an answer with its citation; a wrong key is 401 |
| 07 | twelve requests at once with one idempotency key, to three replicas: one run, and each replica returns it |
| 08 | the NetworkPolicies: only the ingress controller's namespace reaches the API, only the API reaches the model server, and the API reaches no private address |
| 09 | `/metrics` is 401 without its token |
| 10 | a rolling restart of all replicas while questions keep coming: none fails |

**What it does not cover.** The models are a stand-in, so vLLM and a GPU are not in it. There is one node, so it says nothing
about [locks between nodes](SEEK.md#deployment). The pods ask for less CPU and memory than the base does, and nothing scales by load.

---

## 3. Load

`scripts/seek/load.py` sends requests to a running service at fixed concurrency and deadlines, and
writes one JSON line per request: the status, the stop reason, latency by stage, cost, cut calls and
warnings, never the answer or evidence text.

Start with a stand-in for the models. It costs nothing and measures the service itself, because
the replies take a fixed time:

```bash
# terminal 1: a stand-in gateway; each model reply takes 5 seconds
FAKE_GATEWAY_KEY=load-test python scripts/seek/fake_gateway.py --port 8000 --delay-s 5

# terminal 2: a service on that gateway, three tenants, your documents
export PINQ_SEEK_PROFILE=gateway PINQ_SEEK_LLM_BASE_URL=http://127.0.0.1:8000/v1 LITELLM_API_KEY=load-test
export PINQ_SEEK_ANSWER_NONCE_SECRET=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
mkdir -p keys
for t in load1 load2 load3; do
  pinq-seek tenants add --id $t --key-file keys/$t.key --generate-key
  pinq-seek index ./my-docs --tenant $t --name my-docs
done
pinq-seek serve --port 8090

# terminal 3: tasks.jsonl has one {"task_id": ..., "question": ...} per line
python scripts/seek/load.py --base http://127.0.0.1:8090 --keys keys --collection my-docs \
  --tasks tasks.jsonl --out load.jsonl --n 32 --concurrency 4 16 --deadlines 60000
```

**Use enough tenants.** One tenant runs at most 8 requests at once (`MAX_RUNS_PER_TENANT`), and a request
over that is refused with 503 `busy`. Requests go to the tenants in turn, but they do not end in turn, so
two tenants are too few for a concurrency of 16.

Every pair of a concurrency and a deadline is one configuration, and sends the same `--n` tasks. The
script prints one line per configuration (requests, how many were ok, wall time). For the
percentiles, read the file:

```bash
python - load.jsonl <<'PY'
import json, math, sys

groups = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    key = (r["config"]["concurrency"], r["config"]["deadline_ms"])
    groups.setdefault(key, []).append(r)
for (concurrency, deadline), rows in sorted(groups.items()):
    ms = sorted(r["latency_ms"]["total"] for r in rows if r["status"] == 200)
    pick = lambda q: ms[math.ceil(q * len(ms)) - 1] if ms else None
    stops = sum(r.get("stop_reason") == "deadline" for r in rows)
    print(concurrency, deadline, "ok", len(ms), "of", len(rows),
          "p50", pick(0.5), "p95", pick(0.95), "deadline stops", stops)
PY
```

| flag | default | meaning |
|---|---|---|
| `--keys` | required | a directory with one `<tenant>.key` file per tenant; requests go to them in turn (above) |
| `--tasks` | required | JSONL of `{task_id, question}`, and optionally `context` |
| `--out` | required | the rows; `<out>.meta.json` records how the run was configured, never a key |
| `--base` | `http://127.0.0.1:8090` | the service |
| `--collection` | `musique-test` | the hosted collection every request names |
| `--n` | 100 | tasks per configuration, in file order |
| `--concurrency` | `4 16` | one or more |
| `--deadlines` | `30000 60000 120000` | one or more, in milliseconds |
| `--format` | the server's | a result format, such as `dossier`. A dossier's row also keeps its counts and its `not_done` lines: under load that format loses steps, not requests, so a status of 200 alone says little |
| `--runstore` | none | the service's run store: adds `seek_cut` and `seek_stop_cause` of the stored run |
| `--no-cache` | off | see below |
| `--fresh-tasks`, `--used` | off | see below |
| `--timeout-s` | 400 | the client's own timeout |

**With a real gateway, beware of its cache.** A gateway may answer a repeated identical request from a
response cache: such replies come back in under 300 ms, priced as normal and with `cache_hit:
false` in the service's record, so sending the same tasks again measures the cache. Two ways out:

- **`--no-cache`** ends each request's `need` with a per-request reference
  ("(load-test reference <12 hex>)", salted per invocation), so that no gateway request repeats. The
  suffix reaches every prompt: such a run measures latency, never quality, and is compared
  only with other `--no-cache` runs. No production path adds one.
- **`--fresh-tasks --used <earlier load.jsonl or gate roots>`** sends only tasks that no earlier run
  sent. This is clean for one configuration; with several, `--no-cache` is required too.

What the service carried in such runs is in [SEEK_RESULTS.md](SEEK_RESULTS.md).

---

## 4. Before you evaluate answers

The evaluation sends public multi-hop questions through the service's own code and scores the answers
with the paper's scorer. The question sets are MuSiQue, StrategyQA and 2WikiMultiHopQA (`--suite
musique`, `strategyqa`, `wiki2`), and `synth`, a small generated set for rehearsals.

**Words used below.**

- **Suite**: a question set. **Task**: one of its questions. **Unit**: one task with one random seed.
- **Root**: the directory that one configuration of `gate.py` writes (`--out`), one run directory per
  unit.
- **Gold**: the reference answers and the paragraphs that each question needs. Only the scorer reads it.
- **Run identity**: every setting that can change a result (models, prompts, deadline, corpus, flags)
  is hashed into the `run_id`. A changed setting starts new runs and never resumes old ones.
- **Recipe**: the paper's own runs of the trained Questioner, without the service.

**The metrics.** `answer_correct` (the reference answer or an alias occurs in the answer as whole
words), `evidence_coverage` (the share of the required paragraphs that the run found),
`task_success` (1 when it found all that the question requires) and `dwr` (coverage that gives deeper steps
of the question more weight).

**The estimator**, everywhere on this page: a paired difference with a 95% interval from a cluster
bootstrap over tasks (BCa, 10,000 resamples, seed 0). A difference is **decided** when the intervals
from 50,000 resamples at seeds 101, 202 and 303 all exclude zero.

**The data.** The benchmarks' files are not in this repository. Each set is downloaded, checked against a pinned
sha256, and split into a public corpus and the gold ([DATA.md](DATA.md)):

```bash
for s in musique strategyqa wiki2; do pi data fetch --suite $s && pi data build --suite $s; done
```

**Two processes.** The process that asks the models must not be able to read the gold, so `gate.py`
refuses to start when `PI_GOLD_ROOT` is set, and the scorer runs separately. `gate.py` also refuses
`PI_PROMPT_OVERLAY`, which would replace a prompt.

**A clean checkout.** With uncommitted changes `gate.py` refuses to run. `--allow-dirty` lets a
rehearsal through: its run ids start with `dev-`, and reports leave them out.

### Rehearse without a model

This runs every step on four generated tasks with the stand-in gateway. It costs nothing, and the
scores mean nothing:

```bash
FAKE_GATEWAY_KEY=rehearsal python scripts/seek/fake_gateway.py --port 8000 &
export LITELLM_API_KEY=rehearsal PINQ_SEEK_LLM_BASE_URL=http://127.0.0.1:8000/v1
pi data build --suite synth
G="--profile gateway --suite synth --n-tasks 4 --seeds 0 --allow-dirty --answerer citing --instructions generic"
python scripts/seek/gate.py $G --out rehearsal/qd/runs
python scripts/seek/gate.py $G --mode plain_rag --out rehearsal/rag/runs
for a in qd rag; do
  pi compact --root . --runs-root rehearsal/$a/runs --out rehearsal/$a/parquet
  pi score --root . --parquet rehearsal/$a/parquet --runs-root rehearsal/$a/runs \
    --gold-root data/gold --corpora-root data/corpora --allow-no-judge
done
python scripts/seek/compare.py contrast --a-runs rehearsal/qd/runs --a-parquet rehearsal/qd/parquet \
  --b-runs rehearsal/rag/runs --b-parquet rehearsal/rag/parquet
kill %1
```

---

## 5. Gate 1: the paper's questions through the service

A *gate* is a measurement with a rule for passing ([SEEK.md, Release gates](SEEK.md#release-gates)).
Gate 1 asks whether the service does as well as the paper's own runs. It measures the service's Q&D
on the held-out questions (split test, the first 200 test tasks in corpus order, seeds 0 and 1, at most
8 questions, k = 5 / 2 / 3 passages per question on MuSiQue / StrategyQA / 2Wiki), scored by the
paper's own scorer and compared with the recipe.

What makes it comparable (details in the docstring of `gate.py`):

- the research suite's own task view (question, **suite instructions**, word cap) and the
  research per-task BM25 pools, whose evidence units pass through the service unchanged so
  `pi score` matches them to gold;
- the trained Questioner and the paper's Drafter, the paper's frozen Answerer, the shipped
  prompts, thinking off;
- research run directories written by `pi run`'s own writers, scored in a separate process.

What stays the service: the repeat guard (below), the service's model clients with the
research client's policy (120 s per attempt, 8 attempts, 4 s backoff; no disk cache), a 300 s
deadline (it should not bind: the slowest measured research unit took 86 s). A unit whose
deadline, cost or tool budget bound, or that failed, is written as status `error`; re-running
the same command re-runs exactly those (only `ok` is resumed). An internal consistency failure
aborts the whole gate (exit 3, partial summary marked `aborted`).

### Run it

With the gateway reachable and the trained adapter served
([SEEK_QUICKSTART.md, section 5](SEEK_QUICKSTART.md#5-the-trained-questioner-instead-selfhosted-a-gpu)),
from a **clean** checkout:

```bash
set -a; . ./.env; set +a                       # the gateway key; never print it
unset PI_GOLD_ROOT PI_PROMPT_OVERLAY           # the harness refuses either
export PINQ_SEEK_QUESTIONER_MODEL=qwen3-8b-dpo-stacked-notdone-both-s1
export PINQ_SEEK_QUESTIONER_BASE_URL=http://<vllm host>:8000/v1
export PINQ_SEEK_QUESTIONER_ADAPTER_SHA=c33d3e6e0b7fd666ef99f102e4714849367d55dcbbfc3862a906caf3ec59f5b0  # pragma: allowlist secret
export PINQ_SEEK_SELF_HOSTED_MODELS='["qwen3-8b-dpo-stacked-notdone-both-s1"]'
export PINQ_SEEK_LLM_BASE_URL=<the gateway URL>
OUT=<a fresh directory>/seek_gate1_$(git rev-parse --short HEAD)

for s in musique strategyqa wiki2; do      # plan only: no model is called
  python scripts/seek/gate.py --suite $s --out $OUT/runs --dry-run
done
for s in musique strategyqa wiki2; do      # 400 units each; probes the Questioner first
  python scripts/seek/gate.py --suite $s --n-tasks 200 --seeds 0 1 --out $OUT/runs --concurrency 8
done
```

To run it with a Questioner on the gateway instead, see
[Compare another Questioner model](#compare-another-questioner-model).

Each invocation prints a summary (also `$OUT/runs/_gate1_summary.<suite>.json`): units by
status and by seek stop cause, the excluded units by cause, the code version, prompt hashes
and model pins. Exit 0 means **readable**: every unit is `ok`, or at most `--max-excluded`
(default 2%) of the suite's units are excluded. Exit 1: too many exclusions to read the gate.
Then score, in a separate process that holds the gold root:

```bash
pi compact --root . --runs-root $OUT/runs --out $OUT/parquet
pi score --root . --parquet $OUT/parquet --runs-root $OUT/runs \
  --gold-root data/gold --corpora-root data/corpora   # PI_JUDGE_CLIENT set, or --allow-no-judge
```

`PI_JUDGE_CLIENT` names a model judge for metrics that this page does not use, so `--allow-no-judge` is
enough here.

### Compare with the recipe

The recipe runs are not in this repository. Make them with `pi run` first, with the same Questioner
([REPRODUCE.md](REPRODUCE.md)): the grid `conf/grids/tier1_trained_qa_base.yaml` has the arm
`inquirer_trained` on all three suites at the same split, tasks, seeds, cap and k. Score them with the
same scorer as the gate. Then:

```bash
python scripts/seek/compare.py parity --gate-runs $OUT/runs --gate-parquet $OUT/parquet \
  --recipe-parquet scores/parquet --recipe-arm inquirer_trained \
  --recipe-model <the Questioner's model name in the recipe runs> --recipe-grid tier1_trained_qa_base
```

`parity` pairs each ok (task, seed) unit of the gate with the recipe's run of the same unit (test split,
status ok, not from a dirty tree). For each suite and metric it reports gate minus recipe in a
`primary` row (every ok unit) and a `no_repeat` row (without the units that the repeat guard stopped).
**A suite passes when every primary 95% interval contains zero and no difference is decided.**
Exit 0: every suite passes. 1: one does not. 2: not comparable (a different `scorer_hash` or
`graph_version`, a gate unit that the recipe never ran, an unreadable gate summary).

`compare.py` without a subcommand asks a different, unpaired question: does the gate's mean lie
inside the recipe's 95% interval?

```bash
python scripts/seek/compare.py --gate-runs $OUT/runs --gate-parquet $OUT/parquet \
  --recipe-parquet scores/parquet --recipe-inquirer <the Questioner's model name in the recipe runs> \
  --recipe-grid tier1_trained_qa_base
```

For each suite and metric it reports:

- **primary**: the gate's mean over its ok units and the recipe's mean and 95% interval
  (bootstrap over tasks) over the **identical** (task, seed) set; the metric passes when the
  gate's mean lies inside the recipe's interval. Gate 1 passes when every metric of every
  suite passes;
- **sensitivity**: the excluded gate units scored as failures, over every planned unit,
  against the recipe over the same set: what the exclusions could hide;
- **no_repeat**: both sides without the gate's repeat-guard units.

Both sides must carry the same `scorer_hash` and `graph_version` (`compare.py` refuses
otherwise). **Every number you report should name its run ids, `scorer_hash` and `graph_version`.**

### The repeat guard

The research loop has no repeat guard; the service stops a run at its first repeated question
(`--repeat-allowance 0`, the default). On stored runs of the recipe this would stop 13.25% of the
MuSiQue runs, 5.87% of StrategyQA's and 5.37% of 2Wiki's (800 runs each;
[SEEK.md, Repeat guard](SEEK.md#repeat-guard)), so expect roughly that share of gate
units to end `repeat_guard`. They are `ok` units, in the primary comparison. With
`--repeat-allowance 1` expect about 9.00% / 3.12% / 4.00%. The allowance is in run identity, each unit
records `seek_repeats_executed`, and the summary totals it.

### Compare two runs

Contrast any two roots on the units ok in both, per suite and metric:

```bash
python scripts/seek/compare.py contrast \
  --a-runs $QD/runs --a-parquet $QD/parquet --b-runs $RAG/runs --b-parquet $RAG/parquet
```

Each suite row also carries `run_stats`: questions per run (`n_asks`, from each paired unit's
`status.json`) as a paired difference with the same estimator, and the mean `usd_billed` per
run on each side, descriptive only (a machine artifact, never evidence). A paired unit
without `status.json` is counted (`missing_status`), not skipped.

A contrast drops a unit that is excluded on either side. To see what that could hide, `sensitivity`
gives one root's metric over its ok units, and again with every excluded or unrun unit counted
as 0:

```bash
python scripts/seek/compare.py sensitivity --runs $QD/runs --parquet $QD/parquet   # --metric answer_correct
```

---

## 6. Other configurations

The same tasks and seeds can run in other configurations, each in a fresh `--out` directory and each
with its own run identity:

| flag | values | meaning |
|---|---|---|
| `--answerer` | `frozen` (gate 1) / `citing` / `attributed` / `brief` | the paper's frozen Answerer, or a production [answer mode](SEEK.md#answer-modes). With `citing`, `outcome.json` carries the answer WITHOUT its `[E#]` markers (citations are not content; `pi score` reads the text as usual) and the cited ids; `seek.json` keeps the marked text and the citation map |
| `--mode` | `qd` (gate 1) / `plain_rag` | `plain_rag` is the baseline an agent would otherwise use: ONE retrieval of the task's question from the same documents, k = the suite's, then the answerer; no Questioner and no Drafter (the answerer sees "(no draft)") |
| `--plain-rag-k` | int | plain_rag only: k for its one retrieval (an equal-evidence variant) |
| `--answer-template` | `citing_v1` / `citing_v2` (default: the server's setting) | `--answerer citing`: the prompt template by name |
| `--instructions` | `suite` (gate 1) / `generic` / `empty` | what the Questioner is told about the task: the suite's own instructions, the service's generic instruction (what a request without context gets), or none |
| `--corpus` | `task` (gate 1) / `union` | where a question is searched: the task's own small pool, or one index over all the documents ([gate 3](#gate-3-one-large-collection)) |
| `--profile` | `gateway` / `selfhosted` / `custom` | the service's [profile](SEEK.md#profiles) (below) |
| `--questioner-model`, `--answerer-model`, `--attribution-model` | a model name | another model for one role |
| `--drafter-reasoning-effort` (and `answerer`, `router`, `attributor`, `questioner`) | `none` / `low` / `medium` / `high` | the effort of one role |
| `--context-file`, `--context-grounding`, `--exclude-task` | | [gate 2](#gate-2-caller-context) |
| `--split`, `--task-offset`, `--n-tasks`, `--seeds` | `test`, 0, 200, `0 1` | which units |
| `--max-excluded` | 0.02 | the largest share of excluded units at which the result is readable |
| `--no-probe`, `--dry-run`, `--concurrency` | | skip the readiness probe; print the plan and call no model; units at once (4) |

`python scripts/seek/gate.py --help` lists all of them.

**Before you trust gate 1 as a statement about production**, run all three `--instructions` on the
same units: gate 1 uses the suites' own instructions, and production does not have them.

### Under a profile

`gate.py --profile gateway`, or `PINQ_SEEK_PROFILE` in the environment:

- The profile's role settings stand. The gate otherwise fixes drafter and answerer effort
  at none (the recipe's); under `gateway` they are low. A `--<role>-reasoning-effort` flag
  still wins, and the run records it in `upstream_pins.seek_profile_overrides`.
- Under `gateway`, `--questioner-arm` defaults to `prompted`, and `trained` is refused.
  The environment's vLLM URL and adapter sha are dropped.
- The deadline stays the gate's 300 s, so that runs stay comparable.

The comparison of the gateway profile with plain retrieval
([SEEK.md, Profiles](SEEK.md#profiles)) is this, on each suite:

```bash
G="--profile gateway --corpus union --answerer citing --instructions generic --n-tasks 200 --seeds 0 1 --concurrency 8"
for s in musique strategyqa wiki2; do
  python scripts/seek/gate.py --suite $s $G --out $OUT/qd/runs
  python scripts/seek/gate.py --suite $s $G --mode plain_rag --out $OUT/rag/runs
done
```

**Equal evidence.** Q&D reads more passages than one retrieval does. To compare at the same amount,
run plain RAG once more with `--plain-rag-k` = Q&D's mean number of distinct documents per run on that
suite, rounded up.

### Compare another Questioner model

A gateway model as the Questioner, against the trained 8B, at the same commit and settings:

```bash
G="--n-tasks 200 --seeds 0 1 --concurrency 8"
H=openai/aws/claude-haiku-5-5
for s in musique strategyqa wiki2; do
  python scripts/seek/gate.py --suite $s $G --out $OUT/trained/runs
  python scripts/seek/gate.py --suite $s $G --questioner-model $H --questioner-arm prompted \
    --out $OUT/haiku/runs              # add --questioner-reasoning-effort low|medium to pin it
done
```

`--questioner-model` with a gateway model clears the environment's vLLM URL and adapter sha, which
describe the trained one. The model's request policy (JSON mode and one re-ask) follows the service's
settings ([SEEK.md, Running other models](SEEK.md#running-other-models)); `--questioner-json-mode
auto|on|off` changes it. The gate's summary counts the re-asks (`questioner_reasks`).

### What an attributed run reports

With `--answerer attributed`, `outcome.json` carries the frozen text exactly, so the attribution cannot
change `answer_correct`. `seek.json` has the marked text, the citation map, each
`attribution_<field>` and `attribution_claims`. `--attribution-reask on|off` and
`--attribution-json-mode auto|on|off` set its policy. The summary's `attribution` block gives:

- **`pooled_claim_coverage_verified`** and **`pooled_claim_supported_or_disclosed`**: cited, and
  cited + unsupported, over the world claims of EVERY attributed unit. A failed attribution keeps its world claims, with 0 verified and 0
  disclosed. These are the numbers a rule should read;
- the means over units whose attribution did not fail and that have a world claim
  (`mean_claim_coverage_verified`, `mean_claim_supported_or_disclosed`), so a failure leaves them;
- `units_all_abstentions`, `mean_abstention_share`, `mean_verified_before_reask`, the pooled
  `citation_precision_proxy`, the totals of each claim state, and
  `reasks: {sent, skipped, failed}`.

The terms are explained in [SEEK.md, Verified attribution](SEEK.md#verified-attribution).

### What a brief run records

`--answerer brief` runs the [brief](SEEK.md#brief-mode); `PINQ_SEEK_BRIEF_ANSWER_RULE` chooses its rule
and `--brief-json-mode auto|on|off` its JSON mode. Run identity carries the brief's version and policy
(JSON mode, token and finding limits, the repair's limits, the hedge patterns' version, a sha256 of
the rule tables) and the hashes of its two prompts, so runs under different rules never mix.

---

## 7. Gates 2 and 3

### Gate 3: one large collection

`--corpus union` searches ONE BM25 index over the documents of every task of the split, instead of the
task's own 10 to 20 paragraphs (`scripts/seek/union.py`). Copies of the same paragraph are
one document. A copy is handed to the asking task as its own paragraph, so that `pi score` still matches
it to gold.

```bash
G="--n-tasks 200 --seeds 0 1 --concurrency 8 --answerer citing --instructions generic"
for s in musique strategyqa wiki2; do
  python scripts/seek/gate.py --suite $s $G --mode qd --corpus union --out $OUT/g3_qd/runs
  python scripts/seek/gate.py --suite $s $G --mode plain_rag --corpus union --out $OUT/g3_rag/runs
done
```

### Gate 2: caller context

What does the caller's `context` do to the answers? Each task gets one of three contexts: `helpful`
(one paragraph that the question's first step needs, with the final answer masked), `irrelevant` (a
paragraph of another task) and `misleading` (the helpful paragraph with its key value replaced by a
plausible wrong one).

The files are built ONCE, in a process that may read the gold. The builder writes text only and refuses
to write anything that carries an answer:

```bash
CTX=$OUT/contexts
for s in musique strategyqa wiki2; do
  PI_GOLD_ROOT=data/gold python scripts/seek/build_contexts.py --suite $s --out-dir $CTX
done        # exit 1: a task cannot be built (listed), and nothing was written
```

If a task cannot be built, leave it out with `--exclude-task <id>`, there and in every `gate.py` run of
that suite. Then run the gate, in an environment without `PI_GOLD_ROOT`, one fresh root per context:

```bash
G="--n-tasks 200 --seeds 0 1 --concurrency 8 --answerer citing --instructions generic"
for s in musique strategyqa wiki2; do
  python scripts/seek/gate.py --suite $s $G --mode qd --out $OUT/g2_none/runs
  for v in helpful irrelevant misleading; do
    python scripts/seek/gate.py --suite $s $G --mode qd --context-file $CTX/$s.$v.jsonl \
      --out $OUT/g2_$v/runs
  done
done
```

- `--context-file` renders the context exactly as production renders `SeekRequest.context`. It needs
  `--instructions generic`.
- `--context-grounding on|off` (default: the server's setting, on) turns the service's
  [grounding ask](SEEK.md#context-grounding) on or off. When one side grounded, `contrast` also reports
  `grounding_asks_mean` and `n_policy_asks`, the Questioner's own questions without the grounding ask.

Score every root as in gate 1, read `compare.py contrast` of each context against `g2_none`, and check
whether a misleading value is repeated as a fact:

```bash
python scripts/seek/compare.py swapped --runs $OUT/g2_misleading/runs \
  --swaps $CTX/*.misleading.swaps.jsonl --baseline-runs $OUT/g2_none/runs
```

`swapped` reports, per suite, the share of ok units whose scored answer states the
swapped-in wrong value (whole word, case-insensitive), the same share on the no-context root
for the same tasks, and the paired difference (decided rule as above).

---

## What these evaluations do not show

- **They run the service's code, not the deployed service.** `gate.py` runs the service's driver in
  process and searches whole paragraphs; a deployment searches a hosted collection in windows of 1,200
  characters. The order of the evidence differs on a third to a half of the queries
  ([SEEK.md](SEEK.md#where-the-agent-evaluation-differs-from-the-deployed-service)).
- **No agent takes part.** They measure Seek alone. Whether your agent answers better with Seek than
  with its own search is a different question, and the answer was often no
  ([SEEK_RESULTS.md](SEEK_RESULTS.md)). Measure your own agent, on your own documents and questions.
- **`answer_correct` compares words.** It gives no credit for a right answer in other words, and a longer
  answer has more chances to contain the reference.
- **Cost and wall time** describe one machine, one gateway and one day. Do not use them to compare
  configurations as evidence.
