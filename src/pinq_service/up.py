"""`pinq-seek up DOCS`: from a folder and an API key to a running service, in one command.

For one developer on one machine (the server listens on 127.0.0.1). It does what the steps of
docs/SEEK_QUICKSTART.md do by hand, with the same functions:

1. fills the settings that are not set: the `gateway` profile, the provider's URL, key variable
   and key header, and one model for every role (`environment`). A `PINQ_SEEK_*` variable of a
   role wins over `--model`; the other flags win over their variables;
2. keeps a nonce secret and the tenant's API key in private files (mode 0600) beside the tenants
   file, made on the first run and reused after it;
3. adds the tenant and runs doctor's free checks: it stops on a failure, on a model the provider
   does not list and on a model without a price, each with what to pass (`--price` declares one:
   never a silent zero);
4. publishes the folder when its documents changed, and makes the collection the tenant's default
   source, so that an agent's tool can read it. A large library is searched by meaning as well as
   by words when the `hybrid` extra is installed (`_embedding`). For `--format dossier` it also
   publishes the applicability index (one model call per four new or changed passages). What is
   downloaded, sent and paid for is printed first;
5. serves, and when the service is ready prints what an agent's side needs: the two variables, an
   `.mcp.json`, the Claude Code command, a Python and a curl call.

No secret is printed: the output names the key's file. A second run with the same arguments uses
the same key and collection.

`pinq-seek up --agent [HOST:PORT]` is for an agent that lends its own documents with each request
(CUGA). It takes no DOCS and publishes
nothing: the tenant (`agent`) has no default source, the service may call the one address where the
agent answers its searches, and what is printed is what a CUGA application needs.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import shlex
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from pinq_service import doctor
from pinq_service.cli import (
    CliError,
    _applies_builder,
    _embedder,
    _failures,
    _print_plan,
    _publish,
    _registry,
    new_key,
    port_in_use,
    port_taken,
    serve,
    write_private,
)
from pinq_service.egress import parse_allow_host
from pinq_service.llm import unpriced
from pinq_service.localdocs import IndexPlan, LocalDocsError, collection_name_for, rows_from_path
from pinq_service.retrieval.embedder import Embedder
from pinq_service.settings import DEV_NONCE_SECRET, MAIN_ROLES, Settings, env_name
from pinq_service.tenants import add_tenant, key_sha256, read_tenants, set_default_source

HOST = "127.0.0.1"
READY_POLL_S = 0.5
PLACEHOLDER_NEED = "What do these documents say about ...?"
PLACEHOLDER_CONTEXT = "The person's situation, in their own words: who, where, what they plan."
FORMATS = ("citing", "evidence", "dossier")  # what the printed snippets ask for
AGENT_ADDRESS = "127.0.0.1:8440"  # where the client's CUGA adapter answers searches, by default


@dataclass(frozen=True, slots=True)
class Options:
    docs: str | None = None  # None with `agent`
    name: str | None = None
    tenant: str | None = None  # None: `local`, or `agent` with `agent`
    base_url: str | None = None
    api_key_env: str | None = None
    api_key_header: str | None = None
    model: str | None = None
    price: str | None = None  # free | unknown
    format: str | None = None  # FORMATS; None: citing, or dossier with `agent`
    embed: str | None = None  # auto (None) | none | a spec of `embedder_from_spec`
    port: int = 8080
    log_level: str = "warning"
    keep_going: bool = False
    agent: str | None = None  # HOST:PORT of the agent's search


def environment(opts: Options, env: Mapping[str, str]) -> dict[str, str]:
    """The variables the flags stand for, over `env`."""
    out: dict[str, str] = {}
    if not env.get(env_name("profile")):
        out[env_name("profile")] = "gateway"
    for value, field in (
        (opts.base_url, "llm_base_url"),
        (opts.api_key_env, "llm_api_key_env"),
        (opts.api_key_header, "llm_api_key_header"),
    ):
        if value:
            out[env_name(field)] = value
    if opts.model:
        for role in MAIN_ROLES:
            if not env.get(env_name(f"{role}_model")):
                out[env_name(f"{role}_model")] = opts.model
    if opts.agent and not env.get(env_name("egress_allow_hosts")):
        out[env_name("egress_allow_hosts")] = json.dumps([opts.agent])
    return out


def _check_arguments(opts: Options) -> None:
    """Stop on arguments that do not go together, before anything is written."""
    if opts.agent is None:
        if opts.docs is None:
            raise CliError(
                "no documents: name a folder (pinq-seek up DOCS), or pass --agent for an agent "
                "that lends its own with each request"
            )
        return
    if opts.docs is not None:
        raise CliError(
            "DOCS or --agent, not both: with --agent each request brings the agent's own documents, "
            "and a published folder would be read only by a request that names none"
        )
    given = (("--name", opts.name), ("--embed", opts.embed), ("--keep-going", opts.keep_going))
    if unused := [flag for flag, value in given if value]:
        raise CliError(f"{', '.join(unused)}: about DOCS, which --agent does not take")
    if opts.format not in (None, "dossier"):
        raise CliError("--agent serves the dossier format: leave --format out")
    try:
        host, port = parse_allow_host(opts.agent)
    except ValueError:
        host, port = "", None
    if port is None:
        raise CliError(
            "--agent takes HOST:PORT, where the agent answers its searches "
            f"(default {AGENT_ADDRESS}), not {opts.agent!r}"
        )
    checks = doctor._allowlist_checks(Settings(egress_allow_hosts=[opts.agent]))
    if bad := [c.detail for c in checks if c.status == "FAIL"]:
        raise CliError(f"--agent {bad[0]}")
    if port == opts.port and host in (HOST, "localhost"):
        raise CliError(
            f"the agent's search and Seek cannot both listen on port {port}: pass another --port"
        )


def _say_agent(settings: Settings, address: str, tenant: str) -> None:
    """What an operator of `--agent` should know before it serves: whom Seek may call, and what
    would spoil the reviews."""
    host, port = parse_allow_host(address)
    if (host, port) in {parse_allow_host(e) for e in settings.egress_allow_hosts}:
        print(f"Seek may call one address of a caller's: {address}, the agent's search")
    else:
        print(
            f"note: {env_name('egress_allow_hosts')} is your own and is kept. It does not name "
            f"{address}, so Seek will refuse the agent's search there"
        )
    if any(t.id == tenant and t.default_sources for t in read_tenants(settings.tenants_file)):
        print(
            f"note: tenant {tenant} has a default source, which a request that names no sources "
            "reads (`pinq-seek collections default --remove` takes it away)"
        )
    judge = doctor._judge_check(settings)
    if judge.status == "WARN":
        variable = judge.fix.partition(":")[0]
        print(
            f"note: {judge.name}: {judge.detail}. A better one: export {variable}=NAME "
            '(docs/SEEK_DOSSIER.md, "Which model judges")'
        )


def _secret(path: Path, *, make: bool = True) -> str | None:
    """The secret in `path`, made on the first run; None when absent and not to be made."""
    if not path.exists():
        if not make:
            return None
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private(path, new_key())
    return path.read_text(encoding="utf-8").strip()


def _state(settings: Settings) -> Path:
    """Where the tenants file is; a new directory ignores itself in git (it holds secrets)."""
    state = settings.tenants_file.parent
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    ignore = state / ".gitignore"
    if not ignore.exists():
        ignore.write_text("# made by pinq-seek up: this directory holds secrets\n*\n")
    return state


def _tenant_key(settings: Settings, tenant: str, path: Path) -> bool:
    """Make sure the tenant exists. Whether `path` holds its key (a tenant added by hand has a
    key only its owner knows: only the hash is stored)."""
    file = settings.tenants_file
    known = {t.id: t for t in read_tenants(file)} if file.exists() else {}
    if tenant not in known:
        key = _secret(path)
        assert key is not None
        add_tenant(file, tenant, key)
        return True
    key = _secret(path, make=False)
    return key is not None and key_sha256(key) == known[tenant].key_sha256


def _provider_names(settings: Settings, opts: Options) -> Settings:
    """`--model` is the name as the provider lists it. One with a "/" would be read as
    protocol/name (`llm.sent_as`): where doctor finds that, its fix is `VARIABLE=openai/<name>`."""
    if not opts.model or "/" not in opts.model:
        return settings
    for c in doctor._endpoint_checks(settings, os.environ, None):
        variable, _, name = c.fix.partition("=")
        if name and os.environ.get(variable) == opts.model:
            os.environ[variable] = name
    return Settings()


def _price(settings: Settings, price: str | None) -> str | None:
    """The PINQ_SEEK_MODEL_PRICES that declares `price` for the models without one; None when
    every model has one."""
    models = list(dict.fromkeys(unpriced(settings).values()))
    if not models:
        return None
    if price is None:
        raise CliError(
            f"no price for {', '.join(models)}: pass --price unknown (its calls are then counted in "
            "usage.cost_unknown_calls and left out of cost_usd) or --price free (it costs nothing), "
            f"or set its rates in {env_name('model_prices')} (docs/SEEK_CONTROLS.md)"
        )
    declared = {
        m: p if isinstance(p, str) else p.model_dump() for m, p in settings.model_prices.items()
    }
    return json.dumps(declared | dict.fromkeys(models, price))


def _check(opts: Options, checks: list[doctor.Check]) -> None:
    """Print what is not fine in `checks` (doctor's), stop on what cannot work."""
    rows = [c for c in checks if c.status in ("WARN", "FAIL")]
    unlisted = [c for c in rows if c.name.startswith("listed ") and c.status == "WARN"]
    # a model the user named may be served under a name the listing does not have; the
    # profile's own defaults are another gateway's names, and every call would fail
    wrong = [] if opts.model else [c for c in unlisted if os.environ.get(c.fix) is None]
    shown = [c for c in rows if c.status == "FAIL"] or wrong
    if shown:
        for c in shown:
            fix = "" if shown is wrong else f"\n  fix: {c.fix}"
            print(f"{c.name}: {c.detail}{fix}", file=sys.stderr)
        more = " Pass --model NAME with one it has." if shown is wrong else ""
        raise CliError(f"not started: {len(shown)} check(s) failed.{more}")
    for c in rows:
        print(f"note: {c.name}: {c.detail}")


def _plan(opts: Options) -> tuple[str, IndexPlan]:
    """The collection's name and what the folder holds; nothing is written."""
    path = Path(opts.docs)
    name = opts.name or collection_name_for(path)
    if not name:
        raise CliError(f"no collection name can be derived from {path.name!r}: pass --name")
    try:
        plan = rows_from_path(path, keep_going=opts.keep_going)
    except LocalDocsError as e:
        raise CliError(_failures(e)) from None
    _print_plan(plan)
    return name, plan


def _spec_of(identity: str) -> str:
    """The `--embed` that makes the embedder `identity` names."""
    made = json.loads(identity)
    if made["backend"] == "hashing":
        return f"hashing:{made['dim']}"
    at = f"@{made['dim']}" if made["backend"] == "litellm" else ""
    return f"{made['backend']}:{made['model']}{at}"


def _embedding(
    settings: Settings, opts: Options, passages: int, had: str | None, same: bool
) -> Embedder | None:
    """What embeds the passages, for a search by meaning as well as by words; None: by words only.
    What was asked for (`--embed`, then PINQ_SEEK_EMBEDDER) is done or refused. `auto` keeps what
    the collection has (`had`), else embeds a large library on this machine; it never pays, never
    stops `up`, and says in one line why not. `same`: the documents did not change.

    Large is more passages than one `dossier` request can judge: up to that many it sees nearly
    every passage, however they are ranked. The gain was measured on 2,650 paragraphs and more
    (docs/SEEK_HYBRID.md) and not between the two sizes, where it is on because it costs little: a
    few minutes, once, and about 30 ms a search."""
    spec = opts.embed or settings.embedder or "auto"
    if spec != "auto":
        return None if spec == "none" else _embedder(settings, spec)
    spec = _spec_of(had) if had else "fastembed"
    if spec.startswith("litellm:") and not same:
        print(f"search: by words only, the documents changed (--embed {spec} sends them again)")
    elif not had and passages <= max(
        settings.dossier_screen_passages, settings.dossier_max_passages
    ):
        print(
            f"search: by words, enough for {passages} passages (--embed fastembed: by meaning too)"
        )
    elif spec.startswith("fastembed") and not importlib.util.find_spec("fastembed"):
        print(
            f"search: by words only. In {passages} passages, search by meaning would also find a rule "
            "that is written in other words than the question. To add it: "
            f"{shlex.quote(sys.executable)} -m pip install fastembed, then run this again (a 67 MB "
            "model, run on this machine)"
        )
    else:
        try:
            return _embedder(settings, spec)
        except CliError as e:
            print(f"search: by words only. {e}")
    return None


def _say_embedding(settings: Settings, embedder: Embedder, passages: int) -> None:
    made = json.loads(embedder.identity())
    if made["backend"] == "litellm":
        host = urlsplit(settings.embed_api_base or "").netloc or "its provider"
        print(
            f"search by meaning: the text of {passages} passages, and of every search, is sent to "
            f"{made['model']} at {host}, which may charge for it (usage does not count it)",
            flush=True,
        )
    else:
        model = made.get("model", made["backend"])
        print(
            f"search by meaning: {passages} passages are embedded with {model} on this machine "
            "(--embed none: by words only)",
            flush=True,
        )


def _index(settings: Settings, opts: Options, name: str, plan: IndexPlan) -> str:
    """Publish the folder when its documents, or how they are searched, changed; what was done."""
    registry = _registry(settings)
    try:
        sha = registry.docs_sha256(plan.rows)
        current = registry.manifest(opts.tenant, name) or {}
        passages = registry.applies_plan(opts.tenant, name, plan.rows, "")[0]
    except ValueError as e:
        raise CliError(str(e)) from None
    same = current.get("sha256") == sha
    had = (current.get("retrieval") or {}).get("embedder")
    embedder = _embedding(settings, opts, passages, had, same)
    want = embedder.identity() if embedder is not None else None
    had_applies = (current.get("applies") or {}).get("identity")
    model, applies = settings.applies_model or settings.drafter_model, None
    if opts.format == "dossier" or (had_applies and same and want != had):
        applies = _applies_builder(settings, model, None)
        if opts.format != "dossier" and applies.identity != had_applies:
            applies = None  # another model's: kept only when that costs nothing
    done = "no change"
    if not same or want != had or (applies is not None and applies.identity != had_applies):
        if (
            applies is not None
            and registry.applies_plan(opts.tenant, name, plan.rows, applies.identity)[1]
        ):
            host = urlsplit(settings.llm_base_url).netloc
            print(f"applicability index: the passages' text is sent to {model} at {host}")
        elif had_applies and applies is None:
            print(
                "applicability index: not kept, the collection changed (--format dossier makes it)"
            )
        if embedder is not None:
            _say_embedding(settings, embedder, passages)
        _publish(settings, opts.tenant, name, plan.rows, plan.sources, embedder, applies)
        done = "indexed"
    set_default_source(settings.tenants_file, opts.tenant, name)
    return f"{done}: {len(plan.rows)} documents from {plan.files} files"


# --------------------------------------------------------------------------- the snippets


def mcp_url(base: str, fmt: str = "citing") -> str:
    """The agent listing: two arguments, need and context; the sources are the operator's."""
    return f"{base}/mcp?format={fmt}&listing=agent"


def mcp_json(base: str, fmt: str = "citing") -> str:
    """The client package's `mcp_config(base, answer_format=fmt)` (a test compares them). It holds no key: clients
    such as Claude Code expand `${SEEK_API_KEY}` when they connect."""
    entry = {
        "type": "http",
        "url": mcp_url(base, fmt),
        "headers": {"Authorization": "Bearer ${SEEK_API_KEY}"},
        "timeout": 120000,
    }
    return json.dumps({"mcpServers": {"qd-seek": entry}}, indent=2)


def instructions(base: str, key_file: Path | None, fmt: str = "citing") -> str:
    key = (
        f'"$(cat {shlex.quote(str(key_file))})"'
        if key_file is not None
        else "<the key this tenant was added with>"
    )
    call = {"need": PLACEHOLDER_NEED}
    if fmt == "dossier":  # what else applies is found from the situation
        call["context"] = PLACEHOLDER_CONTEXT
    named = {} if fmt == "citing" else {"want": {"format": fmt}}
    tool = "" if fmt == "citing" else f', answer_format="{fmt}"'
    body = json.dumps(call | named).replace("'", "'\\''")  # inside single quotes in the shell
    return f"""\
1. In the shell your agent runs in:

  export SEEK_URL={base}
  export SEEK_API_KEY={key}

2. MCP: save as .mcp.json (safe to commit: the key stays in your environment).

{mcp_json(base, fmt)}

  Or, for Claude Code, one command that writes the same entry:
  claude mcp add --transport http qd-seek '{mcp_url(base, fmt)}' --header 'Authorization: Bearer ${{SEEK_API_KEY}}' --scope project
  export MCP_TOOL_TIMEOUT=120000   # Claude Code stops a call after 60 s otherwise

3. Python: pip install ./clients/python   (in this repository; Python 3.10 or later)

  python3 - <<'PY'
import os
from pinq_seek_client import SeekClient, SeekTool

with SeekClient(os.environ["SEEK_URL"], os.environ["SEEK_API_KEY"]) as seek:
    tool = SeekTool(seek{tool})  # tool.spec("openai") or tool.spec("anthropic") is its definition
    print(tool.run({json.dumps(call)}))
PY

4. Or plain HTTP:

  curl -s "$SEEK_URL/v1/seek" -H "Authorization: Bearer $SEEK_API_KEY" \\
    -H "Content-Type: application/json" -d '{body}'
"""


def agent_instructions(base: str, key_file: Path | None, address: str) -> str:
    """What a CUGA application needs (`--agent`)."""
    key = (
        f'"$(cat {shlex.quote(str(key_file))})"'
        if key_file is not None
        else "<the key this tenant was added with>"
    )
    elsewhere = (
        ""
        if address == AGENT_ADDRESS
        else f"\nThe client's default is {AGENT_ADDRESS}: give it {address} (docs/SEEK_CUGA.md)."
    )
    return f"""\
1. In the shell your CUGA application runs in:

  export SEEK_URL={base}
  export SEEK_API_KEY={key}
  export DYNACONF_KNOWLEDGE__ENABLED=true   # CUGA's knowledge base, read when CUGA is imported

2. pip install './clients/python[cuga]'   (in this repository; Python 3.11 or later)

3. In the application, around the agent you have:

  from pinq_seek_client.adapters.cuga import proactive
  agent = proactive(CugaAgent(tools=my_tools, enable_knowledge=True))
  result = await agent.invoke(text, thread_id=thread_id)   # nothing else changes

Seek searches the documents of your agent, which answers on {address} while it runs.{elsewhere}
"""


def _announce(base: str, text: str) -> None:
    """Wait for the first readiness verdict, then print `text`, or what is wrong."""
    said = ""
    with httpx.Client(trust_env=False, timeout=5) as client:
        while True:
            time.sleep(READY_POLL_S)
            try:
                r = client.get(f"{base}/readyz")
                reason = "" if r.status_code == 200 else str(r.json().get("reason", ""))
            except (httpx.HTTPError, ValueError):
                continue
            if r.status_code == 200:
                print(text, flush=True)
                return
            if reason != said and "has not run yet" not in reason:
                said = reason
                print(
                    f"not ready: {reason}\n  `pinq-seek doctor --probe` (with the same settings) "
                    "names the one to change; this keeps trying.",
                    flush=True,
                )


def _models(settings: Settings) -> str:
    roles: dict[str, list[str]] = {}
    for role in MAIN_ROLES:
        roles.setdefault(getattr(settings, f"{role}_model"), []).append(role)
    for role in ("planner", "assessor"):  # the dossier's, when they have a model of their own
        if own := getattr(settings, f"dossier_{role}_model"):
            roles.setdefault(own, []).append(role)
    out = []
    for model, served in roles.items():
        price = settings.model_prices.get(model)
        note = f" (price declared {price})" if isinstance(price, str) else ""
        which = "" if len(roles) == 1 else f" [{', '.join(served)}]"
        out.append(f"{model}{note}{which}")
    return "; ".join(out)


def run(opts: Options) -> int:
    _check_arguments(opts)
    tenant = opts.tenant or ("local" if opts.agent is None else "agent")
    opts = dataclasses.replace(opts, tenant=tenant)
    if port_in_use(HOST, opts.port):
        raise port_taken(HOST, opts.port)
    os.environ.update(environment(opts, os.environ))
    settings = Settings()
    if not settings.llm_base_url and not settings.role_base_urls:
        raise CliError(
            "no model provider: pass --base-url with its OpenAI-compatible URL (https://.../v1), "
            f"or set {env_name('llm_base_url')}"
        )
    if settings.api_key(os.environ) is None:
        raise CliError(
            f"no provider key: {settings.llm_api_key_env} is not set. Export it, or pass "
            "--api-key-env NAME with the name of the variable that holds the key (never the key)"
        )
    if opts.docs is not None and not Path(opts.docs).exists():
        raise CliError(f"{opts.docs}: not found")
    settings = _provider_names(settings, opts)
    declared = _price(settings, opts.price)
    if declared is not None:
        os.environ[env_name("model_prices")] = declared
        settings = Settings()

    state = _state(settings)
    if settings.answer_nonce_secret.get_secret_value() == DEV_NONCE_SECRET:
        os.environ[env_name("answer_nonce_secret")] = str(_secret(state / "nonce.secret"))
        settings = Settings()
    key_path = state / f"{tenant}.key"
    has_key = _tenant_key(settings, tenant, key_path)
    key_file = key_path if has_key else None
    base = f"http://{HOST}:{opts.port}"
    if opts.agent is not None:
        # no collection, an allowlisted loopback address: as asked for. The judge gets its own line.
        asked = ("collections", "default source", "egress allowlist", "dossier judge")
        _check(opts, [c for c in doctor.run_doctor() if c.status != "WARN" or c.name not in asked])
        _say_agent(settings, opts.agent, tenant)
        print(f"models: {_models(settings)}")
        return _serve(opts, base, agent_instructions(base, key_file, opts.agent))
    name, plan = _plan(opts)
    # free, and before what takes minutes or is paid for; the collections are checked after it
    _check(
        opts, [c for c in doctor.run_doctor() if c.name not in ("collections", "default source")]
    )
    if settings.embed_cache_dir is None and not os.environ.get("FASTEMBED_CACHE_PATH"):
        # fastembed's own default is a temporary directory: the service would download again
        os.environ[env_name("embed_cache_dir")] = str(state / "models")
        settings = Settings()
    done = _index(settings, opts, name, plan)
    _check(opts, doctor._tenant_checks(settings)[0])

    print(f"{done} (collection {name}, the default source of tenant {tenant})")
    print(f"models: {_models(settings)}")
    return _serve(opts, base, instructions(base, key_file, opts.format or "citing"))


def _serve(opts: Options, base: str, snippets: str) -> int:
    """Listen; `snippets` are printed once the service is ready."""
    print(f"starting on {base} ...", flush=True)
    text = (
        f"\nQ&D Seek is ready at {base}\n\n"
        f"{snippets}\n"
        "Every control, its default and its cost: docs/SEEK_CONTROLS.md. Stop with Ctrl-C."
    )
    threading.Thread(target=_announce, args=(base, text), name="seek-up", daemon=True).start()
    return serve(HOST, opts.port, opts.log_level)
