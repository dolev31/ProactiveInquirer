"""`pinq-seek`: the operator's command line.

  pinq-seek up DOCS [--base-url URL] [--api-key-env NAME] [--model M] [--price free|unknown]
  pinq-seek serve [--host 127.0.0.1] [--port 8080] [--log-level info] [--llm-log-level L]
  pinq-seek probe
  pinq-seek doctor [--offline] [--probe]
  pinq-seek collections register --tenant T --name N --file docs.jsonl
  pinq-seek collections list [--tenant T]
  pinq-seek collections show --tenant T --name N
  pinq-seek collections delete --tenant T --name N [--yes]
  pinq-seek collections default --tenant T --name N [--remove]
  pinq-seek index PATH --tenant T [--name N] [--default] [--sync] [--dry-run] [--keep-going]
  pinq-seek tenants add --id T --key-file KEY [--generate-key] [--rpm 60] [--max-cost-usd 1.0]
  pinq-seek tenants remove --id T
  pinq-seek tenants rotate-key --id T --key-file KEY

Configuration is the environment (`PINQ_SEEK_*`, see `settings`); every control on one page:
docs/SEEK_CONTROLS.md.

**up** goes from a folder and an API key to a running service on this machine, and prints what
an agent's configuration needs (`up` module).

**serve** fails before it listens when the configuration cannot serve: no Questioner route
or the development nonce secret (`require_production`), a prompt overlay or a template that
is not the shipped one (`promptset.check_prompt_set`; the hashes are logged), or too few
file descriptors
(`plan_connections` over `fd_plan`: MCP sessions, tool calls in flight, idle HTTP-source
keep-alive, LLM clients, a reserve, and one per connection; logged at start; the soft
RLIMIT_NOFILE is raised when the system allows, a derived connection limit is lowered to
fit, else serve refuses with how to raise it). uvicorn runs with `limit_concurrency`
(503 beyond it), `timeout_keep_alive` and `h11_max_incomplete_event_size` from Settings;
it has no header-read timeout, so a fronting proxy with header and body timeouts is
required. One worker
process: the driver's shared pools (tool calls, MCP sessions) are per process. Every log
handler (the service's, uvicorn's, the MCP library's) formats through
`redaction.RedactingFormatter`.

**doctor** checks that this environment can serve (`doctor` module): offline checks first,
then the endpoints (free), and with `--probe` one tiny completion per role (billed). It
prints a table with the variable that fixes each failure, never a secret; exit 1 on a
failure.

**collections register** publishes a JSONL file (one `{"id", "text", "title"?, "uri"?}`
object per line, blank lines skipped) as the tenant's collection and enables it for the
tenant in the tenants file; the tenant must exist there.

**collections list** prints every collection (or one tenant's): documents, sha256 prefix,
creation time, whether the tenants file enables it, how many source files it records; and
any collection the tenants file enables that is not registered. **show** prints one
manifest (with its sources). **delete** lists what it would remove and which tenant loses
access, and removes nothing (exit 1) unless `--yes`: then it removes the collection from
the tenant's `collections` in the tenants file, then the collection itself
(`CollectionRegistry.delete`); a collection only enabled (not registered) is just revoked.

**collections default** makes a hosted collection one of the tenant's default sources: what a
request that names no sources reads, so everything an agent's tool can read (the agent listing
and the client's tool name none). `index --default` does the same after publishing.

**index** does the same as register for local files: a directory of `.txt`, `.md`, `.jsonl`,
`.html` and `.pdf` files (or one such file) becomes the rows of `localdocs.rows_from_path`
(how each type becomes documents is documented there), published by the same registry as a
content-addressed hosted collection with a source record per file, named `--name` or after
the directory (file stem). A file that cannot be read fails the command (exit 2, every
failed file named, nothing published) unless `--keep-going`, which publishes the others and
names the failed ones. `--sync` compares the files with the published version's sources,
prints each path as added, changed (bytes, or the extractor's version), removed or unchanged,
and publishes only when the documents' sha256 differs ("no change" writes nothing).
`--dry-run` prints what would be published and writes nothing.
`--embed <spec>` publishes a HYBRID collection (docs/SEEK_HYBRID.md): its windows are embedded
by the embedder the spec names (`fastembed`, `fastembed:<model>`, `litellm:<model>@<dimension>`;
default `PINQ_SEEK_EMBEDDER`, `none` for BM25 only) and the dense index is published with the
documents. An embedder that cannot be built (a bad spec, the `hybrid` extra missing) fails the
command before anything is written. With `--sync`, a change of retrieval (BM25 to hybrid, or
another embedder) is a change. A dry run names the embedder and builds none.
`--applies-to <model>` publishes an APPLICABILITY INDEX with the collection
(docs/SEEK_APPLIES.md): the model, called at `PINQ_SEEK_LLM_BASE_URL` with the gateway's key and
priced by the price table, writes for each passage whom it applies to (default
`PINQ_SEEK_APPLIES_MODEL`, `none` for no index). It prints the calls it expects before the first
and the recorded cost after the last, never starts a call that could pass `--applies-max-usd`,
and asks only about passages the published version, or an unfinished build, does not cover.
When a passage has no expansion in the end, or the build is stopped, nothing is published and
the replies already paid for are kept for the next attempt. A dry run counts the calls and
makes none. With `--sync`, a change of the model, the prompt or the effort is a change.

**tenants add** reads the API key from a file (so it is never in shell history or the
process list) and writes only its sha256. With `--generate-key` it first writes a new random key
to that file (mode 0600; never over an existing file).
"""

from __future__ import annotations

import argparse
import errno
import json
import logging
import logging.config
import math
import os
import resource
import secrets
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import uvicorn
from pydantic import ValidationError

from pinq.budget import BudgetLedger
from pinq_adapters.llm.pricing import LLMConfigError
from pinq_service.applicability import (
    ApplicabilityBuilder,
    ApplicabilityError,
    identity_of,
    plan_line,
)
from pinq_service.dossier import sort_calls
from pinq_service.ingest.manifest import diff_sources
from pinq_service.llm import applies_client, make_llm_factory, preload_litellm
from pinq_service.localdocs import (
    IndexPlan,
    LocalDocsError,
    collection_name_for,
    rows_from_path,
)
from pinq_service.probe import run_probe
from pinq_service.promptset import check_prompt_set
from pinq_service.redaction import RedactingFormatter, protect
from pinq_service.resolver import MAX_INFLIGHT_CALLS, MAX_WORKERS
from pinq_service.retrieval.embedder import (
    DEFAULT_FASTEMBED_MODEL,
    Embedder,
    EmbeddingError,
    embedder_from_spec,
    to_download,
)
from pinq_service.settings import BACKUP_OF, Settings, SettingsError, describe_invalid, env_name
from pinq_service.sources.hosted import CollectionRegistry, embedder_pool
from pinq_service.tenants import (
    TenantRegistry,
    TenantsError,
    add_tenant,
    allow_collection,
    disallow_collection,
    read_tenants,
    remove_tenant,
    rotate_key,
    set_default_source,
)

logger = logging.getLogger("pinq_service.cli")

DEFAULT_MAX_CONNECTIONS = 1024
MIN_CONNECTIONS = 64
FD_RESERVE = 64
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class CliError(Exception):
    """A refusal with a message for the operator (exit code 2)."""


N_LLM_ROLES = 4  # questioner, drafter, answerer, router: a client each per running run


def fd_plan(settings: Settings, connections: int) -> dict[str, int]:
    """The descriptors the process may hold at once, by kind."""
    return {
        "mcp_sessions": settings.fd_budget(),  # max_mcp_sessions x (16 pooled + 1)
        "tool_calls": MAX_INFLIGHT_CALLS,  # running calls: each may hold a socket
        "http_keepalive": settings.pool_size * MAX_WORKERS,  # idle pooled, per running run
        "llm_clients": settings.pool_size * N_LLM_ROLES,
        # a dossier's own roles and their backups, the screener's calls side by side
        "dossier_calls": settings.pool_size * (2 * len(BACKUP_OF) - 1 + sort_calls(settings)),
        "reserve": FD_RESERVE,  # the store, logs, the probe, the event loop
        "connections": connections,  # uvicorn limit_concurrency
    }


def fd_overhead(settings: Settings) -> int:
    """Everything but the connections."""
    return sum(fd_plan(settings, 0).values())


def required_fds(settings: Settings, connections: int | None = None) -> int:
    conns = connections or settings.max_connections or DEFAULT_MAX_CONNECTIONS
    return sum(fd_plan(settings, conns).values())


def _breakdown(plan: dict[str, int]) -> str:
    return " ".join(f"{k}={v}" for k, v in plan.items())


def plan_connections(settings: Settings) -> int:
    """The connection limit to serve with, raising the soft RLIMIT_NOFILE as needed.

    The process needs `required_fds` (`fd_plan`: every kind of descriptor it may hold at
    once, connections included). The soft limit is raised toward that; where the system refuses (a hard
    limit, or macOS refusing more than kern.maxfilesperproc even when the hard limit reads
    RLIM_INFINITY) a derived connection limit is lowered to fit, never below
    MIN_CONNECTIONS; an explicit `max_connections` is never lowered. Else CliError.
    """
    explicit = settings.max_connections
    want = required_fds(settings)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft < want:
        target = want if hard == resource.RLIM_INFINITY else min(want, hard)
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            logger.info("raised RLIMIT_NOFILE from %d to %d", soft, target)
            soft = target
        except (ValueError, OSError):
            pass  # the system's ceiling is lower than it reports
    if soft >= want:
        return explicit or DEFAULT_MAX_CONNECTIONS
    room = soft - fd_overhead(settings)
    if explicit is None and room >= MIN_CONNECTIONS:
        logger.warning("RLIMIT_NOFILE %d: serving at most %d connections", soft, room)
        return room
    conns = explicit or DEFAULT_MAX_CONNECTIONS
    need = want
    raise CliError(
        f"RLIMIT_NOFILE allows {soft} file descriptors (hard limit {hard}); this "
        f"configuration needs {need} ({_breakdown(fd_plan(settings, conns))}). Raise it (`ulimit -n {need}`; Docker: `--ulimit "
        f"nofile={need}:{need}`; Kubernetes: the container runtime's nofile limit) or lower "
        "PINQ_SEEK_MAX_MCP_SESSIONS or PINQ_SEEK_MAX_CONNECTIONS."
    )


def logging_config(level: str) -> dict[str, Any]:
    """dictConfig for serve: one stderr handler, redacting, for every logger."""
    level = level.upper()
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {"redacted": {"()": RedactingFormatter, "fmt": LOG_FORMAT}},
        "handlers": {
            "default": {
                "class": "logging.StreamHandler",
                "formatter": "redacted",
                "stream": "ext://sys.stderr",
            }
        },
        "root": {"handlers": ["default"], "level": level},
        "loggers": {
            # uvicorn installs its own handlers unless told otherwise: route them here.
            name: {"handlers": ["default"], "level": level, "propagate": False}
            for name in ("uvicorn", "uvicorn.error", "uvicorn.access")
        },
    }


MODEL_LIBRARY_LOGGERS = ("LiteLLM", "LiteLLM Router", "LiteLLM Proxy")


def route_model_library_logs(level: str) -> None:
    """Drop the handlers litellm gives its loggers at import, so its lines reach the root's
    redacting handler only (each was printed twice, once unredacted by us), and keep those below
    `level` out."""
    for name in MODEL_LIBRARY_LOGGERS:
        log = logging.getLogger(name)
        log.handlers.clear()
        log.setLevel(level.upper())


def port_in_use(host: str, port: int) -> bool:
    """Whether something listens where `serve` would (port 0: any free port)."""
    if port == 0:
        return False
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn binds
        try:
            s.bind((host, port))
        except PermissionError:
            return False
        except OSError as e:
            return e.errno == errno.EADDRINUSE
    return False


def port_taken(host: str, port: int) -> CliError:
    return CliError(
        f"port {port} on {host} is in use: pass another with --port, or stop the process that has "
        f"it (lsof -nP -iTCP:{port} -sTCP:LISTEN names it)"
    )


# --------------------------------------------------------------------------- commands


def cmd_serve(args: argparse.Namespace) -> int:
    return serve(args.host, args.port, args.log_level, args.llm_log_level)


def serve(host: str, port: int, log_level: str, llm_log_level: str | None = None) -> int:
    settings = Settings().require_production()
    # PromptSetError (a SettingsError): refused before listening
    prompts = check_prompt_set(answer_template=settings.answer_template)
    make_llm_factory(settings)  # an unpriced model: refused here in one line, not at boot
    connections = plan_connections(settings)
    config = logging_config(log_level)
    logging.config.dictConfig(config)
    protect(settings.api_key(os.environ), settings.questioner_api_key(os.environ))
    preload_litellm()  # it installs its log handlers when imported
    # several lines per model call at info: the service's own lines say what a run did
    route_model_library_logs(llm_log_level or ("error" if log_level == "error" else "warning"))
    plan = fd_plan(settings, connections)
    logger.info("file descriptors: %d needed (%s)", sum(plan.values()), _breakdown(plan))
    logger.info("prompt set: %s", " ".join(f"{n}={h[:12]}" for n, h in prompts.items()))
    from pinq_service.api import create_app  # after logging: libraries log at import

    try:
        uvicorn.run(
            create_app(settings),
            host=host,
            port=port,
            workers=1,
            log_config=config,
            proxy_headers=False,
            limit_concurrency=connections,
            timeout_keep_alive=settings.keep_alive_timeout_s,
            h11_max_incomplete_event_size=settings.max_header_bytes,
            # A request in flight at a stop gets its answer: no new connection is taken, and
            # the open ones last as long as their runs. Then the lifespan's drain (api.app).
            timeout_graceful_shutdown=math.ceil(settings.shutdown_grace_s),
        )
    except SystemExit:  # uvicorn could not start: say so when it is the port, else as it exits
        if port_in_use(host, port):
            raise port_taken(host, port) from None
        raise
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    from pinq_service import up

    return up.run(
        up.Options(
            docs=args.docs,
            name=args.name,
            tenant=args.tenant,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            api_key_header=args.api_key_header,
            model=args.model,
            price=args.price,
            format=args.format,
            agent=args.agent,
            embed=args.embed,
            port=args.port,
            log_level=args.log_level,
            keep_going=args.keep_going,
        )
    )


def cmd_probe(args: argparse.Namespace) -> int:
    settings = Settings()
    result = run_probe(settings, make_llm_factory(settings))
    print(("ok: " if result.ok else "FAILED: ") + result.detail)
    return 0 if result.ok else 1


def cmd_doctor(args: argparse.Namespace) -> int:
    from pinq_service import doctor

    if args.probe and not args.offline:
        print("--probe: one tiny completion per role follows (a few tokens, billed)", flush=True)
    checks = doctor.run_doctor(offline=args.offline, probe=args.probe and not args.offline)
    print(doctor.render(checks, probe=args.probe and not args.offline, offline=args.offline))
    return 1 if any(c.status == "FAIL" for c in checks) else 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except ValueError:
                raise CliError(f"{path}: line {n} is not JSON") from None
    return rows


def _check_tenant(settings: Settings, tenant: str) -> None:
    if tenant not in TenantRegistry(settings.tenants_file).ids():
        raise CliError(f"unknown tenant {tenant!r}: add it first (pinq-seek tenants add)")


def _registry(settings: Settings) -> CollectionRegistry:
    return CollectionRegistry(
        settings.collections_dir,
        unit_chars=settings.unit_chars,
        cache_bytes=settings.hosted_cache_bytes,
        max_collection_bytes=settings.hosted_max_collection_bytes,
        embedders=embedder_pool(settings),
    )


class _Paced:
    """`embedder`, printing now and then how much is left: a large library takes minutes to hours."""

    BATCH = 64  # the embedders' own batch: the calls are the same as without this
    EVERY_S = 60.0

    def __init__(self, embedder: Embedder, clock: Callable[[], float] = time.monotonic) -> None:
        self._embedder, self._clock = embedder, clock

    def identity(self) -> str:
        return self._embedder.identity()

    def embed_query(self, text: str) -> np.ndarray:
        return self._embedder.embed_query(text)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        parts: list[np.ndarray] = []
        start = self._clock()
        said = start - self.EVERY_S
        for i in range(0, max(len(texts), 1), self.BATCH):
            parts.append(self._embedder.embed_documents(texts[i : i + self.BATCH]))
            done, now = i + self.BATCH, self._clock()
            left_s = (now - start) / done * (len(texts) - done)
            if left_s >= 30 and now - said >= self.EVERY_S:
                said = now
                left = f"about {max(left_s / 60, 1):.0f} min left"
                print(f"  embedded {done:,} of {len(texts):,} passages, {left}", flush=True)
        return np.concatenate(parts)


def _embedder(settings: Settings, spec: str) -> Embedder:
    """The embedder `spec` names, configured by `settings`; CliError when it cannot be built. A
    download is printed before it starts."""
    cache = str(settings.embed_cache_dir) if settings.embed_cache_dir is not None else None
    try:
        backend, _, model = spec.partition(":")
        if backend == "fastembed" and (
            fetch := to_download(model or DEFAULT_FASTEMBED_MODEL, cache)
        ):
            print(f"search by meaning: {fetch}", flush=True)
        made = embedder_from_spec(
            spec,
            cache_dir=cache,
            threads=settings.embed_threads,
            api_base=settings.embed_api_base,
            api_key_env=settings.embed_api_key_env,
        )
        return _Paced(made)
    except (ValueError, ImportError, EmbeddingError, OSError) as e:
        raise CliError(f"the embedder {spec!r} cannot be built: {e}") from None


def _applies_builder(settings: Settings, model: str, max_usd: float | None) -> ApplicabilityBuilder:
    """The builder of an applicability index by `model`; CliError when it cannot be called, or
    when a cost limit is asked for that nothing could enforce."""
    unknown = settings.model_prices.get(model) == "unknown"
    if max_usd is not None and unknown:
        raise CliError(
            f"--applies-max-usd cannot limit {model}: its price is declared unknown. Set its rates "
            f"in {env_name('model_prices')}, or leave the limit out"
        )
    try:
        client, call_usd = applies_client(BudgetLedger(cap=1), settings, model)
    except LLMConfigError as e:
        raise CliError(f"--applies-to {model}: {e}") from None
    return ApplicabilityBuilder(
        client,
        model=model,
        nonce_secret=settings.answer_nonce_secret.get_secret_value(),
        effort=settings.applies_reasoning_effort,
        concurrency=settings.applies_concurrency,
        max_usd=max_usd,
        call_usd=call_usd,
        priced=not unknown,
        say=lambda line: print(line, flush=True),
    )


def _made_by(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    """What made a manifest's applicability index (model, reasoning_effort, prompt_sha256);
    {} when it has none, or none that can be read."""
    option = (manifest or {}).get("applies")
    try:
        made = json.loads(option["identity"]) if isinstance(option, dict) else {}
    except (KeyError, TypeError, ValueError):
        return {}
    return made if isinstance(made, dict) else {}


def _publish(
    settings: Settings,
    tenant: str,
    name: str,
    rows: list[dict[str, Any]],
    sources: list[dict[str, Any]] | None = None,
    embedder: Embedder | None = None,
    applies: ApplicabilityBuilder | None = None,
) -> dict:
    """Register `rows` as the tenant's collection `name` and enable it for the tenant."""
    try:
        manifest = _registry(settings).register(
            tenant, name, rows, sources=sources, embedder=embedder, applies=applies
        )
    except (ValueError, EmbeddingError, ApplicabilityError) as e:
        raise CliError(str(e)) from None
    except KeyboardInterrupt:
        if applies is None:
            raise
        raise CliError(
            "interrupted; the replies already received are kept: run the same command again to "
            "finish"
        ) from None
    allow_collection(settings.tenants_file, tenant, name)
    return manifest


def cmd_collections_register(args: argparse.Namespace) -> int:
    settings = Settings()
    _check_tenant(settings, args.tenant)
    manifest = _publish(settings, args.tenant, args.name, _read_jsonl(Path(args.file)))
    print(
        f"registered {args.tenant}/{manifest['name']}: {manifest['n_docs']} docs, "
        f"sha256 {manifest['sha256']}"
    )
    return 0


def _failures(e: LocalDocsError) -> str:
    if not e.failures:
        return str(e)
    n = len(e.failures)
    head = f"{n} file{'s' if n > 1 else ''} cannot be indexed; nothing was published"
    listed = "".join(f"\n  {rel}: {why}" for rel, why in e.failures)
    return f"{head} (--keep-going publishes the others without them):{listed}"


def _print_plan(plan: IndexPlan) -> None:
    for rel, why in plan.failed:
        print(f"FAILED, left out: {rel}: {why}")
    for rel, note in plan.notes:
        print(f"note: {rel}: {note}")
    if plan.skipped:
        shown = ", ".join(plan.skipped[:10]) + (" ..." if len(plan.skipped) > 10 else "")
        print(f"skipped {len(plan.skipped)} (unsupported type, or a symlink): {shown}")
    if plan.hidden:
        shown = ", ".join(plan.hidden[:10]) + (" ..." if len(plan.hidden) > 10 else "")
        print(f"not read (hidden): {shown}")


def _print_sync(label: str, current: dict | None, plan: IndexPlan) -> None:
    old = current.get("sources") if current else None
    if current is None:
        print(f"{label} is not registered: every file is added")
    elif not isinstance(old, list):
        print(f"{label} has no source manifest: every file counts as added")
        old = None
    d = diff_sources(old, plan.sources)
    print(
        f"sync {label}: {len(d.added)} added, {len(d.changed)} changed, "
        f"{len(d.removed)} removed, {len(d.unchanged)} unchanged"
    )
    before = {s["path"]: s for s in old or ()}
    after = {s["path"]: s for s in plan.sources}
    failed = dict(plan.failed)
    for path in d.added:
        print(f"  added      {path} ({after[path]['n_docs']} docs)")
    for path, why in d.changed.items():
        if why == "extractor":
            why = (
                f"extractor {before[path]['extractor_version']} -> "
                f"{after[path]['extractor_version']}"
            )
        print(f"  changed    {path} ({why}; {after[path]['n_docs']} docs)")
    for path in d.removed:
        extra = ""
        if path in failed:
            extra = f"; FAILED: {failed[path]}; its documents are left out"
        print(f"  removed    {path} ({before[path]['n_docs']} docs{extra})")
    for path in d.unchanged:
        print(f"  unchanged  {path}")


def cmd_index(args: argparse.Namespace) -> int:
    settings = Settings()
    _check_tenant(settings, args.tenant)
    path = Path(args.path)
    name = args.name or collection_name_for(path)
    if not name:
        raise CliError(f"no collection name can be derived from {path.name!r}: pass --name")
    try:
        plan = rows_from_path(path, keep_going=args.keep_going)
    except LocalDocsError as e:
        raise CliError(_failures(e)) from None
    registry = _registry(settings)
    try:
        sha = registry.docs_sha256(plan.rows)
        current = registry.manifest(args.tenant, name)
    except ValueError as e:
        raise CliError(str(e)) from None
    label = f"{args.tenant}/{name}"
    spec = args.embed if args.embed is not None else settings.embedder
    spec = None if spec in (None, "", "none") else spec
    blind = args.dry_run and spec is not None  # a dry run builds no embedder: identity unknown
    embedder = _embedder(settings, spec) if spec is not None and not blind else None
    want = embedder.identity() if embedder is not None else None
    model = args.applies_to if args.applies_to is not None else settings.applies_model
    model = None if model in ("", "none") else model
    if model is None and args.applies_max_usd is not None:
        raise CliError("--applies-max-usd limits --applies-to MODEL, which is not given")
    applies = None
    if model is not None and not args.dry_run:
        applies = _applies_builder(settings, model, args.applies_max_usd)
    want_applies = identity_of(model, settings.applies_reasoning_effort) if model else None
    old_applies = (current or {}).get("applies")
    had_applies = old_applies.get("identity") if isinstance(old_applies, dict) else None
    _print_plan(plan)
    if args.sync:
        _print_sync(label, current, plan)
        old_option = (current or {}).get("retrieval")
        had = old_option.get("embedder") if isinstance(old_option, dict) else None
        same = had == want and had_applies == want_applies
        if current is not None and current.get("sha256") == sha and same and not blind:
            print(f"no change: {label} is already sha256 {sha} (nothing written)")
            if args.default:
                _set_default(settings, args.tenant, name)
            return 0
        if current is not None and had != want and not blind:
            mode = {None: "bm25"}
            print(f"  retrieval: {mode.get(had, 'hybrid')} -> {mode.get(want, 'hybrid')}")
    if current is not None and had_applies != want_applies and (args.sync or model is None):
        was_model = _made_by(current).get("model", "none")
        why = " (another prompt or reasoning effort)" if was_model == model else ""
        if model is None:
            why = f" (to keep it: --applies-to {was_model})"
        print(f"  applicability index: {was_model} -> {model or 'none'}{why}")
    now = f"now sha256 {current.get('sha256')}" if current else f"{label} is not registered"
    if args.dry_run:
        print(
            f"dry run: would publish {label}: {len(plan.rows)} docs from {plan.files} files, "
            f"sha256 {sha} ({now}); nothing written"
        )
        if spec is not None:
            print(f"  would embed with {spec} (a dry run builds no embedder)")
        if model is not None and want_applies is not None:
            counts = registry.applies_plan(args.tenant, name, plan.rows, want_applies)
            print(f"  {plan_line(model, *counts)}")
        for src in plan.sources:
            print(f"  {src['path']}  {src['kind']}  {src['n_docs']} docs")
        return 0
    if (
        applies is not None
        and registry.applies_plan(args.tenant, name, plan.rows, applies.identity)[1]
    ):
        host = urlsplit(settings.llm_base_url).netloc
        print(f"applicability index: the passages' text is sent to {model} at {host}")
    manifest = _publish(settings, args.tenant, name, plan.rows, plan.sources, embedder, applies)
    was = f" (was sha256 {current.get('sha256')})" if current and args.sync else ""
    print(
        f"indexed {args.tenant}/{manifest['name']}: {manifest['n_docs']} docs from "
        f"{plan.files} files, sha256 {manifest['sha256']}{was}"
    )
    r = manifest.get("retrieval")
    if r is not None:
        print(
            f"hybrid: dense file {r['artifact']} ({r['artifact_bytes']} bytes), "
            f"RRF k {r['rrf_k']}, depth {r['depth']}"
        )
    a = manifest.get("applies")
    if a is not None:
        print(
            f"applicability index: {a['artifact']} ({a['artifact_bytes']} bytes), "
            f"{a['passages']} passages by {model}"
        )
    print(
        f'search it with {{"type": "hosted", "collection": "{manifest["name"]}"}} '
        f"(tenant {args.tenant})"
    )
    if args.default:
        _set_default(settings, args.tenant, name)
    elif not _default_sources(settings, args.tenant):
        print(
            "an agent's tool names no source and reads the tenant's default sources, of which "
            f"there are none: pinq-seek collections default --tenant {args.tenant} --name {name}"
        )
    return 0


def _default_sources(settings: Settings, tenant: str) -> tuple[Any, ...]:
    records = {t.id: t for t in read_tenants(settings.tenants_file)}
    return records[tenant].default_sources if tenant in records else ()


def _set_default(settings: Settings, tenant: str, name: str) -> None:
    set_default_source(settings.tenants_file, tenant, name)
    print(f"{name} is a default source of {tenant}: read by every request that names no sources")


def cmd_collections_default(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.remove:
        changed = set_default_source(settings.tenants_file, args.tenant, args.name, on=False)
        what = "is no longer" if changed else "was not"
        print(f"{args.name} {what} a default source of {args.tenant}")
        return 0
    if args.name not in (_enabled(settings) or {}).get(args.tenant, ()):
        raise CliError(
            f"tenant {args.tenant!r} has no collection {args.name!r}: publish it first "
            f"(pinq-seek index <dir> --tenant {args.tenant} --name {args.name})"
        )
    _set_default(settings, args.tenant, args.name)
    return 0


def _enabled(settings: Settings) -> dict[str, tuple[str, ...]] | None:
    """tenant id -> the collections the tenants file enables for it; None when the file
    does not exist (nothing is enabled anywhere)."""
    if not Path(settings.tenants_file).exists():
        return None
    return {t.id: t.collections for t in read_tenants(settings.tenants_file)}


def cmd_collections_list(args: argparse.Namespace) -> int:
    settings = Settings()
    try:
        entries = _registry(settings).listing(args.tenant)
    except ValueError as e:
        raise CliError(str(e)) from None
    enabled = _enabled(settings) or {}
    rows = [["TENANT", "NAME", "DOCS", "SHA256", "CREATED", "ENABLED", "SOURCES"]]
    for e in entries:
        on = "yes" if e["name"] in enabled.get(e["tenant"], ()) else "no"
        if "error" in e:
            rows.append([e["tenant"], e["name"], "-", "-", e["error"], on, "-"])
            continue
        n_sources = "-" if e["n_sources"] is None else str(e["n_sources"])
        rows.append(
            [e["tenant"], e["name"], str(e["n_docs"]), e["sha256"][:12], e["created_at"], on,
             n_sources]
        )  # fmt: skip
    registered = {(e["tenant"], e["name"]) for e in entries}
    missing = [
        f"{t}/{c}"
        for t, names in sorted(enabled.items())
        for c in names
        if (args.tenant is None or t == args.tenant) and (t, c) not in registered
    ]
    if len(rows) == 1:
        print(f"no collections under {settings.collections_dir}")
    else:
        widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
        for r in rows:
            print("  ".join(v.ljust(w) for v, w in zip(r, widths, strict=True)).rstrip())
    if missing:
        print(f"enabled but not registered: {', '.join(missing)} (pinq-seek doctor fails)")
    return 0


def cmd_collections_show(args: argparse.Namespace) -> int:
    settings = Settings()
    try:
        manifest = _registry(settings).manifest(args.tenant, args.name)
    except ValueError as e:
        raise CliError(str(e)) from None
    if manifest is None:
        raise CliError(f"unknown collection {args.name!r} of tenant {args.tenant!r}")
    print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
    if made := _made_by(manifest):
        print(
            f"applicability index: {manifest['applies'].get('passages')} passages by "
            f"{made.get('model')} (reasoning effort {made.get('reasoning_effort')}, prompt "
            f"{str(made.get('prompt_sha256'))[:12]})"
        )
    on = args.name in (_enabled(settings) or {}).get(args.tenant, ())
    print(f"enabled for {args.tenant}: {'yes' if on else 'no'}")
    return 0


def _revoke(settings: Settings, tenant: str, name: str) -> None:
    """Remove `name` from the tenant's `collections` (under the tenants file's lock)."""
    disallow_collection(settings.tenants_file, tenant, name)


def cmd_collections_delete(args: argparse.Namespace) -> int:
    settings = Settings()
    registry = _registry(settings)
    label = f"{args.tenant}/{args.name}"
    try:
        manifest = registry.manifest(args.tenant, args.name)
        entries = registry.delete_plan(args.tenant, args.name) if manifest else []
    except ValueError as e:
        raise CliError(str(e)) from None
    listed = args.name in (_enabled(settings) or {}).get(args.tenant, ())
    if manifest is None and not listed:
        raise CliError(f"unknown collection {args.name!r} of tenant {args.tenant!r}")
    d = Path(settings.collections_dir) / args.tenant / args.name
    if not args.yes:
        if manifest is None:
            print(f"{label} is not registered; nothing on disk")
        else:
            print(
                f"would delete {label} ({manifest.get('n_docs')} docs, sha256 "
                f"{str(manifest.get('sha256'))[:12]}):"
            )
            for entry in entries:
                print(f"  {d / entry}")
        if listed:
            print(f"tenant {args.tenant} loses access (its collections list names {args.name})")
        else:
            print(f"no tenant has {label} enabled")
        print("nothing deleted: pass --yes to delete")
        return 1
    if listed:  # access first: a failure below leaves an unreachable collection, not a gap
        _revoke(settings, args.tenant, args.name)
    if manifest is not None:
        try:
            removed = registry.delete(args.tenant, args.name)
        except ValueError as e:
            raise CliError(str(e)) from None
        print(f"deleted {label}: {len(removed)} files removed ({', '.join(removed)})")
    if listed:
        print(
            f"tenant {args.tenant} no longer lists it (a running server refuses it within "
            "about a second)"
        )
        plain = {"type": "hosted", "collection": args.name}
        if any(
            s.model_dump(include={"type", "collection"}) == plain
            for s in _default_sources(settings, args.tenant)
        ):
            print(
                f"it is still a default source of {args.tenant}, so requests that name no sources "
                f"look for it: pinq-seek collections default --tenant {args.tenant} --name "
                f"{args.name} --remove"
            )
    return 0


def write_private(path: Path, text: str) -> None:
    """Create `path` (mode 0600) with `text`; CliError when it exists."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise CliError(f"{path} exists: it is not overwritten") from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text + "\n")


def new_key() -> str:
    return secrets.token_urlsafe(32)


def _read_key(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise CliError(
            f"{path} not found: it is the file that holds the tenant's API key (tenants add "
            "--generate-key makes one)"
        ) from None


def cmd_tenants_add(args: argparse.Namespace) -> int:
    settings = Settings()
    if args.generate_key:
        write_private(Path(args.key_file), new_key())
        print(f"wrote a new key to {args.key_file} (mode 0600): the caller's bearer token")
    key = _read_key(args.key_file)
    add_tenant(
        settings.tenants_file,
        args.id,
        key,
        rpm=args.rpm,
        max_cost_usd=args.max_cost_usd,
    )
    print(f"added tenant {args.id} to {settings.tenants_file} (only the key's sha256 is stored)")
    return 0


def cmd_tenants_remove(args: argparse.Namespace) -> int:
    settings = Settings()
    remove_tenant(settings.tenants_file, args.id)
    print(f"removed tenant {args.id} from {settings.tenants_file}")
    return 0


def cmd_tenants_rotate_key(args: argparse.Namespace) -> int:
    settings = Settings()
    rotate_key(settings.tenants_file, args.id, _read_key(args.key_file))
    print(f"rotated the key of tenant {args.id} (only its sha256 is stored)")
    return 0


def _usd(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not an amount of zero or more")
    return value


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pinq-seek", description="Q&D Seek service")
    sub = p.add_subparsers(dest="command", required=True)

    levels = ["debug", "info", "warning", "error"]
    up = sub.add_parser(
        "up",
        help="from a folder and an API key to a running local service: tenant, key, collection, "
        "checks, server, and the snippets to paste",
    )
    up.add_argument(
        "docs", nargs="?", help="a folder of documents (searched recursively) or one file"
    )
    up.add_argument(
        "--agent",
        nargs="?",
        const="127.0.0.1:8440",
        metavar="HOST:PORT",
        help="in place of DOCS: serve an agent that lends its own documents with each request and "
        "answers Seek's searches at HOST:PORT (default 127.0.0.1:8440), for reviews in the dossier "
        "format",
    )
    up.add_argument(
        "--base-url", help="the model provider's OpenAI-compatible URL (PINQ_SEEK_LLM_BASE_URL)"
    )
    up.add_argument(
        "--api-key-env",
        metavar="NAME",
        help="the NAME of the variable that holds the provider's key (default: LITELLM_API_KEY)",
    )
    up.add_argument(
        "--api-key-header",
        metavar="NAME",
        help="send the key in this header (default: Authorization: Bearer)",
    )
    up.add_argument("--model", help="the model for every role whose variable is not set")
    up.add_argument(
        "--price",
        choices=["free", "unknown"],
        help="what to declare for a model the price table does not have",
    )
    up.add_argument(
        "--format",
        choices=["citing", "evidence", "dossier"],
        help="what the printed snippets ask for: an answer with citations (default), passages "
        "only, or an answer with what else the documents require of this person; dossier also "
        "makes the applicability index, one model call per four passages",
    )
    up.add_argument(
        "--embed",
        metavar="SPEC",
        help="search by meaning as well as by words: auto (default: for a larger folder, "
        "when the hybrid extra is installed), none, fastembed (a small model on this machine, "
        "downloaded once), or litellm:<model>@<dimension> (a provider, which gets the text)",
    )
    up.add_argument("--name", help="collection name (default: from the folder or file)")
    up.add_argument("--tenant", help="tenant id (default: local; with --agent: agent)")
    up.add_argument("--port", type=int, default=8080)
    up.add_argument(
        "--keep-going", action="store_true", help="leave out the files that cannot be read"
    )
    up.add_argument("--log-level", default="warning", choices=levels)
    up.set_defaults(func=cmd_up)

    serve = sub.add_parser("serve", help="run the HTTP + MCP server")
    serve.add_argument("--host", default="127.0.0.1", help="address to listen on")
    serve.add_argument("--port", type=int, default=8080)
    serve.add_argument("--log-level", default="info", choices=levels)
    serve.add_argument(
        "--llm-log-level",
        choices=levels,
        help="the model library's own lines, several per model call at info (default: warning)",
    )
    serve.set_defaults(func=cmd_serve)

    probe = sub.add_parser("probe", help="probe the Questioner route once")
    probe.set_defaults(func=cmd_probe)

    doc = sub.add_parser("doctor", help="check this environment can serve; name each fix")
    doc.add_argument("--offline", action="store_true", help="no network at all")
    doc.add_argument(
        "--probe", action="store_true", help="also one tiny completion per role (billed)"
    )
    doc.set_defaults(func=cmd_doctor)

    coll = sub.add_parser("collections", help="hosted collections").add_subparsers(
        dest="action", required=True
    )
    reg = coll.add_parser("register", help="publish a JSONL file as a tenant's collection")
    reg.add_argument("--tenant", required=True)
    reg.add_argument("--name", required=True)
    reg.add_argument("--file", required=True)
    reg.set_defaults(func=cmd_collections_register)
    lst = coll.add_parser("list", help="list collections, their versions and who may use them")
    lst.add_argument("--tenant")
    lst.set_defaults(func=cmd_collections_list)
    show = coll.add_parser("show", help="print a collection's manifest and its sources")
    show.add_argument("--tenant", required=True)
    show.add_argument("--name", required=True)
    show.set_defaults(func=cmd_collections_show)
    dele = coll.add_parser("delete", help="delete a collection and the tenant's access to it")
    dele.add_argument("--tenant", required=True)
    dele.add_argument("--name", required=True)
    dele.add_argument("--yes", action="store_true", help="delete (without it: only list)")
    dele.set_defaults(func=cmd_collections_delete)

    dflt = coll.add_parser(
        "default", help="read this collection when a request names no sources (an agent's tool)"
    )
    dflt.add_argument("--tenant", required=True)
    dflt.add_argument("--name", required=True)
    dflt.add_argument("--remove", action="store_true", help="stop reading it by default")
    dflt.set_defaults(func=cmd_collections_default)

    idx = sub.add_parser(
        "index",
        help="publish local .txt/.md/.jsonl/.html/.pdf files as a tenant's hosted collection",
    )
    idx.add_argument("path", help="a directory (searched recursively) or one file")
    idx.add_argument("--tenant", required=True)
    idx.add_argument("--name", help="collection name (default: from the directory or file)")
    idx.add_argument(
        "--sync",
        action="store_true",
        help="report files added/changed/removed; publish only when the documents changed",
    )
    idx.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    idx.add_argument(
        "--default",
        action="store_true",
        help="also make it a default source: read when a request names none (an agent's tool)",
    )
    idx.add_argument(
        "--embed",
        metavar="SPEC",
        default=None,
        help="publish a hybrid collection embedded by SPEC: fastembed, fastembed:<model>, "
        "litellm:<model>@<dimension>; 'none' for BM25 only (default: PINQ_SEEK_EMBEDDER)",
    )
    idx.add_argument(
        "--applies-to",
        metavar="MODEL",
        default=None,
        help="publish an applicability index: MODEL, at the configured gateway, writes whom each "
        "passage applies to; 'none' for no index (default: PINQ_SEEK_APPLIES_MODEL)",
    )
    idx.add_argument(
        "--applies-max-usd",
        metavar="USD",
        type=_usd,
        default=None,
        help="never start an --applies-to call that could bring this run's cost above USD",
    )
    idx.add_argument(
        "--keep-going",
        action="store_true",
        help="publish the files that can be read and name the ones that cannot",
    )
    idx.set_defaults(func=cmd_index)

    ten = sub.add_parser("tenants", help="tenants and API keys").add_subparsers(
        dest="action", required=True
    )
    add = ten.add_parser("add", help="add a tenant (stores the key's sha256 only)")
    add.add_argument("--id", required=True)
    add.add_argument("--key-file", required=True, help="the file that holds the tenant's API key")
    add.add_argument(
        "--generate-key",
        action="store_true",
        help="first write a new random key to --key-file (mode 0600; it must not exist)",
    )
    add.add_argument("--rpm", type=int, default=60, help="requests per minute (default: 60)")
    add.add_argument(
        "--max-cost-usd",
        type=float,
        default=1.0,
        help="model spend per request, when the request names no limit (default: 1.0)",
    )
    add.set_defaults(func=cmd_tenants_add)
    rm = ten.add_parser("remove", help="remove a tenant (its runs and collections stay)")
    rm.add_argument("--id", required=True)
    rm.set_defaults(func=cmd_tenants_remove)
    rot = ten.add_parser("rotate-key", help="replace a tenant's API key")
    rot.add_argument("--id", required=True)
    rot.add_argument("--key-file", required=True)
    rot.set_defaults(func=cmd_tenants_rotate_key)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ValidationError as e:
        if e.title != Settings.__name__:
            raise
        print(f"pinq-seek: {describe_invalid(e)}", file=sys.stderr)
        return 2
    except (CliError, SettingsError, TenantsError, LLMConfigError) as e:
        print(f"pinq-seek: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    # the imported module, not this second copy of it: `up` raises that one's CliError
    from pinq_service.cli import main as imported_main

    sys.exit(imported_main())
