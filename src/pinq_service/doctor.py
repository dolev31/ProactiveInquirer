"""`pinq-seek doctor`: can this environment serve? One row per check, each failure with the
exact variable (or command) that fixes it.

Three levels, cheapest first:

1. **offline** (`--offline`, and always first): the settings load (an unknown `PINQ_SEEK_*`
   variable, an out-of-range value or a setting that contradicts the profile is named), the
   profile and where every role's model came from (set / profile / default), what `serve`
   would refuse (`Settings.production_problems`), prices for every routed model, the shipped
   prompt set, the gateway key's presence, the TLS trust settings, the store directories,
   the tenants file and the collections it enables, the egress allowlists, file descriptors;
2. **endpoints** (the default; free): `GET <base>/models` on the gateway (and on the
   self-hosted Questioner's vLLM), which needs the key but spends no tokens. It tells an
   unreachable host, an untrusted certificate, a rejected key and an unlisted model apart;
   tenants' default URL sources are checked against the egress policy and reached;
3. **`--probe`** (costs a few tokens, said in the output): one tiny completion per role
   (at most 16 output tokens), each failure named per role, then the readiness probe exactly
   as `/readyz` runs it (`probe.run_probe`).

**Never printed:** a key, the nonce secret, a header, upstream error text (it can carry URLs
and credentials). A key is shown at most as the first 8 hex characters of its sha256.

**TLS.** Every outbound connection of the service verifies certificates against certifi's
bundle unless `SSL_CERT_FILE` names a PEM file: litellm (every model role:
`get_ssl_configuration`, used by its OpenAI-compatible client) honours `SSL_CERT_FILE` only
when the file exists, and otherwise falls back to certifi SILENTLY; httpx (the readiness
probe, HTTP and MCP sources, this command) honours `SSL_CERT_FILE` and `SSL_CERT_DIR`.
`SSL_CERT_DIR` and `REQUESTS_CA_BUNDLE` are not read by litellm, so the one setting that
covers every role is `SSL_CERT_FILE`. The file replaces certifi's roots rather than adding to
them, so it should hold certifi's bundle plus the corporate CA
(`cat "$(python -m certifi)" corp-ca.pem > ca-bundle.pem`), or public HTTPS sources stop
verifying.

**A 401 is not always the key.** Some gateways answer 401 for failures of their own
infrastructure too (`pinq_adapters.llm.litellm_client.is_infrastructure_auth_error`); those
are reported as an outage, not as a rejected key. `token_not_found_in_db` (LiteLLM's "this
key does not exist", e.g. revoked) is named when the gateway says it.
"""

from __future__ import annotations

import hashlib
import ipaddress
import os
import re
import resource
import ssl
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import ValidationError

from pinq.budget import BudgetLedger
from pinq_adapters.llm.litellm_client import _INFRA_AUTH_MARKERS, is_infrastructure_auth_error
from pinq_service.cores import allowed_cores
from pinq_service.egress import EgressDenied, EgressPolicy, _never_allowed, parse_allow_host
from pinq_service.llm import (
    QUESTIONER_ROLE,
    LLMFactory,
    check_rates,
    load_price_table,
    make_llm_factory,
    price_fix,
    sent_as,
    unpriced,
)
from pinq_service.probe import (
    GATEWAY_PROBE_MAX_TOKENS,
    GATEWAY_PROBE_MESSAGE,
    gateway_roles,
    get_models,
    run_probe,
    served_names,
)
from pinq_service.settings import PROFILES, Settings, SettingsError, env_name

Status = Literal["PASS", "FAIL", "WARN", "SKIP", "INFO"]
TLS_VARS = ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "SSL_VERIFY")
HTTP_TIMEOUT_S = 5.0
TLS_FIX = "SSL_CERT_FILE=<PEM bundle: certifi's roots plus your CA>"
_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata", "instance-data"})
# The settings field each role's model comes from.
ROLE_FIELDS = {
    "questioner": "questioner_model",
    "drafter": "drafter_model",
    "answerer": "answerer_model",
    "router": "router_model",
    "attributor": "attribution_model",
}


@dataclass(frozen=True, slots=True)
class Check:
    name: str
    status: Status
    detail: str
    fix: str = ""  # the variable to set, or the command to run


def key_hint(key: str) -> str:
    """What may be shown of a key: the first 8 hex characters of its sha256."""
    return f"sha256 {hashlib.sha256(key.encode()).hexdigest()[:8]}..."


# --------------------------------------------------------------------------- failure names


def _chain(e: BaseException) -> Iterator[BaseException]:
    seen: set[int] = set()
    todo: list[BaseException | None] = [e]
    while todo and len(seen) < 16:
        x = todo.pop()
        if x is None or id(x) in seen:
            continue
        seen.add(id(x))
        yield x
        todo += [x.__cause__, x.__context__, getattr(x, "original_exception", None)]


def _is_tls_untrusted(e: BaseException) -> bool:
    return any(
        isinstance(x, ssl.SSLCertVerificationError) or "CERTIFICATE_VERIFY_FAILED" in str(x)
        for x in _chain(e)
    )


def _status_of(e: BaseException) -> int | None:
    for x in _chain(e):
        status = getattr(x, "status_code", None)
        if isinstance(status, int):
            return status
        response = getattr(x, "response", None)
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def _http_failure(
    status: int, body: str, *, key_var: str, key: str | None, model_var: str
) -> tuple[str, str]:
    """(detail, fix) for an HTTP error status from a model endpoint."""
    low = body.lower()
    if status == 401 and any(m in low for m in _INFRA_AUTH_MARKERS):
        return (
            "the gateway's own infrastructure failed (HTTP 401 with a database/connector "
            "error): an outage, not the key",
            "retry later; ask the gateway's operator",
        )
    if status == 401:
        why = (
            ", token_not_found_in_db: the gateway does not know it"
            if ("token_not_found_in_db" in low)
            else ""
        )
        shown = f"{key_var} ({key_hint(key)})" if key else f"{key_var} (unset)"
        return f"key rejected (HTTP 401{why}): {shown}", key_var
    if status == 403:
        return (
            "forbidden (HTTP 403): the key may not use this model, or the gateway does not "
            "serve that name (a 403 can be a name miss)",
            f"{model_var} or {key_var}",
        )
    if status == 404:
        return "not found (HTTP 404): the model name or the base URL is wrong", model_var
    if status == 429:
        return "rate limited or over budget (HTTP 429)", "retry later, or raise the key's budget"
    return f"HTTP {status}", model_var


def describe_failure(
    e: BaseException, *, key_var: str, key: str | None, url_var: str, model_var: str
) -> tuple[str, str]:
    """(detail, fix) for an exception from a model endpoint or a model call. Upstream text is
    matched, never shown."""
    if _is_tls_untrusted(e):
        return (
            "TLS: the server's certificate is not trusted by this Python "
            "(CERTIFICATE_VERIFY_FAILED; a corporate CA?)",
            TLS_FIX,
        )
    if is_infrastructure_auth_error(e):
        return _http_failure(401, "error in connector", key_var=key_var, key=key, model_var="")
    status = _status_of(e)
    if status is not None and status >= 400:
        return _http_failure(status, str(e), key_var=key_var, key=key, model_var=model_var)
    if any(isinstance(x, httpx.TimeoutException | TimeoutError) for x in _chain(e)):
        return f"timed out ({type(e).__name__})", url_var
    if any(isinstance(x, httpx.ConnectError | ConnectionError) for x in _chain(e)):
        return f"unreachable ({type(e).__name__})", url_var
    return f"failed ({type(e).__name__})", model_var


# --------------------------------------------------------------------------- offline


def _load(env: Mapping[str, str]) -> tuple[Settings | None, list[Check]]:
    try:
        return Settings.from_env(env), []
    except SettingsError as e:
        names = re.findall(r"PINQ_SEEK_[A-Z0-9_]+", str(e))
        return None, [Check("settings", "FAIL", str(e), ", ".join(names))]
    except ValidationError as e:
        out = []
        for err in e.errors(include_input=False, include_url=False):
            loc = [str(p) for p in err["loc"]]
            msg = str(err["msg"])
            named = re.findall(r"PINQ_SEEK_[A-Z0-9_]+", msg)
            fix = env_name(loc[0]) if loc else (named[0] if named else "")
            out.append(Check("settings", "FAIL", msg, fix))
        return None, out


def _origin(s: Settings, field: str, env: Mapping[str, str]) -> str:
    if env.get(env_name(field)) is not None:
        return "set"
    if field in PROFILES[s.profile] or (field == "self_hosted_models" and s.profile != "custom"):
        return "profile"
    return "default"


def _roles(s: Settings) -> list[str]:
    return ["questioner"] + [r for r in gateway_roles(s)]


def _role_model(s: Settings, role: str) -> str:
    if role == "attributor":
        return s.attribution_model or s.answerer_model
    return str(getattr(s, ROLE_FIELDS[role]))


def _profile_checks(s: Settings, env: Mapping[str, str]) -> list[Check]:
    out = [Check("profile", "INFO", f"{s.profile} ({_origin(s, 'profile', env)})")]
    efforts = {
        "drafter": s.drafter_reasoning_effort,
        "answerer": s.answerer_reasoning_effort,
        "router": s.router_reasoning_effort,
        "attributor": s.attributor_reasoning_effort,
    }
    for role in _roles(s):
        field = ROLE_FIELDS[role]
        model = _role_model(s, role) or "(none)"
        if role == "questioner":
            where = (
                f"gateway, json_mode={'on' if s.questioner_json else 'off'}, "
                f"reask={'on' if s.questioner_reasks_enabled else 'off'}"
                if s.questioner_on_gateway
                else f"self-hosted at {s.questioner_base_url or '(no base URL)'}"
            )
            effort = s.questioner_effort
        else:
            where, effort = "gateway", efforts[role]
        out.append(
            Check(
                f"role {role}",
                "INFO",
                f"{model} [{_origin(s, field, env)}]; {where}; effort {effort}",
            )
        )
    return out


# Models measured to judge badly for the `dossier` format, by the end of their name (docs/
# SEEK_DOSSIER.md, "Which model judges").
WEAK_JUDGES = {"gpt-oss-120b": "saw 8 of 23 rules that applied; Claude Haiku 5.5 saw 23"}


def _judge_check(s: Settings) -> Check:
    """Who gives the `dossier` format's verdicts: what it misses, no other step finds again."""
    judge, backup = s.assessor_route or "(none)", s.dossier_backup("assessor")
    said = {
        m: f" ({m.rsplit('/', 1)[-1]} {why})"
        for m in (judge, backup)
        for end, why in WEAK_JUDGES.items()
        if m.endswith(end)
    }
    detail = f"{judge}{said.get(judge, '')}; backup {backup or 'none'}{said.get(backup, '')}"
    if judge in said:
        fix = f"{env_name('dossier_assessor_model')}: another model, if you serve `format=dossier`"
        return Check("dossier judge", "WARN", detail, fix)
    return Check("dossier judge", "INFO", detail)


def _price_check(s: Settings) -> Check:
    shown = {QUESTIONER_ROLE: "questioner"}  # the client's role name -> the settings'
    try:
        table = load_price_table(s)
        missing = unpriced(s, table)
        if not missing:
            check_rates(s, table)
    except Exception as e:
        return Check("prices", "FAIL", f"price table: {e}", env_name("price_table"))
    if missing:
        # the roles every request uses, and any other whose own model is the unpriced one
        named = {shown.get(r, r): m for r, m in missing.items()}
        main = {r: m for r, m in named.items() if r in _roles(s)}
        main |= {r: m for r, m in named.items() if m not in main.values()}
        return Check(
            "prices",
            "FAIL",
            f"no price for {', '.join(f'{r}={m}' for r, m in main.items())} "
            "(an unpriced model is refused at start)",
            price_fix(dict.fromkeys(main.values())),
        )
    routed = {_role_model(s, r) for r in _roles(s)}
    free = sorted(m for m in routed if s.model_prices.get(m) == "free")
    unknown = sorted(m for m in routed if s.model_prices.get(m) == "unknown")
    note = f"; declared free: {', '.join(free)}" if free else ""
    if unknown:
        return Check(
            "prices",
            "WARN",
            f"declared unknown: {', '.join(unknown)}: their calls are left out of cost_usd "
            f"(usage.cost_unknown_calls counts them) and max_cost_usd does not bound them{note}",
            f"rates for them in {env_name('model_prices')}",
        )
    return Check("prices", "PASS", f"every routed model is priced{note}")


def _prompt_check(s: Settings, env: Mapping[str, str]) -> Check:
    from pinq_service.promptset import check_prompt_set

    try:
        check_prompt_set(env, answer_template=s.answer_template)
    except Exception as e:
        return Check("prompts", "FAIL", str(e), "unset PI_PROMPT_OVERLAY")
    return Check("prompts", "PASS", "the shipped prompt set")


def _key_checks(s: Settings, env: Mapping[str, str]) -> list[Check]:
    out = []
    key = s.api_key(env)
    if key:
        out.append(Check("gateway key", "PASS", f"{s.llm_api_key_env} is set ({key_hint(key)})"))
    else:
        out.append(
            Check(
                "gateway key",
                "FAIL",
                f"{s.llm_api_key_env} (named by {env_name('llm_api_key_env')}) is unset or blank",
                s.llm_api_key_env,
            )
        )
    if not s.questioner_on_gateway and s.questioner_api_key_env:
        qkey = s.questioner_api_key(env)
        out.append(
            Check(
                "questioner key",
                "PASS" if qkey else "FAIL",
                f"{s.questioner_api_key_env} is set ({key_hint(qkey)})"
                if qkey
                else f"{s.questioner_api_key_env} is unset or blank",
                "" if qkey else s.questioner_api_key_env,
            )
        )
    return out


def _tls_check(env: Mapping[str, str]) -> Check:
    cert_file = env.get("SSL_CERT_FILE")
    if cert_file:
        if not Path(cert_file).is_file():
            return Check(
                "tls",
                "FAIL",
                "SSL_CERT_FILE names no file: litellm then silently trusts certifi only "
                "(and httpx refuses to start a connection)",
                "SSL_CERT_FILE",
            )
        return Check("tls", "PASS", "CA bundle from SSL_CERT_FILE (every role, probe, sources)")
    if (env.get("SSL_VERIFY") or "").strip().lower() in ("false", "0", "no"):
        return Check(
            "tls",
            "WARN",
            "SSL_VERIFY disables certificate checks for the model roles",
            "unset SSL_VERIFY; trust the CA with " + TLS_FIX,
        )
    ignored = [v for v in ("SSL_CERT_DIR", "REQUESTS_CA_BUNDLE") if env.get(v)]
    if ignored:
        return Check(
            "tls",
            "WARN",
            f"{', '.join(ignored)} is set but litellm (the model roles) does not read it",
            TLS_FIX,
        )
    return Check("tls", "PASS", "certifi's bundle (set SSL_CERT_FILE for a corporate CA)")


def _writable(path: Path) -> bool:
    p = path
    while not p.exists() and p != p.parent:
        p = p.parent
    return p.is_dir() and os.access(p, os.W_OK | os.X_OK)


def _store_checks(s: Settings) -> list[Check]:
    out = []
    for name, field in (("run store", "runstore_dir"), ("collections store", "collections_dir")):
        path = getattr(s, field)
        ok = _writable(path)
        out.append(
            Check(
                name,
                "PASS" if ok else "FAIL",
                f"{path} {'is writable' if ok else 'cannot be written'}",
                "" if ok else env_name(field),
            )
        )
    return out


def _tenant_checks(s: Settings) -> tuple[list[Check], list[Any]]:
    from pinq_service.tenants import TenantsError, read_tenants

    try:
        tenants = read_tenants(s.tenants_file)
    except TenantsError as e:
        return [
            Check(
                "tenants",
                "FAIL",
                str(e),
                "pinq-seek tenants add --id <id> --key-file <file> (or "
                f"{env_name('tenants_file')})",
            )
        ], []
    if not tenants:
        return [
            Check(
                "tenants",
                "FAIL",
                "no tenant: every request would be 401",
                "pinq-seek tenants add --id <id> --key-file <file>",
            )
        ], []
    out = [
        Check("tenants", "PASS", f"{len(tenants)} tenant(s): {', '.join(t.id for t in tenants)}")
    ]
    missing = [
        f"{t.id}/{c}"
        for t in tenants
        for c in t.collections
        if not (s.collections_dir / t.id / c / "manifest.json").is_file()
    ]
    n = sum(len(t.collections) for t in tenants)
    if missing:
        out.append(
            Check(
                "collections",
                "FAIL",
                f"enabled but not registered: {', '.join(missing)}",
                "pinq-seek index <dir> --tenant <id> --name <collection>",
            )
        )
    elif n:
        out.append(Check("collections", "PASS", f"{n} enabled collection(s) registered"))
        # the agent listing and the client's tool name no source: they read the defaults
        bare = [t for t in tenants if t.collections and not t.default_sources]
        if bare:
            out.append(
                Check(
                    "default source",
                    "WARN",
                    f"none for {', '.join(t.id for t in bare)}: a request that names no sources "
                    "(every call of an agent's tool) is refused 422 no_usable_sources",
                    f"pinq-seek collections default --tenant {bare[0].id} "
                    f"--name {bare[0].collections[0]}",
                )
            )
    else:
        out.append(
            Check(
                "collections",
                "WARN",
                "no hosted collection is enabled: requests must name URL sources",
                "pinq-seek index <dir> --tenant <id>",
            )
        )
    return out, list(tenants)


def _allowlist_checks(s: Settings) -> list[Check]:
    bad, loopback = [], []
    for entry in s.egress_allow_hosts:
        host, _ = parse_allow_host(entry)
        if host in _METADATA_HOSTS:
            bad.append(entry)
            continue
        try:
            ip = ipaddress.ip_address(host)
        except ValueError:
            continue
        if ip.is_loopback:
            loopback.append(entry)
        elif _never_allowed(ip):
            bad.append(entry)
    out = []
    var = env_name("egress_allow_hosts")
    if bad:
        out.append(
            Check(
                "egress allowlist",
                "FAIL",
                f"{', '.join(bad)}: a link-local or metadata address, open to every caller's "
                "source URLs (an allowlisted host skips the address checks)",
                var,
            )
        )
    elif loopback:
        out.append(
            Check(
                "egress allowlist",
                "WARN",
                f"{', '.join(loopback)}: callers' source URLs can reach services on this host",
                var,
            )
        )
    else:
        out.append(Check("egress allowlist", "PASS", f"{len(s.egress_allow_hosts)} host(s)"))
    if s.egress_allow_private:
        out.append(
            Check(
                "egress private",
                "WARN",
                "callers' source URLs may reach private addresses (SSRF surface)",
                env_name("egress_allow_private") + "=false unless needed",
            )
        )
    return out


def _fd_check(s: Settings) -> Check:
    from pinq_service.cli import required_fds

    need = required_fds(s)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    if soft >= need or hard == resource.RLIM_INFINITY or hard >= need:
        shown = "unlimited" if hard == resource.RLIM_INFINITY else str(hard)
        return Check("file descriptors", "PASS", f"{need} needed; soft {soft}, hard {shown}")
    return Check(
        "file descriptors",
        "WARN",
        f"{need} needed, hard limit {hard}: serve lowers its connection limit or refuses",
        f"ulimit -n {need} (Docker: --ulimit nofile={need}:{need})",
    )


def _threads_check(s: Settings) -> Check:
    n, why = (s.embed_threads, env_name("embed_threads")) if s.embed_threads else allowed_cores()
    return Check(
        "embedding threads",
        "INFO",
        f"{n}: {why}"
        if n
        else f"onnxruntime's own number: nothing limits this process to fewer than the "
        f"{os.cpu_count()} cores of the machine",
    )


# --------------------------------------------------------------------------- endpoints


def _listing(
    name: str,
    url: str,
    key: str | None,
    *,
    key_var: str,
    url_var: str,
    transport: httpx.BaseTransport | None,
    key_header: str = "",
) -> tuple[Check, set[str] | None, list[dict[str, Any]]]:
    """GET <base>/models: (the check, the listed ids or None, the entries)."""
    try:
        resp = get_models(url, key, transport, key_header=key_header)
    except Exception as e:
        detail, fix = describe_failure(e, key_var=key_var, key=key, url_var=url_var, model_var="")
        return Check(name, "FAIL", detail, fix), None, []
    if resp.status_code == 200:
        try:
            entries = [d for d in resp.json().get("data") if isinstance(d, dict)]
        except Exception:
            return Check(name, "WARN", "reachable; /models is not a model list"), None, []
        return (
            Check(name, "PASS", f"reachable; key accepted; {len(entries)} model(s) listed"),
            {str(d.get("id")) for d in entries},
            entries,
        )
    if resp.status_code == 404:
        return (
            Check(name, "WARN", "reachable; no /models listing (--probe checks the roles)"),
            None,
            [],
        )
    detail, fix = _http_failure(
        resp.status_code, resp.text, key_var=key_var, key=key, model_var=url_var
    )
    return Check(name, "FAIL", detail, fix), None, []


MAX_NAMES = 20  # of the models a gateway lists, shown when a role's is not among them


def _names(listed: set[str]) -> str:
    """The listed model ids, printable and bounded: they are the gateway's text."""
    names = ["".join(c for c in n if c.isprintable())[:60] for n in sorted(listed)]
    more = f" and {len(names) - MAX_NAMES} more" if len(names) > MAX_NAMES else ""
    return ", ".join(names[:MAX_NAMES]) + more


def _endpoint_checks(
    s: Settings, env: Mapping[str, str], transport: httpx.BaseTransport | None
) -> list[Check]:
    out: list[Check] = []
    roles = [r for r in _roles(s) if r != "questioner" or s.questioner_on_gateway]
    by_url: dict[str, list[str]] = {}  # the shared URL first, then each role's own
    if s.llm_base_url:
        by_url[s.llm_base_url] = []
    for role in roles:
        if url := s.base_url_for(role):
            by_url.setdefault(url, []).append(role)
    for url, served_roles in by_url.items():
        if not served_roles:
            continue  # every role has a URL of its own
        shared = url == s.llm_base_url
        check, listed, _ = _listing(
            "gateway endpoint" if shared else f"endpoint {'+'.join(served_roles)}",
            url,
            s.api_key(env),
            key_var=s.llm_api_key_env,
            url_var=env_name("llm_base_url" if shared else "role_base_urls"),
            transport=transport,
            key_header=s.llm_api_key_header,
        )
        out.append(check)
        if listed is None:
            continue
        has = f", which has: {_names(listed)}"  # once: the next roles' rows do not repeat it
        for role in served_roles:
            model, field = _role_model(s, role), env_name(ROLE_FIELDS[role])
            sent = sent_as(model)
            if sent in listed:
                out.append(Check(f"listed {role}", "PASS", f"{model} is listed"))
            elif model in listed:  # the provider's own name, read as protocol/name
                became = f"is sent as {sent}" if sent else "cannot be sent"
                out.append(
                    Check(
                        f"listed {role}",
                        "WARN" if sent else "FAIL",
                        f"{model} {became}: the part before the first / names a protocol "
                        "(openai/ for this URL), and the provider's own name follows it",
                        f"{field}=openai/{model}",
                    )
                )
            else:
                what = f"{model} is not listed by the gateway{has}"
                out.append(Check(f"listed {role}", "WARN", what, field))
                has = ""
    if not s.questioner_on_gateway and s.questioner_base_url:
        qkey = s.questioner_api_key(env)
        check, listed, entries = _listing(
            "questioner endpoint",
            s.questioner_base_url,
            qkey,
            key_var=s.questioner_api_key_env or env_name("questioner_api_key_env"),
            url_var=env_name("questioner_base_url"),
            transport=transport,
        )
        out.append(check)
        if listed is not None:
            mine = [d for d in entries if d.get("id") in served_names(s.questioner_model)]
            sha = s.questioner_adapter_sha
            if not mine:
                out.append(
                    Check(
                        "listed questioner",
                        "FAIL",
                        f"vLLM does not serve {s.questioner_model!r}",
                        "vLLM --lora-modules, or " + env_name("questioner_model"),
                    )
                )
            elif sha and not any(sha in str(d) for d in mine):
                out.append(
                    Check(
                        "listed questioner",
                        "FAIL",
                        "the served adapter's path does not carry the adapter sha",
                        env_name("questioner_adapter_sha") + " or the adapter directory name",
                    )
                )
            else:
                out.append(Check("listed questioner", "PASS", f"{s.questioner_model} is served"))
    return out


def _source_checks(
    s: Settings, tenants: list[Any], transport: httpx.BaseTransport | None, offline: bool
) -> list[Check]:
    specs = [
        (t.id, spec) for t in tenants for spec in t.default_sources if getattr(spec, "url", None)
    ]
    if not specs:
        return []
    if offline:
        return [
            Check("default sources", "SKIP", f"{len(specs)} URL source(s); not checked offline")
        ]
    out = []
    policy = EgressPolicy.from_settings(s)
    for tenant, spec in specs:
        label = f"source {tenant}/{spec.name or spec.type}"
        url = str(spec.url)
        try:
            policy.check(url, timeout_s=s.call_timeout_s)
        except EgressDenied as e:
            out.append(
                Check(
                    label,
                    "FAIL",
                    f"refused by the egress policy: {e}",
                    env_name("egress_allow_hosts"),
                )
            )
            continue
        except Exception as e:
            out.append(Check(label, "FAIL", f"does not resolve ({type(e).__name__})", "DNS"))
            continue
        try:
            with httpx.Client(transport=transport, timeout=HTTP_TIMEOUT_S) as client:
                resp = client.get(url)
            out.append(Check(label, "PASS", f"reachable (HTTP {resp.status_code})"))
        except Exception as e:
            detail, fix = describe_failure(
                e, key_var="", key=None, url_var="the tenant's source", model_var=""
            )
            out.append(Check(label, "FAIL", detail, fix))
    return out


# --------------------------------------------------------------------------- --probe


def _probe_checks(
    s: Settings,
    env: Mapping[str, str],
    llm_factory: LLMFactory | None,
    transport: httpx.BaseTransport | None,
) -> list[Check]:
    try:
        factory = llm_factory or make_llm_factory(s, env)
        llm = factory(BudgetLedger(cap=1))
    except Exception as e:
        return [Check("probe", "FAIL", f"the model clients do not build ({type(e).__name__})")]
    out = []
    for role in _roles(s):
        on_gateway = role != "questioner" or s.questioner_on_gateway
        key_var = s.llm_api_key_env if on_gateway else (s.questioner_api_key_env or "")
        key = s.api_key(env) if on_gateway else s.questioner_api_key(env)
        url_field = "role_base_urls" if s.base_url_for(role) != s.llm_base_url else "llm_base_url"
        url_var = env_name(url_field if on_gateway else "questioner_base_url")
        try:
            llm.complete(
                role=QUESTIONER_ROLE if role == "questioner" else role,
                messages=[{"role": "user", "content": GATEWAY_PROBE_MESSAGE}],
                seed=0,
                max_tokens=GATEWAY_PROBE_MAX_TOKENS,
            )
        except Exception as e:
            detail, fix = describe_failure(
                e, key_var=key_var, key=key, url_var=url_var, model_var=env_name(ROLE_FIELDS[role])
            )
            out.append(Check(f"probe {role}", "FAIL", f"{_role_model(s, role)}: {detail}", fix))
            continue
        out.append(Check(f"probe {role}", "PASS", f"{_role_model(s, role)} answered"))
    if any(c.status == "FAIL" for c in out):
        return out
    result = run_probe(s, factory, env=env, transport=transport)
    out.append(
        Check(
            "readiness probe",
            "PASS" if result.ok else "FAIL",
            result.detail,
            "" if result.ok else "see the rows above and docs/SEEK.md",
        )
    )
    return out


# --------------------------------------------------------------------------- the command


def run_doctor(
    *,
    offline: bool = False,
    probe: bool = False,
    env: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
    llm_factory: LLMFactory | None = None,
) -> list[Check]:
    env = os.environ if env is None else env
    settings, out = _load(env)
    if settings is None:
        return out
    s = settings
    out += _profile_checks(s, env)
    problems = s.production_problems()
    out += [Check("config", "FAIL", why, var) for var, why in problems]
    if not problems:
        out.append(Check("config", "PASS", "routes, nonce secret and gateway URL are set"))
    out.append(_judge_check(s))
    out.append(_price_check(s))
    out.append(_prompt_check(s, env))
    out += _key_checks(s, env)
    out.append(_tls_check(env))
    out += _store_checks(s)
    tenant_checks, tenants = _tenant_checks(s)
    out += tenant_checks
    out += _allowlist_checks(s)
    out.append(_fd_check(s))
    out.append(_threads_check(s))
    if offline:
        out.append(Check("gateway endpoint", "SKIP", "--offline"))
    else:
        out += _endpoint_checks(s, env, transport)
    out += _source_checks(s, tenants, transport, offline)
    if probe and not offline:
        out += _probe_checks(s, env, llm_factory, transport)
    return out


def render(checks: list[Check], *, probe: bool, offline: bool = False) -> str:
    """The table: status, check, detail; a failure's fix on the line below it."""
    w0 = max(len(c.status) for c in checks)
    w1 = max(len(c.name) for c in checks)
    lines = []
    for c in checks:
        lines.append(f"{c.status:<{w0}}  {c.name:<{w1}}  {c.detail}")
        if c.fix and c.status in ("FAIL", "WARN"):
            lines.append(f"{'':<{w0}}  {'':<{w1}}  fix: {c.fix}")
    n_fail = sum(c.status == "FAIL" for c in checks)
    n_warn = sum(c.status == "WARN" for c in checks)
    lines.append("")
    lines.append(
        "--probe sent one tiny completion per role (at most 16 output tokens each, billed by "
        "the gateway), then the readiness probe."
        if probe
        else (
            "Configuration checks only (--offline)"
            if offline
            else "Configuration and endpoint checks only"
        )
        + ": no model call was made (--probe sends one tiny "
        "completion per role: a few tokens, billed)."
    )
    lines.append(f"{n_fail} failed, {n_warn} warning(s).")
    return "\n".join(lines)
