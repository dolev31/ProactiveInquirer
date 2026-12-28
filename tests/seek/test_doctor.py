"""`pinq-seek doctor`: every check names its fix, nothing secret is printed, nothing is
spent without --probe, and the two field failures (an untrusted corporate CA, a rejected
key) are named as such."""

from __future__ import annotations

import hashlib
import json
import os
import ssl
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.seek.test_driver import LLMs

from pinq_service import cli, doctor
from pinq_service.doctor import Check

GW_KEY = "sk-gateway-" + "g" * 40  # pragma: allowlist secret
TENANT_KEY = "doctor-key-" + "t" * 40
NONCE = "a-deployment-nonce-secret-" + "n" * 20  # pragma: allowlist secret
SHA8 = hashlib.sha256(GW_KEY.encode()).hexdigest()[:8]


@pytest.fixture(autouse=True)
def seek_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_") or k in doctor.TLS_VARS or k == "LITELLM_API_KEY":
            monkeypatch.delenv(k)
    monkeypatch.setenv("PINQ_SEEK_TENANTS_FILE", str(tmp_path / "tenants.json"))
    monkeypatch.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", str(tmp_path / "runs"))
    return tmp_path


def gateway(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A complete gateway-profile deployment: tenant, a registered collection, the key."""
    monkeypatch.setenv("PINQ_SEEK_PROFILE", "gateway")
    monkeypatch.setenv("PINQ_SEEK_LLM_BASE_URL", "https://gw.example/v1")
    monkeypatch.setenv("PINQ_SEEK_ANSWER_NONCE_SECRET", NONCE)
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    key = tmp_path / "t.key"
    key.write_text(TENANT_KEY)
    assert cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key)]) == 0
    docs = tmp_path / "notes"
    docs.mkdir()
    (docs / "a.md").write_text("# A\ntext\n")
    assert cli.main(["index", str(docs), "--tenant", "acme"]) == 0


class Refuse(httpx.BaseTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"doctor made a network call offline: {request.url}")


class Models(httpx.BaseTransport):
    """A gateway's /v1/models: 200 with the given ids, or a status with a body."""

    def __init__(self, ids: list[str] | None = None, status: int = 200, body: Any = None) -> None:
        self.ids, self.status, self.body = ids or [], status, body
        self.auth: list[str] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.auth.append(request.headers.get("authorization", ""))
        if self.status != 200:
            return httpx.Response(self.status, json=self.body, request=request)
        return httpx.Response(200, json={"data": [{"id": i} for i in self.ids]}, request=request)


class UntrustedCA(httpx.BaseTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        cause = ssl.SSLCertVerificationError(
            1,
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed "
            "certificate in certificate chain",
        )
        raise httpx.ConnectError("certificate verify failed") from cause


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {c.name: c for c in checks}


def failing(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.status == "FAIL"]


# ----------------------------------------------------------------- offline


def test_an_empty_environment_names_every_variable_to_set(
    capsys: pytest.CaptureFixture[str],
) -> None:
    checks = doctor.run_doctor(offline=True, transport=Refuse())
    fixes = {c.fix for c in failing(checks)}
    assert {"PINQ_SEEK_QUESTIONER_MODEL", "PINQ_SEEK_ANSWER_NONCE_SECRET"} <= fixes
    assert "PINQ_SEEK_LLM_BASE_URL" in fixes
    assert cli.main(["doctor", "--offline"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "PINQ_SEEK_PROFILE=gateway" in out


def test_a_complete_gateway_deployment_passes_offline_and_prints_no_secret(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway(monkeypatch, seek_env)
    capsys.readouterr()
    checks = doctor.run_doctor(offline=True, transport=Refuse())
    assert failing(checks) == []
    got = by_name(checks)
    assert got["profile"].detail.startswith("gateway")
    assert "openai/aws/claude-haiku-5-5" in got["role questioner"].detail
    assert "profile" in got["role questioner"].detail  # where the value came from
    assert got["gateway key"].status == "PASS" and SHA8 in got["gateway key"].detail
    assert got["collections"].status == "PASS"
    assert got["gateway endpoint"].status == "SKIP"
    assert cli.main(["doctor", "--offline"]) == 0
    out = capsys.readouterr().out
    for secret in (GW_KEY, NONCE, TENANT_KEY):
        assert secret not in out
    assert "no model call was made" in out


def test_a_model_that_was_measured_to_judge_badly_is_named(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    """Of 23 rules that applied, gpt-oss-120b saw 8 and Claude Haiku 5.5 all. A deployment whose only
    gateway model it is got dossiers that look whole and are not."""
    gateway(monkeypatch, seek_env)
    judge = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["dossier judge"]
    assert judge.status == "INFO" and "claude-haiku-5-5" in judge.detail
    assert "gpt-oss-120b" in judge.detail and "8 of 23" in judge.detail  # its backup
    monkeypatch.setenv("PINQ_SEEK_DOSSIER_BACKUP_MODEL", "none")
    judge = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["dossier judge"]
    assert judge.status == "INFO" and "8 of 23" not in judge.detail
    monkeypatch.setenv("PINQ_SEEK_DOSSIER_ASSESSOR_MODEL", "openai/aws/gpt-oss-120b")
    judge = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["dossier judge"]
    assert judge.status == "WARN" and "8 of 23" in judge.detail
    assert judge.fix.startswith("PINQ_SEEK_DOSSIER_ASSESSOR_MODEL")


def test_settings_that_do_not_load_are_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_POOL_SIZ", "4")
    (c,) = failing(doctor.run_doctor(offline=True, transport=Refuse()))
    assert c.fix == "PINQ_SEEK_POOL_SIZ" and "unknown" in c.detail
    monkeypatch.delenv("PINQ_SEEK_POOL_SIZ")
    monkeypatch.setenv("PINQ_SEEK_POOL_SIZE", "0")
    (c,) = failing(doctor.run_doctor(offline=True, transport=Refuse()))
    assert c.fix == "PINQ_SEEK_POOL_SIZE" and "0" not in c.detail.replace("than 0", "")
    monkeypatch.delenv("PINQ_SEEK_POOL_SIZE")
    monkeypatch.setenv("PINQ_SEEK_PROFILE", "gateway")
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_BASE_URL", "http://vllm:8000/v1")
    (c,) = failing(doctor.run_doctor(offline=True, transport=Refuse()))
    assert "PINQ_SEEK_QUESTIONER_BASE_URL" in c.detail


def test_a_missing_key_an_unpriced_model_and_unregistered_collections_fail(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)
    monkeypatch.delenv("LITELLM_API_KEY")
    monkeypatch.setenv("PINQ_SEEK_DRAFTER_MODEL", "openai/some-unpriced-model")
    tenants = json.loads((seek_env / "tenants.json").read_text())
    tenants["tenants"][0]["collections"].append("wiki")
    (seek_env / "tenants.json").write_text(json.dumps(tenants))
    got = by_name(doctor.run_doctor(offline=True, transport=Refuse()))
    assert got["gateway key"].status == "FAIL" and got["gateway key"].fix == "LITELLM_API_KEY"
    assert got["prices"].status == "FAIL" and "PINQ_SEEK_PRICE_TABLE" in got["prices"].fix
    assert got["collections"].status == "FAIL"
    assert "pinq-seek index" in got["collections"].fix and "wiki" in got["collections"].detail


def test_allowlists_that_open_the_metadata_address_fail(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_HOSTS", '["169.254.169.254", "search.internal"]')
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_PRIVATE", "true")
    got = by_name(doctor.run_doctor(offline=True, transport=Refuse()))
    assert got["egress allowlist"].status == "FAIL"
    assert "169.254.169.254" in got["egress allowlist"].detail
    assert got["egress allowlist"].fix == "PINQ_SEEK_EGRESS_ALLOW_HOSTS"
    assert got["egress private"].status == "WARN"


def test_a_ca_bundle_that_does_not_exist_is_named(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    """litellm silently falls back to certifi when SSL_CERT_FILE names no file (httpx raises):
    the corporate CA the operator meant to add is then not trusted for the model calls."""
    gateway(monkeypatch, seek_env)
    monkeypatch.setenv("SSL_CERT_FILE", str(seek_env / "missing.pem"))
    got = by_name(doctor.run_doctor(offline=True, transport=Refuse()))
    assert got["tls"].status == "FAIL" and got["tls"].fix == "SSL_CERT_FILE"
    monkeypatch.delenv("SSL_CERT_FILE")
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", str(seek_env / "corp.pem"))
    got = by_name(doctor.run_doctor(offline=True, transport=Refuse()))
    assert got["tls"].status == "WARN" and "SSL_CERT_FILE" in got["tls"].fix


# ----------------------------------------------------------------- the endpoints (free)


def test_the_gateway_listing_checks_reachability_and_names_without_spending(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)
    t = Models(["aws/claude-haiku-5-5", "aws/gpt-oss-120b"])
    got = by_name(doctor.run_doctor(transport=t))
    assert got["gateway endpoint"].status == "PASS"
    assert got["listed questioner"].status == "PASS" and got["listed drafter"].status == "PASS"
    assert t.auth == [f"Bearer {GW_KEY}"]  # the key is sent, never printed
    got = by_name(doctor.run_doctor(transport=Models(["aws/gpt-oss-120b"])))
    assert got["listed questioner"].status == "WARN"


def test_a_rejected_key_is_reported_as_such_with_only_a_hash_prefix(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway(monkeypatch, seek_env)
    body = {"error": {"message": "Authentication Error, token_not_found_in_db", "code": "401"}}
    c = by_name(doctor.run_doctor(transport=Models(status=401, body=body)))["gateway endpoint"]
    assert c.status == "FAIL" and "key rejected" in c.detail
    assert "token_not_found_in_db" in c.detail and SHA8 in c.detail and GW_KEY not in c.detail
    assert c.fix == "LITELLM_API_KEY"
    # the gateway's own outage also answers 401: not the key (litellm_client's markers)
    body = {"error": {"message": "Error in connector: Error querying the database"}}
    c = by_name(doctor.run_doctor(transport=Models(status=401, body=body)))["gateway endpoint"]
    assert c.status == "FAIL" and "key rejected" not in c.detail and "infrastructure" in c.detail


def test_an_untrusted_corporate_ca_is_named_with_its_fix(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)
    c = by_name(doctor.run_doctor(transport=UntrustedCA()))["gateway endpoint"]
    assert c.status == "FAIL" and "CERTIFICATE_VERIFY_FAILED" in c.detail
    assert c.fix.startswith("SSL_CERT_FILE")


# ----------------------------------------------------------------- --probe (costs tokens)


class AuthenticationError(Exception):
    """What litellm raises for a 401, as doctor sees it: a status_code and a message. (Not
    litellm's own class: test_deadline swaps the litellm module, and doctor reads only the
    status, the message and the cause chain.)"""

    status_code = 401


class APIConnectionError(Exception):
    status_code = 500  # litellm's connection errors carry 500: the TLS check must come first


class Raising:
    """An LLM whose roles fail as litellm reports a rejected key / an untrusted CA."""

    def __init__(self, errors: dict[str, BaseException]) -> None:
        self.errors = errors
        self.roles: list[str] = []

    def __call__(self, ledger: Any) -> Raising:
        return self

    def complete(self, *, role: str, **kw: Any) -> Any:
        self.roles.append(role)
        if role in self.errors:
            raise self.errors[role]
        raise AssertionError("not scripted")


def test_probe_reports_each_role_and_says_it_costs_tokens(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway(monkeypatch, seek_env)
    rejected = AuthenticationError("AuthenticationError: OpenAIException - token_not_found_in_db")
    tls = APIConnectionError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    fake = Raising({"inquirer": tls, "drafter": rejected, "answerer": rejected, "router": rejected})
    got = by_name(
        doctor.run_doctor(transport=Models(["aws/gpt-oss-120b"]), probe=True, llm_factory=fake)
    )
    assert "CERTIFICATE_VERIFY_FAILED" in got["probe questioner"].detail
    assert got["probe questioner"].fix.startswith("SSL_CERT_FILE")
    for role in ("drafter", "answerer", "router"):
        c = got[f"probe {role}"]
        assert c.status == "FAIL" and "key rejected" in c.detail and SHA8 in c.detail
        assert GW_KEY not in c.detail and c.fix == "LITELLM_API_KEY"
    assert "readiness probe" not in got  # not run once a role failed

    ok = LLMs(
        {r: (lambda p: "OK") for r in ("drafter", "answerer", "router")}
        | {"inquirer": lambda p: '{"action": "stop"}'}
    )
    checks = doctor.run_doctor(transport=Models([]), probe=True, llm_factory=ok)
    got = by_name(checks)
    assert all(got[f"probe {r}"].status == "PASS" for r in ("questioner", "drafter", "answerer"))
    assert got["readiness probe"].status == "PASS"
    out = doctor.render(checks, probe=True)
    assert "billed" in out


def test_without_probe_no_model_is_called(monkeypatch: pytest.MonkeyPatch, seek_env: Path) -> None:
    gateway(monkeypatch, seek_env)
    fake = Raising({})
    doctor.run_doctor(transport=Models([]), llm_factory=fake)
    assert fake.roles == []


def test_tenants_default_url_sources_are_checked_against_the_egress_policy(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    from pinq_service import egress

    gateway(monkeypatch, seek_env)
    tenants = json.loads((seek_env / "tenants.json").read_text())
    tenants["tenants"][0]["default_sources"] = [
        {"type": "mcp", "url": "https://kb.example.com/mcp/", "name": "kb"},
        {"type": "mcp", "url": "https://10.0.0.5/mcp/", "name": "lan"},
    ]
    (seek_env / "tenants.json").write_text(json.dumps(tenants))
    answers = {"kb.example.com": ["93.184.216.34"]}
    monkeypatch.setattr(
        egress, "_dns_query", lambda h, rd, lt: answers.get(h, []) if rd == "A" else []
    )

    class Anything(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            return httpx.Response(405, request=request)

    got = by_name(doctor.run_doctor(transport=Anything()))
    assert got["source acme/kb"].status == "PASS" and "405" in got["source acme/kb"].detail
    assert got["source acme/lan"].status == "FAIL"
    assert got["source acme/lan"].fix == "PINQ_SEEK_EGRESS_ALLOW_HOSTS"
    offline = by_name(doctor.run_doctor(offline=True, transport=Refuse()))
    assert offline["default sources"].status == "SKIP"


def test_the_selfhosted_adapter_is_checked_by_its_served_path(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    """docs/SEEK_QUICKSTART.md section 5: doctor checks the served name and that vLLM's
    entry (the adapter's path) carries the measured sha; not the bytes."""
    from pinq_service.settings import TRAINED_ADAPTER_SHA, TRAINED_QUESTIONER

    gateway(monkeypatch, seek_env)
    monkeypatch.setenv("PINQ_SEEK_PROFILE", "selfhosted")
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_BASE_URL", "http://vllm:8000/v1")

    class VLLM(httpx.BaseTransport):
        def __init__(self, root: str) -> None:
            self.root = root

        def handle_request(self, request: httpx.Request) -> httpx.Response:
            entry = {"id": TRAINED_QUESTIONER, "root": self.root}
            return httpx.Response(200, json={"data": [entry]}, request=request)

    path = f"/adapters/{TRAINED_QUESTIONER}-{TRAINED_ADAPTER_SHA}"
    got = by_name(doctor.run_doctor(transport=VLLM(path)))
    assert got["questioner endpoint"].status == "PASS"
    assert got["listed questioner"].status == "PASS"
    got = by_name(doctor.run_doctor(transport=VLLM(f"/adapters/{TRAINED_QUESTIONER}")))
    assert got["listed questioner"].status == "FAIL"
    assert "PINQ_SEEK_QUESTIONER_ADAPTER_SHA" in got["listed questioner"].fix


def test_doctor_reads_the_environment_it_is_given(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    """Review D: run_doctor(env=...) loads Settings from that mapping, not from os.environ
    (whose PINQ_SEEK_* variables must not leak in)."""
    monkeypatch.setenv("PINQ_SEEK_PROFILE", "selfhosted")  # the process's: must be ignored
    env = {
        "PINQ_SEEK_PROFILE": "gateway",
        "PINQ_SEEK_LLM_BASE_URL": "https://gw.example/v1",
        "PINQ_SEEK_EGRESS_ALLOW_HOSTS": '["search.internal"]',
        "PINQ_SEEK_TENANTS_FILE": str(seek_env / "tenants.json"),
        "LITELLM_API_KEY": GW_KEY,
    }
    got = by_name(doctor.run_doctor(offline=True, env=env, transport=Refuse()))
    assert got["profile"].detail.startswith("gateway (set)")
    assert got["gateway key"].status == "PASS"
    assert got["egress allowlist"].detail == "1 host(s)"
    (c,) = failing(
        doctor.run_doctor(offline=True, env={**env, "PINQ_SEEK_POOL_SIZ": "4"}, transport=Refuse())
    )
    assert c.fix == "PINQ_SEEK_POOL_SIZ"
