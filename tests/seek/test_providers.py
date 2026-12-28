"""Any OpenAI-compatible provider: a key in a header of its own, a base URL per role, and a
price that is declared (free, unknown, or rates) and never a silent zero.

Found by a first-use audit: none of it could be configured, and a misspelt rate counted as USD 0."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from tests.seek.test_doctor import GW_KEY, Models, Refuse, by_name, failing, gateway, seek_env
from tests.seek.test_driver import req, run
from tests.seek.test_llm import KEY_ENV, PRICES, _call, _settings, dispatched

from pinq.budget import BudgetLedger
from pinq_adapters.llm.litellm_client import LLMConfigError
from pinq_service import cli, doctor, redaction
from pinq_service.llm import (
    HEADER_KEY_PLACEHOLDER,
    build_client,
    load_price_table,
    make_llm_factory,
)
from pinq_service.settings import Settings, SettingsError

__all__ = ["dispatched", "seek_env"]  # fixtures

ROLES = ("inquirer", "drafter", "answerer", "router")


def gw(**kw: Any) -> Settings:
    """Every role on a gateway (no self-hosted Questioner)."""
    return _settings(
        **{
            "questioner_model": "gw/haiku",
            "questioner_base_url": "",
            "self_hosted_models": (),
            **kw,
        }
    )


def test_the_new_settings_are_empty_by_default() -> None:
    """Named as later additions by the default pins (test_anticipate_models.py, test_linked_*.py)."""
    s = Settings()
    assert (s.llm_api_key_header, s.role_base_urls, s.model_prices) == ("", {}, {})
    assert s.model_extra_body == {}


# ----------------------------------------------------------------- the key's header


def test_the_key_goes_in_the_named_header_and_not_in_the_bearer_token(dispatched: list) -> None:
    s = gw(llm_api_key_header="X-Provider-Key")
    llm = build_client(BudgetLedger(cap=8), s, env={KEY_ENV: "sekret"}, price_table=PRICES)
    for role in ROLES:
        _call(llm, role)
    for client, payload in dispatched:
        assert payload["extra_headers"] == {"X-Provider-Key": "sekret"}
        assert client._api_key == HEADER_KEY_PLACEHOLDER


def test_without_the_header_setting_the_request_is_what_it_was(dispatched: list) -> None:
    llm = build_client(BudgetLedger(cap=8), gw(), env={KEY_ENV: "sekret"}, price_table=PRICES)
    for role in ROLES:
        _call(llm, role)
    for client, payload in dispatched:
        assert "extra_headers" not in payload and client._api_key == "sekret"


def test_the_key_is_not_in_the_request_hash(dispatched: list) -> None:
    """The cache key and the telemetry's request sha are over the payload, before the header."""
    shas = []
    for key in ("sekret-one", "sekret-two"):
        led = BudgetLedger(cap=4)
        s = gw(llm_api_key_header="X-Provider-Key")
        _call(build_client(led, s, env={KEY_ENV: key}, price_table=PRICES), "drafter")
        shas.append(led.calls[0].request_sha)
    assert shas[0] == shas[1]


def test_a_self_hosted_questioner_is_never_sent_the_gateway_header(dispatched: list) -> None:
    s = _settings(llm_api_key_header="X-Provider-Key")
    llm = build_client(BudgetLedger(cap=8), s, env={KEY_ENV: "sekret"}, price_table=PRICES)
    _call(llm, "inquirer")
    ((_, payload),) = dispatched
    assert "extra_headers" not in payload


@pytest.mark.parametrize("name", ["X Key", "X:Key", "clé", "X-Key\r\nX-Other"])
def test_a_header_name_that_is_not_one_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="llm_api_key_header"):
        Settings(llm_api_key_header=name)


def test_the_header_reaches_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Through litellm, over a loopback server: the header arrives and the key is nowhere else."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen: list[dict[str, str]] = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append({k.lower(): v for k, v in self.headers.items()})
            body = json.dumps(
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        s = gw(
            llm_base_url=f"http://127.0.0.1:{server.server_port}/v1",
            llm_api_key_header="X-Provider-Key",
            drafter_model="served-model",
            model_prices={"served-model": "free"},
        )
        led = BudgetLedger(cap=4)
        llm = build_client(led, s, env={KEY_ENV: "sekret-value"}, price_table=load_price_table(s))
        _call(llm, "drafter")
    finally:
        server.shutdown()
    (headers,) = seen
    assert headers["x-provider-key"] == "sekret-value"
    assert "sekret-value" not in headers.get("authorization", "")


# ----------------------------------------------------------------- a base URL per role


def test_a_role_goes_to_its_own_base_url(dispatched: list) -> None:
    s = gw(
        role_base_urls={"questioner": "https://q.example/v1", "answerer": "https://a.example/v1"}
    )
    llm = build_client(BudgetLedger(cap=8), s, env={KEY_ENV: "k"}, price_table=PRICES)
    for role in (*ROLES, "answerer_repair", "attributor", "anticipator", "reader"):
        _call(llm, role)
    got = {
        role: c._base_url
        for role, (c, _) in zip(
            (*ROLES, "answerer_repair", "attributor", "anticipator", "reader"),
            dispatched,
            strict=True,
        )
    }
    a, base = "https://a.example/v1", "https://gateway.example/v1"
    assert got["inquirer"] == "https://q.example/v1"
    assert got["drafter"] == got["router"] == base
    # a role that uses the answerer's model because it names none uses the answerer's URL too
    assert got["answerer"] == got["answerer_repair"] == got["attributor"] == a
    assert got["anticipator"] == got["reader"] == a


def test_a_role_with_a_model_of_its_own_does_not_inherit_the_answerers_url() -> None:
    s = gw(role_base_urls={"answerer": "https://a.example/v1"}, reader_model="gw/drafter")
    assert s.base_url_for("reader") == "https://gateway.example/v1"
    assert s.base_url_for("anticipator") == "https://a.example/v1"


def test_the_one_gateway_url_is_not_needed_when_every_role_has_its_own() -> None:
    every = {r: f"https://{r}.example/v1" for r in ("questioner", "drafter", "answerer", "router")}
    s = gw(llm_base_url="", role_base_urls=every)
    assert s.production_problems() == []
    del every["router"]
    ((var, why),) = gw(llm_base_url="", role_base_urls=every).production_problems()
    assert var == "PINQ_SEEK_LLM_BASE_URL" and "router" in why


@pytest.mark.parametrize(
    ("urls", "says"),
    [
        ({"writer": "https://x.example/v1"}, "writer"),
        ({"drafter": "https://user:pw@x.example/v1"}, "credentials"),
        ({"drafter": "x.example/v1"}, "http"),
    ],
)
def test_a_bad_role_url_is_refused_without_echoing_it(urls: dict[str, str], says: str) -> None:
    with pytest.raises(ValidationError) as e:
        gw(role_base_urls=urls)
    assert says in str(e.value) and "pw@" not in str(e.value)


def test_a_self_hosted_questioner_keeps_its_own_setting() -> None:
    with pytest.raises(ValidationError, match="PINQ_SEEK_QUESTIONER_BASE_URL"):
        _settings(role_base_urls={"questioner": "https://q.example/v1"})


# ----------------------------------------------------------------- prices


def test_free_and_rates_price_a_model_the_table_does_not_have() -> None:
    s = gw(
        drafter_model="m-free",
        answerer_model="m-rates",
        model_prices={"m-free": "free", "m-rates": {"input": 2, "output": 10}},
    )
    prices = load_price_table(s)
    use = dict(tok_prompt=1_000_000, tok_completion=1_000_000)
    assert prices.usd("m-free", **use) == 0.0
    assert prices.usd("m-rates", **use) == 12.0
    # cached input without a rate of its own is billed as input: never a silent discount
    assert prices.usd("m-rates", **use, tok_cached=1_000_000) == 12.0


@pytest.mark.parametrize(
    "price",
    ["cheap", {"input": 1}, {"input": 1, "output": 2, "prompt": 3}, {"input": -1, "output": 2}],
)
def test_a_price_that_is_not_one_is_refused(price: Any) -> None:
    with pytest.raises(ValidationError, match="model_prices"):
        Settings(model_prices={"m": price})


@pytest.mark.parametrize(
    ("row", "says"),
    [({"prompt": 3, "completion": 9}, "prompt"), ({"input": 3}, "output"), ({}, "input")],
)
def test_a_misspelt_or_missing_rate_in_a_table_is_refused_not_counted_as_zero(
    tmp_path: Path, row: dict[str, float], says: str
) -> None:
    models = {**{m: dict(r) for m, r in PRICES.models.items()}, "gw/drafter": row}
    table = tmp_path / "p.json"
    table.write_text(json.dumps({"version": "t", "models": models}))
    with pytest.raises(LLMConfigError, match=says) as e:
        make_llm_factory(gw(price_table=str(table)), env={})
    assert "gw/drafter" in str(e.value)


def test_an_unknown_price_is_counted_as_unknown_in_the_response() -> None:
    """The run's calls are in `cost_unknown_calls`, with a warning that names the model and says
    that the cost ceiling does not bound them; `cost_usd` leaves them out."""
    out, llms, _ = run(req(), cfg=Settings(model_prices={"model-drafter": "unknown"}))
    n = sum(1 for c in llms.llm.ledger.calls if c.model == "model-drafter")
    assert n > 0 and out.response.usage.cost_unknown_calls == n
    (note,) = [w for w in out.response.warnings if "price" in w]
    assert "model-drafter" in note and "max_cost_usd" in note
    for declared in ({}, {"model-drafter": "free"}):
        r = run(req(), cfg=Settings(model_prices=declared))[0].response  # type: ignore[arg-type]
        assert r.usage.cost_unknown_calls == 0 and r.warnings == ()


def test_the_refusal_of_an_unpriced_model_can_be_pasted(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    gateway(monkeypatch, seek_env)
    monkeypatch.setenv("PINQ_SEEK_DRAFTER_MODEL", "my-model")
    row = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["prices"]
    assert row.status == "FAIL" and "drafter=my-model" in row.detail
    assert """PINQ_SEEK_MODEL_PRICES='{"my-model": "unknown"}'""" in row.fix
    capsys.readouterr()
    assert cli.main(["serve", "--port", "0"]) == 2  # one line, not a traceback
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and "PINQ_SEEK_MODEL_PRICES" in err
    monkeypatch.setenv("PINQ_SEEK_MODEL_PRICES", '{"my-model": "unknown"}')
    row = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["prices"]
    assert row.status == "WARN" and "my-model" in row.detail and "unknown" in row.detail
    monkeypatch.setenv("PINQ_SEEK_MODEL_PRICES", '{"my-model": "free"}')
    row = by_name(doctor.run_doctor(offline=True, transport=Refuse()))["prices"]
    assert row.status == "PASS" and "free: my-model" in row.detail


# ----------------------------------------------------------------- doctor


class Hosts(httpx.BaseTransport):
    """`/models` per host; records what each was sent."""

    def __init__(self, models: dict[str, list[str]]) -> None:
        self.models = models
        self.sent: list[tuple[str, dict[str, str]]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        self.sent.append((request.url.host, dict(request.headers)))
        data = [{"id": i} for i in self.models[request.url.host]]
        return httpx.Response(200, json={"data": data}, request=request)


def test_doctor_checks_each_url_with_the_key_in_its_header(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)
    monkeypatch.setenv("PINQ_SEEK_LLM_API_KEY_HEADER", "X-Provider-Key")
    monkeypatch.setenv("PINQ_SEEK_ROLE_BASE_URLS", '{"questioner": "https://q.example/v1"}')
    served = Hosts({"gw.example": ["aws/gpt-oss-120b"], "q.example": ["other"]})
    got = by_name(doctor.run_doctor(transport=served))
    assert {h for h, _ in served.sent} == {"gw.example", "q.example"}
    for _, headers in served.sent:
        assert headers["x-provider-key"] == GW_KEY and "authorization" not in headers
    assert got["listed drafter"].status == "PASS"
    assert got["listed questioner"].status == "WARN" and "other" in got["listed questioner"].detail
    assert GW_KEY not in doctor.render(list(got.values()), probe=False)


def test_doctor_names_the_models_the_gateway_lists(
    monkeypatch: pytest.MonkeyPatch, seek_env: Path
) -> None:
    gateway(monkeypatch, seek_env)
    many = [f"model-{i:02}" for i in range(40)] + ["bad\x1b[31mname"]
    got = by_name(doctor.run_doctor(transport=Models(many)))
    detail = got["listed questioner"].detail
    assert "is not listed by the gateway" in detail and "model-00" in detail
    assert "more" in detail and "\x1b" not in detail and len(detail) < 1500


# ----------------------------------------------------------------- one-line refusals


@pytest.mark.parametrize(
    ("given", "served", "status", "says"),
    [
        ("my-model", "my-model", "PASS", ""),
        ("openai/Qwen/Qwen3-8B", "Qwen/Qwen3-8B", "PASS", ""),
        # the part before the first "/" names a protocol: this one never left the process
        ("Qwen/Qwen3-8B", "Qwen/Qwen3-8B", "FAIL", "openai/Qwen/Qwen3-8B"),
        # and this one reached the provider as "gpt-oss-120b", a name it does not list
        ("openai/gpt-oss-120b", "openai/gpt-oss-120b", "WARN", "openai/openai/gpt-oss-120b"),
    ],
)
def test_doctor_checks_the_name_the_provider_receives(
    given: str,
    served: str,
    status: str,
    says: str,
    seek_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gateway(monkeypatch, seek_env)
    for role in ("QUESTIONER", "DRAFTER", "ANSWERER", "ROUTER"):
        monkeypatch.setenv(f"PINQ_SEEK_{role}_MODEL", given)
    monkeypatch.setenv("PINQ_SEEK_MODEL_PRICES", json.dumps({given: "free"}))
    got = by_name(doctor.run_doctor(transport=Models([served])))
    row = got["listed drafter"]
    assert row.status == status, row
    assert row.fix == (f"PINQ_SEEK_DRAFTER_MODEL={says}" if says else "")


@pytest.mark.parametrize(
    ("var", "value"),
    [
        ("PINQ_SEEK_POOL_SIZE", "abc"),
        ("PINQ_SEEK_EGRESS_ALLOW_HOSTS", "sekret.example.com"),  # not JSON
        ("PINQ_SEEK_MODEL_PRICES", "sekret-free"),
    ],
)
def test_a_value_that_does_not_parse_is_one_line_naming_the_variable(
    monkeypatch: pytest.MonkeyPatch,
    seek_env: Path,
    capsys: pytest.CaptureFixture[str],
    var: str,
    value: str,
) -> None:
    gateway(monkeypatch, seek_env)
    monkeypatch.setenv(var, value)
    capsys.readouterr()
    assert cli.main(["serve", "--port", "0"]) == 2
    err = capsys.readouterr().err
    assert len(err.strip().splitlines()) == 1 and var in err and value not in err
    (row,) = failing(doctor.run_doctor(offline=True, transport=Refuse()))
    assert var in row.fix


def test_a_json_setting_says_it_is_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_HOSTS", "search.internal")
    with pytest.raises(SettingsError, match="JSON"):
        Settings()


# ----------------------------------------------------------------- the key in the logs


def test_a_registered_secret_never_reaches_the_log_whatever_its_shape() -> None:
    """A header of the operator's choosing has no name `redact` could know."""
    value = "plain-looking-value-1234"
    record = logging.LogRecord("x", 20, __file__, 1, "sent %s", ({"X-Odd": value},), None)
    with redaction.protecting(value, "", None):
        shown = redaction.RedactingFormatter("%(message)s").format(record)
        assert value not in redaction.redact(f"X-Odd {value}")
    assert value not in shown and "***" in shown and shown.startswith("sent ")


# ------------------------------------------------- what a model's requests carry besides (extra body)

OFF = {"reasoning_effort": "none"}
QWEN_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


def test_a_model_s_own_fields_reach_its_calls_and_no_other(dispatched: list) -> None:
    """A model that thinks by default wrote some 900 hidden tokens for each part of a sort, and no
    setting could stop it: the effort "none" sends nothing."""
    s = gw(
        model_extra_body={"gw/drafter": OFF, "gw/router": QWEN_OFF | {"seed": 3}},
        router_reasoning_effort="low",
    )
    llm = build_client(BudgetLedger(cap=8), s, env={KEY_ENV: "k"}, price_table=PRICES)
    for role in ("drafter", "answerer", "router"):
        _call(llm, role)
    bodies = {p["model"]: p.get("extra_body") for _, p in dispatched}
    assert bodies["gw/drafter"] == OFF  # over the role's own effort, which is low
    assert bodies["gw/answerer"] == {"reasoning_effort": "low"}
    assert bodies["gw/router"] == {"reasoning_effort": "low"} | QWEN_OFF | {"seed": 3}


def test_a_model_s_own_fields_reach_the_applicability_index(dispatched: list) -> None:
    from pinq_service.llm import applies_client

    s = gw(llm_base_url="http://gw/v1", model_extra_body={"gw/drafter": OFF})
    llm, _ = applies_client(
        BudgetLedger(cap=8), s, "gw/drafter", {KEY_ENV: "k"}, price_table=PRICES
    )
    _call(llm, "applicability")
    assert dispatched[0][1]["extra_body"] == OFF


@pytest.mark.parametrize("name", ["model", "messages", "stream", "max_tokens"])
def test_a_field_that_the_service_sets_itself_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match=f"model_extra_body.*{name}"):
        Settings(model_extra_body={"m": {name: 1}})
