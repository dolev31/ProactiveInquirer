"""Settings come from the environment (PINQ_SEEK_*) and nothing else."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from pinq_service.settings import Settings, SettingsError


@pytest.fixture(autouse=True)
def _no_seek_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # A developer shell with PINQ_SEEK_* exported must not change what these tests see.
    for key in list(os.environ):
        if key.startswith("PINQ_SEEK_"):
            monkeypatch.delenv(key)


def test_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.default_deadline_ms == 60000  # provisional, from a load measurement
    assert s.default_max_questions == 8
    assert s.max_questions_limit == 16
    assert s.repeat_allowance == 0  # guard v2 measured, not adopted
    assert s.call_timeout_s == 8.0
    assert s.llm_timeout_s == 25.0
    assert s.answer_reserve_s == 6.0
    assert s.pool_size == 32
    assert s.unit_chars == 1200
    assert s.k == 5
    assert s.router_calls == 1
    assert s.max_mcp_sessions == 64
    assert s.hosted_cache_bytes == int(1.5 * 2**30)  # index bytes
    assert s.hosted_max_collection_bytes == 64 * 2**20
    assert s.max_tool_output_bytes == 65536
    assert s.questioner_model == ""
    assert s.drafter_model == s.answerer_model == s.router_model == "openai/aws/gpt-oss-120b"
    assert s.llm_api_key_env == "LITELLM_API_KEY"  # pragma: allowlist secret (a name)
    root = tmp_path.resolve()
    assert s.runstore_dir == root / "var/seek/runs"
    assert s.collections_dir == root / "var/seek/collections"
    assert s.tenants_file == root / "var/seek/tenants.json"
    assert s.egress_allow_hosts == []
    assert s.egress_allow_private is False


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_POOL_SIZE", "4")
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_HOSTS", '["search.internal"]')
    s = Settings()
    assert s.pool_size == 4
    assert s.egress_allow_hosts == ["search.internal"]


def test_unprefixed_env_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POOL_SIZE", "4")
    assert Settings().pool_size == 32


def test_require_production_needs_a_questioner_model() -> None:
    with pytest.raises(SettingsError, match="PINQ_SEEK_QUESTIONER_MODEL"):
        Settings().require_production()


def test_require_production_passes_with_a_questioner_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_MODEL", "qd-questioner")
    monkeypatch.setenv("PINQ_SEEK_LLM_BASE_URL", "https://gateway.example/v1")
    monkeypatch.setenv(
        "PINQ_SEEK_ANSWER_NONCE_SECRET", "deployment-secret"
    )  # pragma: allowlist secret
    s = Settings()
    assert s.require_production() is s
    assert "deployment-secret" not in repr(s) + str(s.model_dump())


def test_require_production_refuses_the_dev_nonce_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_MODEL", "qd-questioner")
    with pytest.raises(SettingsError, match="ANSWER_NONCE_SECRET"):
        Settings().require_production()


@pytest.mark.parametrize(
    "key,value",
    [
        ("PINQ_SEEK_POOL_SIZE", "0"),
        ("PINQ_SEEK_UNIT_CHARS", "0"),
        ("PINQ_SEEK_CALL_TIMEOUT_S", "0"),
    ],
)
def test_nonsense_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings()


def test_default_questions_cannot_exceed_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_DEFAULT_MAX_QUESTIONS", "17")
    with pytest.raises(ValidationError, match="max_questions_limit"):
        Settings()


def test_paths_are_pinned_absolute_at_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # A relative path resolved later, from another cwd, would read a different store.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", "store/runs")
    s = Settings()
    monkeypatch.chdir("/")
    assert s.runstore_dir.is_absolute()
    assert s.runstore_dir == tmp_path.resolve() / "store/runs"
    assert all(p.is_absolute() for p in (s.collections_dir, s.tenants_file))


@pytest.mark.parametrize("key", ["PINQ_SEEK_POOLSIZE", "pinq_seek_deadline_ms"])
def test_unknown_seek_variables_are_rejected_by_name(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    # A misspelt variable would otherwise be silently ignored and the default served.
    monkeypatch.setenv(key, "4")
    with pytest.raises(SettingsError, match=key):
        Settings()


def test_deadline_must_leave_room_for_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    # == 6.0 s answer reserve + 6.0 s turn estimate
    monkeypatch.setenv("PINQ_SEEK_DEFAULT_DEADLINE_MS", "12000")
    with pytest.raises(ValidationError, match="answer_reserve_s"):
        Settings()
    monkeypatch.setenv("PINQ_SEEK_DEFAULT_DEADLINE_MS", "12001")
    assert Settings().default_deadline_ms == 12001


@pytest.mark.parametrize(
    "key,value",
    [
        ("PINQ_SEEK_DEFAULT_DEADLINE_MS", "1999"),
        ("PINQ_SEEK_DEFAULT_DEADLINE_MS", "300001"),
        ("PINQ_SEEK_MAX_QUESTIONS_LIMIT", "17"),
    ],
)
def test_server_defaults_stay_inside_the_protocol_bounds(
    monkeypatch: pytest.MonkeyPatch, key: str, value: str
) -> None:
    monkeypatch.setenv(key, value)
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize(
    "entry", ["https://search.internal", "search.internal/x", "a b", "host:99999", "u@host"]
)
def test_bad_allowlist_entries_are_rejected_at_load(entry: str) -> None:
    with pytest.raises(SettingsError, match="egress"):
        Settings(egress_allow_hosts=[entry])


def test_good_allowlist_entries_load() -> None:
    hosts = ["search.internal", "search.internal:8080", "[fd00::1]:443"]
    assert Settings(egress_allow_hosts=hosts).egress_allow_hosts == hosts


@pytest.mark.parametrize("key", ["PINQ_SEEK_QUESTIONER_BASE_URL", "PINQ_SEEK_LLM_BASE_URL"])
@pytest.mark.parametrize(
    "url",
    [
        "https://user:pw@gateway.example.com/v1",  # pragma: allowlist secret (fake)
        "https://tok@gateway.example.com/v1",
    ],
)
def test_base_urls_may_not_carry_credentials(
    monkeypatch: pytest.MonkeyPatch, key: str, url: str
) -> None:
    monkeypatch.setenv(key, url)
    with pytest.raises(ValidationError, match="credentials") as err:
        Settings()
    assert "pw@" not in str(err.value) and "tok@" not in str(err.value)


def test_base_urls_without_credentials_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_LLM_BASE_URL", "https://gateway.example.com/v1")
    assert Settings().llm_base_url == "https://gateway.example.com/v1"


def test_env_prefix_is_documented_as_reserved() -> None:
    import pinq_service.settings as module

    assert "PINQ_SEEK_` environment prefix is reserved for the server" in (module.__doc__ or "")


@pytest.mark.parametrize("value", ["[0]", "[65536]", '["x"]'])
def test_allow_ports_are_ports(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("PINQ_SEEK_EGRESS_ALLOW_PORTS", value)
    with pytest.raises(ValidationError):
        Settings()


def test_the_price_table_is_package_data_unless_overridden(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Review decision: the default table ships inside the package, so a wheel or an image
    does not depend on the working directory."""
    from pinq_service.llm import load_price_table

    monkeypatch.chdir(tmp_path)  # no scripts/ here
    s = Settings()
    assert s.price_table == ""
    table = load_price_table(s)
    assert table.version == "2026-09"
    for model in (s.drafter_model, s.answerer_model, s.router_model):
        table.rates(model)
    assert Settings(price_table="t.json").price_table == str(tmp_path.resolve() / "t.json")


def test_the_packaged_table_is_the_2026_09_table_byte_for_byte() -> None:
    from importlib.resources import files

    repo = Path(__file__).resolve().parents[2]
    packaged = (files("pinq_service") / "data" / "price_table.json").read_bytes()
    assert packaged == (repo / "scripts/price_tables/2026-09.json").read_bytes()


def test_the_repo_default_price_table_prices_the_gateway_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pinq_service.llm import load_price_table

    monkeypatch.chdir(Path(__file__).resolve().parents[2])
    s = Settings()
    prices = load_price_table(s)
    for model in (s.drafter_model, s.answerer_model, s.router_model):
        prices.rates(model)  # raises for an unpriced model


def test_wave4_edge_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.max_body_bytes == 262144
    assert s.self_hosted_models == ()
    assert s.probe_interval_s == 60.0
    assert s.probe_completion_interval_s == 3600.0


def test_retention_settings_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.run_ttl_s == 30 * 86400 and s.idempotency_ttl_s == 86400
    assert s.sweep_interval_s == 3600


def test_probe_hysteresis_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert Settings().probe_failures_to_unready == 3


def test_per_tenant_run_cap_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    assert Settings().max_runs_per_tenant == 8


def test_edge_bound_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.max_connections is None  # derived at serve time
    assert s.keep_alive_timeout_s == 5.0 and s.body_read_timeout_s == 10.0
    assert s.max_header_bytes == 16384


def test_metrics_token_is_secret_and_optional(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    assert Settings().metrics_token is None
    s = Settings(metrics_token="m" * 32)
    assert "m" * 32 not in repr(s) and s.metrics_token is not None


def test_an_empty_metrics_token_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """`PINQ_SEEK_METRICS_TOKEN=` (an env file's blank line) would guard /metrics with the
    empty string, which a request without credentials matches: configured-looking, open."""
    import pydantic

    monkeypatch.setenv("PINQ_SEEK_METRICS_TOKEN", "")
    with pytest.raises(pydantic.ValidationError, match="metrics_token"):
        Settings()
    monkeypatch.setenv("PINQ_SEEK_METRICS_TOKEN", "  ")
    with pytest.raises(pydantic.ValidationError, match="metrics_token"):
        Settings()
    monkeypatch.setenv("PINQ_SEEK_METRICS_TOKEN", "a-real-token")
    assert Settings().metrics_token is not None


def _production(monkeypatch: pytest.MonkeyPatch, **env: str) -> None:
    base = {
        "PINQ_SEEK_QUESTIONER_MODEL": "qd-questioner",
        "PINQ_SEEK_ANSWER_NONCE_SECRET": "deployment-secret",  # pragma: allowlist secret
        "PINQ_SEEK_LLM_BASE_URL": "https://gateway.example/v1",
    }
    base.update(env)
    for k, v in base.items():
        monkeypatch.setenv(k, v)


def test_require_production_refuses_an_empty_gateway_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """The drafter and the answerer always use the gateway: no URL means litellm would pick
    a provider endpoint the operator never configured."""
    _production(monkeypatch, PINQ_SEEK_LLM_BASE_URL="")
    with pytest.raises(SettingsError, match="PINQ_SEEK_LLM_BASE_URL"):
        Settings().require_production()


def test_a_self_hosted_questioner_needs_its_own_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _production(monkeypatch, PINQ_SEEK_SELF_HOSTED_MODELS='["qd-questioner"]')
    with pytest.raises(SettingsError, match="PINQ_SEEK_QUESTIONER_BASE_URL"):
        Settings().require_production()
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_BASE_URL", "http://vllm:8000/v1")
    assert Settings().require_production().questioner_base_url == "http://vllm:8000/v1"


def test_secrets_lose_the_trailing_newline_a_file_or_echo_adds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`echo secret > file` and `kubectl create secret --from-file` keep the newline: a key
    that silently differs from the configured one by a "\\n" fails every comparison."""
    _production(
        monkeypatch,
        PINQ_SEEK_ANSWER_NONCE_SECRET="deployment-secret\n",  # pragma: allowlist secret
        PINQ_SEEK_METRICS_TOKEN="metrics-token \r\n",
    )
    s = Settings()
    assert s.answer_nonce_secret.get_secret_value() == "deployment-secret"
    assert s.metrics_token is not None and s.metrics_token.get_secret_value() == "metrics-token"
    assert s.api_key({"LITELLM_API_KEY": "gw-key\n"}) == "gw-key"  # pragma: allowlist secret
    assert s.api_key({"LITELLM_API_KEY": " \n"}) is None
    assert s.api_key({}) is None


def test_k_is_bounded_by_what_a_search_tool_accepts() -> None:
    import pydantic

    from pinq_service.sources.base import MAX_K

    assert Settings(k=MAX_K).k == MAX_K
    with pytest.raises(pydantic.ValidationError):
        Settings(k=MAX_K + 1)


def test_repeat_allowance_from_the_environment_and_never_negative(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PINQ_SEEK_REPEAT_ALLOWANCE", "1")
    assert Settings().repeat_allowance == 1
    monkeypatch.setenv("PINQ_SEEK_REPEAT_ALLOWANCE", "-1")
    with pytest.raises(ValidationError):
        Settings()


def test_reasoning_efforts_default_low_for_drafter_and_answerer_and_are_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Low effort is the measured default for the drafter and the answerer; the router keeps
    the provider's default."""
    s = Settings()
    assert (s.drafter_reasoning_effort, s.answerer_reasoning_effort, s.router_reasoning_effort) == (
        "low",
        "low",
        "none",
    )
    monkeypatch.setenv("PINQ_SEEK_DRAFTER_REASONING_EFFORT", "none")
    assert Settings().drafter_reasoning_effort == "none"
    monkeypatch.setenv("PINQ_SEEK_ANSWERER_REASONING_EFFORT", "extreme")
    with pytest.raises(ValidationError):
        Settings()


def test_questioner_kind_and_its_reasoning_effort() -> None:
    """A Questioner not in self_hosted_models is a gateway model: it takes a reasoning effort
    (auto by default: low); a self-hosted one (thinking off on vLLM)
    refuses one, and auto sends it none."""
    gw = Settings(questioner_model="openai/aws/claude-haiku-5-5")
    assert gw.questioner_on_gateway is True and gw.questioner_reasoning_effort == "auto"
    assert gw.questioner_effort == "low"
    assert Settings(questioner_model="h", questioner_reasoning_effort="none").questioner_effort == (
        "none"
    )
    assert (
        Settings(
            questioner_model="openai/aws/claude-haiku-5-5", questioner_reasoning_effort="medium"
        ).questioner_reasoning_effort
        == "medium"
    )
    hosted = Settings(questioner_model="q8b", self_hosted_models=("q8b",))
    assert hosted.questioner_on_gateway is False and hosted.questioner_effort == "none"
    with pytest.raises(ValidationError, match="questioner_reasoning_effort"):
        Settings(
            questioner_model="q8b", self_hosted_models=("q8b",), questioner_reasoning_effort="low"
        )


def test_a_gateway_questioner_needs_no_questioner_base_url() -> None:
    s = Settings(
        questioner_model="openai/aws/claude-haiku-5-5",
        llm_base_url="https://gw.example/v1",
        answer_nonce_secret="x" * 32,  # pragma: allowlist secret
    )
    assert s.require_production() is s


def test_the_attribution_re_ask_is_on_and_json_mode_follows_measured_routes() -> None:
    """JSON mode on the attribution calls only where the gateway was measured to take
    `response_format` (Claude Haiku 5.5); gpt-oss-120b is not assumed."""
    from pinq_service.settings import JSON_MODE_MODELS

    haiku = "openai/aws/claude-haiku-5-5"
    assert haiku in JSON_MODE_MODELS
    s = Settings()
    assert s.attribution_reask is True and s.attribution_json_mode == "auto"
    assert s.attribution_json is False  # the default attributor: gpt-oss-120b
    assert Settings(attribution_model=haiku).attribution_json is True
    assert Settings(answerer_model=haiku).attribution_json is True  # the attributor's model
    assert Settings(attribution_json_mode="on").attribution_json is True
    off = Settings(attribution_model=haiku, attribution_json_mode="off")
    assert off.attribution_json is False
    assert Settings(attribution_reask=False).attribution_reask is False


def test_the_attribution_model_defaults_to_the_answerer_s() -> None:
    assert Settings().attribution_model == ""
    assert Settings(attribution_model="openai/aws/claude-haiku-5-5").attribution_model


def test_claude_haiku_5_5_is_priced_in_both_tables() -> None:
    """$0.10 input / $0.50 output per million (Anthropic, cached 2026-11-03), the <= 100K-token
    tier: the table has no tiers, and the >100K tier ($0.50/$2.50) is documented beside it."""
    from pinq_adapters.llm.pricing import PriceTable

    repo = Path(__file__).resolve().parents[2]
    table = PriceTable.load(repo / "scripts/price_tables/2026-09.json")
    rates = table.rates("openai/aws/claude-haiku-5-5")
    assert (rates["input"], rates["output"]) == (0.10, 0.50)
    import json

    raw = json.loads((repo / "scripts/price_tables/2026-09.json").read_text())
    assert "100K" in raw["_why_haiku_5_5"]


def test_a_gateway_questioner_gets_json_mode_and_the_re_ask_by_default() -> None:
    gw = Settings(questioner_model="openai/aws/claude-haiku-5-5")
    assert gw.questioner_json_mode == "auto" and gw.questioner_json is True
    assert gw.questioner_reask is True and gw.questioner_reasks_enabled is True
    off = Settings(questioner_model="h", questioner_json_mode="off", questioner_reask=False)
    assert off.questioner_json is False and off.questioner_reasks_enabled is False


def test_the_self_hosted_questioner_never_gets_json_mode_or_the_re_ask() -> None:
    hosted = Settings(questioner_model="q8b", self_hosted_models=("q8b",))
    assert hosted.questioner_json is False and hosted.questioner_reasks_enabled is False
    with pytest.raises(ValidationError, match="questioner_json_mode"):
        Settings(questioner_model="q8b", self_hosted_models=("q8b",), questioner_json_mode="on")


def test_grounding_asks_are_bounded_by_a_named_constant() -> None:
    """Review fix: grounding asks come on top of max_questions, so their number is bounded:
    the run's total questions never exceed MAX_QUESTIONS + MAX_GROUNDING_ASKS."""
    from pinq_service.settings import MAX_GROUNDING_ASKS

    assert MAX_GROUNDING_ASKS == 2
    assert Settings(context_grounding_max_asks=MAX_GROUNDING_ASKS).context_grounding_max_asks == 2
    with pytest.raises(ValidationError):
        Settings(context_grounding_max_asks=MAX_GROUNDING_ASKS + 1)


# ----------------------------------------------------------------- profiles


def test_no_profile_is_custom_and_applies_nothing() -> None:
    s = Settings()
    assert s.profile == "custom"
    assert s.questioner_model == "" and s.self_hosted_models == ()


def test_the_gateway_profile_puts_every_role_on_the_gateway() -> None:
    """The measured gateway configuration: the prompted Questioner (Haiku
    5.5) with JSON mode, one re-ask and low effort; drafter and answerer gpt-oss at low."""
    from pinq_service.settings import PROMPTED_QUESTIONER

    s = Settings(profile="gateway")
    assert s.questioner_model == PROMPTED_QUESTIONER == "openai/aws/claude-haiku-5-5"
    assert s.questioner_on_gateway and s.self_hosted_models == ()
    assert s.questioner_json and s.questioner_reasks_enabled and s.questioner_effort == "low"
    assert s.drafter_model == s.answerer_model == s.router_model == "openai/aws/gpt-oss-120b"
    assert (s.drafter_reasoning_effort, s.answerer_reasoning_effort) == ("low", "low")
    assert s.router_reasoning_effort == "none"


def test_the_selfhosted_profile_serves_the_measured_adapter() -> None:
    """The adapter every Seek measurement used (s1), published on Hugging Face as
    dolev31/ProactiveInquirer-Qwen3-8B (seed 1 at the repository root)."""
    from pinq_service.settings import TRAINED_ADAPTER_SHA, TRAINED_QUESTIONER

    s = Settings(profile="selfhosted")
    assert s.questioner_model == TRAINED_QUESTIONER == "qwen3-8b-dpo-stacked-notdone-both-s1"
    assert s.questioner_adapter_sha == TRAINED_ADAPTER_SHA
    assert (
        TRAINED_ADAPTER_SHA
        == (
            "c33d3e6e0b7fd666ef99f102e4714849367d55dcbbfc3862a906caf3ec59f5b0"  # pragma: allowlist secret
        )
    )
    assert s.self_hosted_models == (TRAINED_QUESTIONER,)
    assert not s.questioner_on_gateway and not s.questioner_json
    assert not s.questioner_reasks_enabled and s.questioner_effort == "none"
    assert s.drafter_model == "openai/aws/gpt-oss-120b"


def test_explicit_settings_override_the_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PINQ_SEEK_PROFILE", "gateway")
    monkeypatch.setenv("PINQ_SEEK_QUESTIONER_MODEL", "openai/gpt-5-mini")
    monkeypatch.setenv("PINQ_SEEK_DRAFTER_REASONING_EFFORT", "medium")
    s = Settings()
    assert s.profile == "gateway"
    assert s.questioner_model == "openai/gpt-5-mini" and s.questioner_on_gateway
    assert s.drafter_reasoning_effort == "medium"
    assert s.answerer_reasoning_effort == "low"  # still the profile's
    # selfhosted: an explicit Questioner is the one served (and priced at zero)
    mine = Settings(profile="selfhosted", questioner_model="my-adapter")
    assert mine.self_hosted_models == ("my-adapter",) and not mine.questioner_on_gateway
    assert mine.questioner_adapter_sha == ""  # the measured adapter's sha is not another's
    # naming the profile's own Questioner explicitly is still the measured adapter (review B)
    for name in (
        "PINQ_SEEK_PROFILE",
        "PINQ_SEEK_QUESTIONER_MODEL",
        "PINQ_SEEK_DRAFTER_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name)
    same = Settings(profile="selfhosted", questioner_model="qwen3-8b-dpo-stacked-notdone-both-s1")
    assert same.questioner_adapter_sha.startswith("c33d3e6e")
    assert same.profile_overrides() == {}


def test_a_profile_refuses_settings_that_contradict_it() -> None:
    with pytest.raises(ValidationError, match="PINQ_SEEK_SELF_HOSTED_MODELS"):
        Settings(profile="gateway", self_hosted_models=("openai/aws/claude-haiku-5-5",))
    with pytest.raises(ValidationError, match="PINQ_SEEK_QUESTIONER_BASE_URL"):
        Settings(profile="gateway", questioner_base_url="http://vllm:8000/v1")
    with pytest.raises(ValidationError, match="PINQ_SEEK_QUESTIONER_ADAPTER_SHA"):
        Settings(profile="gateway", questioner_adapter_sha="ab" * 32)
    with pytest.raises(ValidationError, match="PINQ_SEEK_PROFILE=gateway"):
        Settings(profile="selfhosted", self_hosted_models=("something-else",))
    with pytest.raises(ValidationError, match="profile"):
        Settings(profile="cloud")


def test_production_problems_name_every_missing_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    gw = Settings(profile="gateway")
    problems = dict(gw.production_problems())
    assert set(problems) == {"PINQ_SEEK_LLM_BASE_URL", "PINQ_SEEK_ANSWER_NONCE_SECRET"}
    assert "gateway profile" in problems["PINQ_SEEK_LLM_BASE_URL"]
    with pytest.raises(SettingsError) as err:
        gw.require_production()
    assert "PINQ_SEEK_LLM_BASE_URL" in str(err.value)
    assert "PINQ_SEEK_ANSWER_NONCE_SECRET" in str(err.value)  # every problem, not the first
    hosted = dict(Settings(profile="selfhosted").production_problems())
    assert "PINQ_SEEK_QUESTIONER_BASE_URL" in hosted
    assert "vLLM" in hosted["PINQ_SEEK_QUESTIONER_BASE_URL"]
    ready = Settings(
        profile="gateway",
        llm_base_url="https://gw.example/v1",
        answer_nonce_secret="x" * 32,  # pragma: allowlist secret
    )
    assert ready.production_problems() == [] and ready.require_production() is ready


def test_env_names_are_the_prefixed_field_names() -> None:
    from pinq_service.settings import env_name

    assert env_name("llm_base_url") == "PINQ_SEEK_LLM_BASE_URL"


def test_overlap_drafter_is_off_and_needs_two_abandoned_call_slots_per_pool_slot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With overlap_drafter a run holds two model-call slots while a drafter pair is in flight
    (docs/SEEK.md, "where the time goes"), and the docs claim llm_max_abandoned_calls is
    at least twice pool_size. Nothing enforced that, so a smaller bound would refuse the second
    call of a pair under load with no call abandoned."""
    monkeypatch.chdir(tmp_path)
    assert Settings().overlap_drafter is False
    assert Settings(overlap_drafter=True).llm_max_abandoned_calls >= 2 * Settings().pool_size
    # off, the shipped bound (at least pool_size) is all that is required: unchanged
    assert Settings(pool_size=32, llm_max_abandoned_calls=40).overlap_drafter is False
    assert Settings(overlap_drafter=True, pool_size=32, llm_max_abandoned_calls=64)
    with pytest.raises(ValueError, match="overlap_drafter.*llm_max_abandoned_calls"):
        Settings(overlap_drafter=True, pool_size=32, llm_max_abandoned_calls=63)
    with pytest.raises(ValueError, match="overlap_drafter.*llm_max_abandoned_calls"):
        Settings(overlap_drafter=True, pool_size=32, llm_max_abandoned_calls=40)
