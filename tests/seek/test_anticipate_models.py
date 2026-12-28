"""The request and response models and the settings of `also_needed`.

Off is identical: a request without `want.anticipate` and a response without `also_needed`
serialise to the bytes the code before the feature produced (goldens recorded with it by
`tests/seek/_anticipate_base.py`, pasted below), and no existing setting's default moved.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError
from tests.seek._anticipate_base import (
    canon,
    constructed_response,
    request_bodies,
    settings_defaults,
)

from pinq_service.models import (
    AlsoNeededItemOut,
    AlsoNeededOut,
    EvidenceOut,
    FindingOut,
    FormatError,
    SeekRequest,
    SeekResponse,
    UsageOut,
    Want,
)
from pinq_service.settings import Settings, env_name

# ------------------------------------------------------------------ goldens (before `also_needed`)

BASE_REQUEST = {
    "minimal": {
        "python": '{"context":"","idempotency_key":null,"limits":{"deadline_ms":null,"max_cost_usd":null,"max_questions":null,"max_tool_calls":null},"need":"Who founded the company that makes the Model S?","sources":null,"want":{"answer_style":"short","brief_rule":null,"format":null,"include_evidence":true,"max_words":60}}',
        "json": '{"need":"Who founded the company that makes the Model S?","context":"","want":{"answer_style":"short","max_words":60,"include_evidence":true,"format":null,"brief_rule":null},"sources":null,"limits":{"max_questions":null,"max_tool_calls":null,"deadline_ms":null,"max_cost_usd":null},"idempotency_key":null}',
    },
    "full": {
        "python": '{"context":"The caller knows Tesla makes it.","idempotency_key":"golden-1","limits":{"deadline_ms":30000,"max_cost_usd":null,"max_questions":3,"max_tool_calls":4},"need":"Who founded the company that makes the Model S?","sources":[{"collection":"wiki","name":null,"retrieval":"bm25","type":"hosted"}],"want":{"answer_style":"list","brief_rule":"best","format":"brief","include_evidence":false,"max_words":77}}',
        "json": '{"need":"Who founded the company that makes the Model S?","context":"The caller knows Tesla makes it.","want":{"answer_style":"list","max_words":77,"include_evidence":false,"format":"brief","brief_rule":"best"},"sources":[{"type":"hosted","collection":"wiki","retrieval":"bm25","name":null}],"limits":{"max_questions":3,"max_tool_calls":4,"deadline_ms":30000,"max_cost_usd":null},"idempotency_key":"golden-1"}',
    },
}
BASE_RESPONSE = {
    "python": '{"answer":{"attribution_claim_coverage":null,"attribution_claim_coverage_verified":null,"attribution_claim_supported_or_disclosed":null,"attribution_coverage":null,"citation_map":{"E1":"u1"},"citations":["u1"],"claims":[],"hedged":false,"produced":true,"text":"Tesla was founded by Eberhard [E1]."},"brief":null,"evidence":[{"doc_id":"d1","found_by_question":0,"id":"u1","source":"hosted:wiki","text":"Tesla was founded by Martin Eberhard.","title":"Tesla","uri":"https://d/1"}],"evidence_omitted":false,"open_questions":[],"run_id":"run-golden","stop_reason":"done","trail":[{"grounding":false,"index":0,"new_evidence_ids":["u1"],"note":"","question":"Who founded Tesla?","tool_calls":[{"source":"hosted:wiki","status":"ok","tool":"search"}]}],"usage":{"cost_unknown_calls":0,"cost_usd":0.001,"cut_calls_by_role":{},"grounding_asks":0,"late_telemetry_dropped":0,"latency_ms_by_stage":{"total":5},"models":{"questioner":"q"},"questions":1,"tokens_by_role":{"questioner":13},"tool_calls":1},"warnings":["w"]}',
    "json": '{"run_id":"run-golden","answer":{"text":"Tesla was founded by Eberhard [E1].","citations":["u1"],"hedged":false,"citation_map":{"E1":"u1"},"produced":true,"attribution_coverage":null,"attribution_claim_coverage":null,"attribution_claim_coverage_verified":null,"attribution_claim_supported_or_disclosed":null,"claims":[]},"evidence":[{"id":"u1","source":"hosted:wiki","doc_id":"d1","title":"Tesla","uri":"https://d/1","text":"Tesla was founded by Martin Eberhard.","found_by_question":0}],"trail":[{"index":0,"question":"Who founded Tesla?","tool_calls":[{"source":"hosted:wiki","tool":"search","status":"ok"}],"new_evidence_ids":["u1"],"note":"","grounding":false}],"open_questions":[],"stop_reason":"done","usage":{"questions":1,"tool_calls":1,"tokens_by_role":{"questioner":13},"cost_usd":0.001,"latency_ms_by_stage":{"total":5},"models":{"questioner":"q"},"cut_calls_by_role":{},"cost_unknown_calls":0,"late_telemetry_dropped":0,"grounding_asks":0},"warnings":["w"],"evidence_omitted":false,"brief":null}',
}
# Settings().model_dump(mode="json") before `also_needed`, the path fields left out
BASE_SETTINGS_DEFAULTS: dict[str, Any] = json.loads(
    '{"answer_grace_s": 2.0, "answer_nonce_secret": "**********", "answer_repair_min_s": 3.0, "answer_reserve_s": 6.0, "answer_template": "citing_v2", "answerer_mode": "citing", "answerer_model": "openai/aws/gpt-oss-120b", "answerer_reasoning_effort": "low", "attribution_json_mode": "auto", "attribution_model": "", "attribution_reask": true, "attributor_reasoning_effort": "low", "body_read_timeout_s": 10.0, "brief_answer_rule": "strict", "brief_json_mode": "auto", "brief_source_chars": 240, "brief_sources_budget_chars": 6000, "call_timeout_s": 8.0, "context_grounding": true, "context_grounding_max_asks": 1, "default_deadline_ms": 60000, "default_max_questions": 8, "dns_resolver": "dnspython", "drafter_model": "openai/aws/gpt-oss-120b", "drafter_reasoning_effort": "low", "egress_allow_hosts": [], "egress_allow_ports": [], "egress_allow_private": false, "hosted_cache_bytes": 1610612736, "hosted_gc_grace_s": 600.0, "hosted_max_collection_bytes": 67108864, "idempotency_ttl_s": 86400.0, "io_threads": 16, "k": 5, "keep_alive_timeout_s": 5.0, "llm_api_key_env": "LITELLM_API_KEY", "llm_base_url": "", "llm_max_abandoned_calls": 64, "llm_max_attempts": 2, "llm_retry_initial_wait_s": 0.5, "llm_timeout_s": 25.0, "max_body_bytes": 262144, "max_connections": null, "max_header_bytes": 16384, "max_inflight_per_tenant": 64, "max_mcp_sessions": 64, "max_mcp_sessions_per_tenant": 16, "max_questions_limit": 16, "max_runs_per_tenant": 8, "max_tool_output_bytes": 65536, "metrics_token": null, "pool_size": 32, "probe_failures_to_unready": 3, "probe_interval_s": 60.0, "profile": "custom", "questioner_adapter_sha": "", "questioner_api_key_env": "", "questioner_base_url": "", "questioner_json_mode": "auto", "questioner_model": "", "questioner_reask": true, "questioner_reasoning_effort": "auto", "repeat_allowance": 0, "router_calls": 1, "router_model": "openai/aws/gpt-oss-120b", "router_reasoning_effort": "none", "run_ttl_s": 2592000.0, "self_hosted_models": [], "shutdown_grace_s": 330.0, "sweep_interval_s": 3600.0, "turn_estimate_s": 6.0, "unit_chars": 1200}'  # pragma: allowlist secret (a masked SecretStr)
)
NEW_SETTINGS = {
    "anticipator_model",
    "reader_model",
    "anticipator_reasoning_effort",
    "reader_reasoning_effort",
    "anticipate_questions",
    "anticipate_min_s",
}
# Settings that later features added after this base, each named so the set stays exact.
LATER_SETTINGS = {
    "embedder",  # hybrid collections (docs/SEEK_HYBRID.md), default None
    "embed_cache_dir",
    "embed_threads",  # the threads of a local embedder; None: the cores the process may use
    "embed_api_base",
    "embed_api_key_env",
    "overlap_drafter",  # a turn's two drafter calls together (docs/SEEK.md), default False
    # The caps and the depth of the `linked` block (docs/SEEK_LINKED.md, "Volume").
    # Operator settings only; no request field can raise them. Off (unset) uses none of them,
    # and test_linked_off.py pins that every other default is the commit before's.
    "linked_max_links",
    "linked_max_chars",
    "linked_quote_chars",
    "linked_k",
    "linked_min_s",
    # The evidence format's bound on the passage text it returns
    # (docs/SEEK_EVIDENCE_FORMAT.md), default 6000. It is read only by a run that names that
    # format, so no existing run moves; it is not an existing default that changed.
    "evidence_digest_chars",
    # The `dossier` result format's controls (docs/SEEK_DOSSIER.md, "Controls"); read
    # only by a run that names that format. test_dossier_surfaces.py pins their defaults.
    "dossier_planner_model",
    "dossier_assessor_model",
    "dossier_planner_reasoning_effort",
    "dossier_assessor_reasoning_effort",
    "dossier_backup_model",
    "dossier_screener_model",
    "dossier_screener_reasoning_effort",
    "dossier_screen_passages",
    "dossier_max_questions",
    "dossier_questioner",
    "dossier_situation_queries",
    "dossier_follow_ups",
    "dossier_max_passages",
    "dossier_assess_part",
    "dossier_max_checks",
    "dossier_passage_chars",
    "dossier_how_to_pages",
    "dossier_missing_rounds",
    "dossier_ask_questions",
    "dossier_ask_passages",
    "dossier_ask_looks",
    "dossier_ask_drafter",
    "dossier_ask_askers",
    "dossier_check_points",
    "dossier_other_chars",
    "dossier_reserve_s",
    "dossier_assess_reserve_s",
    "dossier_llm_timeout_s",
    # The applicability index (docs/SEEK_APPLIES.md). `pinq-seek index` reads them, a
    # request never does; off by default (test_applies_off.py pins what off is).
    "applies_model",
    "applies_reasoning_effort",
    "applies_concurrency",
    # First use: any OpenAI-compatible provider and declared prices (docs/SEEK_CONTROLS.md, "Models
    # and the provider"). Each is empty by default, and then every request is what it was
    # (tests/seek/test_providers.py).
    "llm_api_key_header",
    "role_base_urls",
    "model_prices",
    "model_extra_body",
    # First use: how often an idle service's readiness check calls the models (test_idle_cost.py).
    # No run reads it.
    "probe_completion_interval_s",
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in NEW_SETTINGS:
        monkeypatch.delenv(env_name(name), raising=False)


# ------------------------------------------------------------------------- (a) request


@pytest.mark.parametrize("name", sorted(BASE_REQUEST))
def test_a_request_without_anticipate_serialises_as_at_the_base_commit(name: str) -> None:
    r = SeekRequest.model_validate(request_bodies()[name])
    assert canon(r.model_dump(mode="json")) == BASE_REQUEST[name]["python"]
    assert r.model_dump_json() == BASE_REQUEST[name]["json"]
    assert "anticipate" not in r.model_dump()["want"]  # absent, not null


@pytest.mark.parametrize("mode", ["off", "on", "control"])
def test_a_named_anticipate_is_kept_and_dumped(mode: str) -> None:
    body = {**request_bodies()["minimal"], "want": {"anticipate": mode}}
    r = SeekRequest.model_validate(body)
    assert r.want.anticipate == mode
    assert r.model_dump(mode="json")["want"]["anticipate"] == mode
    assert SeekRequest.model_validate_json(r.model_dump_json()) == r


@pytest.mark.parametrize("bad", ["ON", "proactive", "", 1, True])
def test_an_unknown_anticipate_value_is_refused(bad: Any) -> None:
    with pytest.raises(ValidationError):
        Want.model_validate({"anticipate": bad})


# ------------------------------------------------------------------------ (b) response


# sha256 of the canonical JSON of the schemas before `also_needed`.
# SeekResponse's serialization schema
# is every MCP connection's output schema; the new response fields are left out of the
# models' schemas (SkipJsonSchema), so a connection without `anticipate=` lists these bytes.
BASE_SCHEMAS = {
    "response_serialization": "29ef37ea48150b33656af610c90be54a23e63723c5f98bc3ca9d121e9989d884",  # pragma: allowlist secret
    "response_validation": "e7d235325d9be34a72bc2051b04edd189bd541fb3ea907634a0b29eb69117be2",  # pragma: allowlist secret
    "usage_validation": "938bb1967f9a29095a153ed1ba238aa46f4b5b0dafcf1cfff9c84c1f5a4bf14f",  # pragma: allowlist secret
}


def test_the_response_schemas_are_the_base_commit_s() -> None:
    from tests.seek._anticipate_base import sha

    assert (
        sha(canon(SeekResponse.model_json_schema(mode="serialization")))
        == (BASE_SCHEMAS["response_serialization"])
    )
    assert sha(canon(SeekResponse.model_json_schema())) == BASE_SCHEMAS["response_validation"]
    assert sha(canon(UsageOut.model_json_schema())) == BASE_SCHEMAS["usage_validation"]


def test_a_response_without_also_needed_dumps_the_base_bytes() -> None:
    r = constructed_response()
    assert r.also_needed is None
    assert canon(r.model_dump(mode="json")) == BASE_RESPONSE["python"]
    assert r.model_dump_json() == BASE_RESPONSE["json"]
    assert "also_needed" not in r.model_dump()  # absent, not null
    assert "anticipate_tool_calls" not in r.model_dump()["usage"]


# ------------------------------------------------------------------- (c) the block's shape


def block() -> AlsoNeededOut:
    return AlsoNeededOut(
        status="ok",
        mode="on",
        items=(
            AlsoNeededItemOut(
                question="When is the deadline?",
                why="to file on time",
                status="found",
                findings=(FindingOut(quote="The deadline is 1 May.", evidence_id="u9"),),
            ),
            AlsoNeededItemOut(question="Who signs it?", why="to route it", status="not_found"),
        ),
        evidence=(
            EvidenceOut(
                id="u9",
                source="hosted:wiki",
                doc_id="d9",
                text="Forms are due. The deadline is 1 May.",
                found_by_question=3,
            ),
        ),
        quotes_dropped=2,
    )


def test_a_response_with_also_needed_dumps_the_documented_shape() -> None:
    usage = constructed_response().usage.model_copy(update={"anticipate_tool_calls": 2})
    r = constructed_response().model_copy(update={"also_needed": block(), "usage": usage})
    d = json.loads(r.model_dump_json())
    assert d["also_needed"] == {
        "status": "ok",
        "mode": "on",
        "items": [
            {
                "question": "When is the deadline?",
                "why": "to file on time",
                "status": "found",
                "findings": [{"quote": "The deadline is 1 May.", "evidence_id": "u9"}],
            },
            {
                "question": "Who signs it?",
                "why": "to route it",
                "status": "not_found",
                "findings": [],
            },
        ],
        "evidence": [
            {
                "id": "u9",
                "source": "hosted:wiki",
                "doc_id": "d9",
                "title": "",
                "uri": None,
                "text": "Forms are due. The deadline is 1 May.",
                "found_by_question": 3,
            }
        ],
        "quotes_dropped": 2,
    }
    assert d["usage"]["anticipate_tool_calls"] == 2
    assert r.model_dump(mode="json") == d
    # the rest of the response is the base's, byte for byte, with the key appended
    base = json.loads(BASE_RESPONSE["json"])
    rest = {k: v for k, v in d.items() if k != "also_needed"}
    rest["usage"] = {k: v for k, v in rest["usage"].items() if k != "anticipate_tool_calls"}
    assert rest == base
    assert list(d)[-1] == "also_needed"
    assert SeekResponse.model_validate(d) == r  # a stored run reads back


@pytest.mark.parametrize("status", ["skipped_deadline", "skipped_no_evidence", "failed", "empty"])
def test_every_status_and_mode_validates(status: str) -> None:
    for mode in ("on", "control"):
        b = AlsoNeededOut(status=status, mode=mode)  # type: ignore[arg-type]
        assert b.model_dump(mode="json") == {
            "status": status,
            "mode": mode,
            "items": [],
            "evidence": [],
            "quotes_dropped": 0,
        }


def test_the_block_refuses_what_is_not_its_shape() -> None:
    with pytest.raises(ValidationError):
        AlsoNeededOut(status="done", mode="on")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AlsoNeededOut(status="ok", mode="off")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AlsoNeededItemOut(question="q", why="w", status="maybe")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        FindingOut(quote="q", evidence_id="u", extra=1)  # type: ignore[call-arg]


def test_usage_without_the_phase_has_no_anticipate_key() -> None:
    u = UsageOut(
        questions=0,
        tool_calls=0,
        tokens_by_role={},
        cost_usd=0.0,
        latency_ms_by_stage={},
        models={},
    )
    assert "anticipate_tool_calls" not in u.model_dump(mode="json")
    assert (
        u.model_copy(update={"anticipate_tool_calls": 0}).model_dump()["anticipate_tool_calls"] == 0
    )


# ---------------------------------------------------------------- (d) Want.anticipate_mode


def test_an_unset_anticipate_is_off_on_every_server() -> None:
    for mode in ("citing", "brief", "frozen", "attributed"):
        assert Want().anticipate_mode(Settings(answerer_mode=mode)) == "off"  # type: ignore[arg-type]


@pytest.mark.parametrize("server", ["citing", "brief"])
@pytest.mark.parametrize("named", ["off", "on", "control"])
def test_a_production_server_runs_the_named_mode(server: str, named: str) -> None:
    s = Settings(answerer_mode=server)  # type: ignore[arg-type]
    assert Want(anticipate=named).anticipate_mode(s) == named  # type: ignore[arg-type]


@pytest.mark.parametrize("server", ["frozen", "attributed"])
@pytest.mark.parametrize("named", ["off", "on", "control"])
def test_a_research_server_refuses_a_named_mode_as_it_refuses_a_format(
    server: str, named: str
) -> None:
    s = Settings(answerer_mode=server)  # type: ignore[arg-type]
    with pytest.raises(FormatError) as e:
        Want(anticipate=named).anticipate_mode(s)  # type: ignore[arg-type]
    assert f"answerer_mode {server!r}, a research mode" in str(e.value)
    assert "want.anticipate" in str(e.value)
    with pytest.raises(FormatError):  # the format's own refusal, for comparison
        Want(format="citing").answer_format(s)


# ------------------------------------------------------------------------ (e) settings


def test_the_new_settings_defaults() -> None:
    s = Settings()
    assert s.anticipator_model == "" and s.reader_model == ""  # "": the answerer's model
    assert s.anticipator_route == s.answerer_model == s.reader_route
    assert s.anticipator_reasoning_effort == "low" and s.reader_reasoning_effort == "low"
    assert s.anticipate_questions == 3
    assert s.anticipate_min_s == 12.0


def test_the_routes_follow_the_answerer_unless_named() -> None:
    s = Settings(answerer_model="openai/aws/other")
    assert s.anticipator_route == "openai/aws/other" == s.reader_route
    s = Settings(anticipator_model="openai/aws/a", reader_model="openai/aws/r")
    assert (s.anticipator_route, s.reader_route) == ("openai/aws/a", "openai/aws/r")


def test_no_existing_default_moved() -> None:
    now = settings_defaults()
    assert set(now) - set(BASE_SETTINGS_DEFAULTS) == NEW_SETTINGS | LATER_SETTINGS
    assert {k: now[k] for k in BASE_SETTINGS_DEFAULTS} == BASE_SETTINGS_DEFAULTS


def test_the_environment_names_follow_the_prefix_pattern() -> None:
    env = {
        "PINQ_SEEK_ANTICIPATOR_MODEL": "openai/aws/a",
        "PINQ_SEEK_READER_MODEL": "openai/aws/r",
        "PINQ_SEEK_ANTICIPATOR_REASONING_EFFORT": "medium",
        "PINQ_SEEK_READER_REASONING_EFFORT": "none",
        "PINQ_SEEK_ANTICIPATE_QUESTIONS": "5",
        "PINQ_SEEK_ANTICIPATE_MIN_S": "20",
    }
    assert {env_name(f) for f in NEW_SETTINGS} == set(env)
    s = Settings.from_env(env)
    assert (s.anticipator_model, s.reader_model) == ("openai/aws/a", "openai/aws/r")
    assert (s.anticipator_reasoning_effort, s.reader_reasoning_effort) == ("medium", "none")
    assert (s.anticipate_questions, s.anticipate_min_s) == (5, 20.0)


@pytest.mark.parametrize("n", [0, 6])
def test_the_question_count_is_one_to_five(n: int) -> None:
    with pytest.raises(ValidationError):
        Settings(anticipate_questions=n)


def test_a_negative_minimum_time_is_refused() -> None:
    with pytest.raises(ValidationError):
        Settings(anticipate_min_s=-1.0)
