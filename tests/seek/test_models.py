"""The API contract: request validation, secret handling, response round-trip."""

from __future__ import annotations

import json
import os

import pytest
from pydantic import TypeAdapter, ValidationError

from pinq_service.models import (
    AnswerOut,
    EvidenceOut,
    HostedSourceSpec,
    HttpSourceSpec,
    Limits,
    McpSourceSpec,
    McpToolPolicy,
    SeekRequest,
    SeekResponse,
    SourceSpec,
    ToolCallOut,
    TrailOut,
    UsageOut,
    Want,
)

SECRET = "sk-live-do-not-leak-4242"  # pragma: allowlist secret (a test sentinel)


def test_minimal_request_takes_documented_defaults() -> None:
    r = SeekRequest(need="Who founded the company?")
    assert r.context == ""
    assert r.want == Want(answer_style="short", max_words=60, include_evidence=True)
    assert r.sources is None
    assert r.limits == Limits()
    assert r.limits.max_questions is None and r.limits.deadline_ms is None
    assert r.idempotency_key is None


@pytest.mark.parametrize(
    "body",
    [
        {"need": "x", "bogus": 1},
        {"need": "x", "want": {"style": "short"}},
        {"need": "x", "limits": {"max_turns": 3}},
        {"need": "x", "sources": [{"type": "hosted", "collection": "wiki", "k": 3}]},
    ],
)
def test_unknown_fields_are_rejected_at_every_level(body: dict) -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SeekRequest.model_validate(body)


@pytest.mark.parametrize(
    "body",
    [
        {"need": ""},
        {"need": "x" * 4001},
        {"need": "x", "context": "c" * 16001},
        {"need": "x", "idempotency_key": "k" * 129},
        {"need": "x", "want": {"max_words": 0}},
        {"need": "x", "want": {"max_words": 401}},
        {"need": "x", "want": {"answer_style": "essay"}},
        {"need": "x", "sources": []},
        {"need": "x", "sources": [{"type": "hosted", "collection": "c"}] * 9},
    ],
)
def test_request_bounds(body: dict) -> None:
    with pytest.raises(ValidationError):
        SeekRequest.model_validate(body)


def test_request_bounds_are_inclusive() -> None:
    r = SeekRequest(
        need="x" * 4000,
        context="c" * 16000,
        want={"max_words": 400},
        idempotency_key="k" * 128,
        sources=[{"type": "hosted", "collection": f"c{i}", "name": f"n{i}"} for i in range(8)],
    )
    assert len(r.sources) == 8


@pytest.mark.parametrize(
    "limits,ok",
    [
        ({"max_questions": 1}, True),
        ({"max_questions": 16}, True),
        ({"max_questions": 0}, False),
        ({"max_questions": 17}, False),
        ({"max_tool_calls": 1}, True),
        ({"max_tool_calls": 64}, True),
        ({"max_tool_calls": 0}, False),
        ({"max_tool_calls": 65}, False),
        ({"deadline_ms": 2000}, True),
        ({"deadline_ms": 300000}, True),
        ({"deadline_ms": 1999}, False),
        ({"deadline_ms": 300001}, False),
        ({"max_cost_usd": 0.01}, True),
        ({"max_cost_usd": 0}, False),
        ({"max_cost_usd": -1}, False),
    ],
)
def test_limits_bounds(limits: dict, ok: bool) -> None:
    if ok:
        Limits.model_validate(limits)
    else:
        with pytest.raises(ValidationError):
            Limits.model_validate(limits)


def test_discriminator_picks_the_source_type() -> None:
    r = SeekRequest.model_validate(
        {
            "need": "x",
            "sources": [
                {"type": "hosted", "collection": "wiki"},
                {"type": "http", "url": "https://search.example.com/q"},
                {
                    "type": "mcp",
                    "url": "https://mcp.example.com/mcp",
                    "tools": [{"name": "lookup", "trust_read_only": True, "query_arg": "term"}],
                },
            ],
        }
    )
    hosted, http, mcp = r.sources
    assert isinstance(hosted, HostedSourceSpec) and hosted.retrieval == "bm25"
    assert isinstance(http, HttpSourceSpec) and str(http.url) == "https://search.example.com/q"
    assert isinstance(mcp, McpSourceSpec)
    assert mcp.tools == (McpToolPolicy(name="lookup", trust_read_only=True, query_arg="term"),)


@pytest.mark.parametrize(
    "source",
    [
        {"type": "ftp", "url": "https://x.example.com"},
        {"type": "hosted"},
        {"type": "http"},
        {"type": "http", "url": "not a url"},
        {"type": "hosted", "collection": "wiki", "retrieval": "dense"},
        {"collection": "wiki"},
    ],
)
def test_malformed_sources_are_rejected(source: dict) -> None:
    with pytest.raises(ValidationError):
        SeekRequest.model_validate({"need": "x", "sources": [source]})


@pytest.mark.parametrize("bad", ["../other-tenant", "Wiki", "a/b", "", "x" * 65])
def test_collection_names_cannot_escape_the_tenant(bad: str) -> None:
    with pytest.raises(ValidationError):
        HostedSourceSpec(type="hosted", collection=bad)


@pytest.mark.parametrize("bad", ["a/b", "", " x", "x" * 65])
def test_source_names_cannot_break_the_corpus_id(bad: str) -> None:
    # corpus_id is f"{source}/{tool}": a "/" in a source name would make it ambiguous.
    with pytest.raises(ValidationError):
        HostedSourceSpec(type="hosted", collection="wiki", name=bad)


def test_duplicate_source_names_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate source name"):
        SeekRequest.model_validate(
            {
                "need": "x",
                "sources": [
                    {"type": "hosted", "collection": "a", "name": "docs"},
                    {"type": "hosted", "collection": "b", "name": "docs"},
                ],
            }
        )


def _with_headers() -> SeekRequest:
    return SeekRequest.model_validate(
        {
            "need": "x",
            "sources": [
                {
                    "type": "http",
                    "url": "https://s.example.com",
                    "headers": {"Authorization": SECRET},
                },
                {"type": "mcp", "url": "https://m.example.com/mcp", "headers": {"X-Key": SECRET}},
            ],
        }
    )


def test_headers_never_appear_when_serialized() -> None:
    r = _with_headers()
    assert SECRET not in r.model_dump_json()
    assert SECRET not in str(r.model_dump())
    assert SECRET not in repr(r)
    assert r.model_dump(mode="json")["sources"][0]["headers"] == {"Authorization": "***"}


def test_headers_remain_usable_by_the_service() -> None:
    http, mcp = _with_headers().sources
    assert http.headers["Authorization"].get_secret_value() == SECRET
    assert mcp.headers["X-Key"].get_secret_value() == SECRET


def test_validation_errors_do_not_echo_headers() -> None:
    # The url is missing, so the error is raised on the dict that also carries the secret.
    with pytest.raises(ValidationError) as err:
        SeekRequest.model_validate(
            {"need": "x", "sources": [{"type": "http", "headers": {"Authorization": SECRET}}]}
        )
    assert SECRET not in str(err.value)
    # errors() always carries the raw input unless asked not to; no model setting changes that.
    # Anything that renders errors (the API's 400 handler) must pass include_input=False.
    assert SECRET in str(err.value.errors())
    assert SECRET not in str(err.value.errors(include_input=False))


def test_models_are_frozen() -> None:
    r = SeekRequest(need="x")
    with pytest.raises(ValidationError):
        r.need = "y"  # type: ignore[misc]


def _response() -> SeekResponse:
    return SeekResponse(
        run_id="run-1",
        answer=AnswerOut(text="Ada Lovelace [e1].", citations=["e1"], hedged=False),
        evidence=[
            EvidenceOut(
                id="e1",
                source="hosted:wiki",
                doc_id="doc-7",
                title="Ada",
                uri="https://example.com/ada",
                text="Ada Lovelace wrote the first program.",
                found_by_question=0,
            ),
            EvidenceOut(id="e2", source="mcp:docs", doc_id="sha:ab", text="t", found_by_question=1),
        ],
        trail=[
            TrailOut(
                index=0,
                question="Who wrote the first program?",
                tool_calls=[ToolCallOut(source="hosted:wiki", tool="search", status="ok")],
                new_evidence_ids=["e1"],
            ),
            TrailOut(
                index=1,
                question="Anything else?",
                tool_calls=[ToolCallOut(source="mcp:docs", tool="get", status="timeout")],
                new_evidence_ids=[],
            ),
        ],
        open_questions=["Anything else?"],
        stop_reason="done",
        usage=UsageOut(
            questions=2,
            tool_calls=2,
            tokens_by_role={"inquirer": 120, "drafter": 900},
            cost_usd=0.0031,
            latency_ms_by_stage={"loop": 5100, "answer": 800},
            models={"inquirer": "qd-questioner"},
        ),
        warnings=["tool mcp:docs/delete refused: destructive"],
    )


def test_response_round_trips_through_json() -> None:
    r = _response()
    assert SeekResponse.model_validate_json(r.model_dump_json()) == r


def test_evidence_title_and_uri_are_optional() -> None:
    e = _response().evidence[1]
    assert e.title == "" and e.uri is None


@pytest.mark.parametrize("field,value", [("stop_reason", "timeout"), ("stop_reason", "")])
def test_stop_reason_is_a_closed_set(field: str, value: str) -> None:
    body = _response().model_dump()
    body[field] = value
    with pytest.raises(ValidationError):
        SeekResponse.model_validate(body)


def test_tool_call_status_is_a_closed_set() -> None:
    with pytest.raises(ValidationError):
        ToolCallOut(source="s", tool="t", status="maybe")


# --------------------------------------------------------------------------- review hardening


def test_source_spec_is_the_discriminated_union() -> None:
    adapter = TypeAdapter(SourceSpec)
    assert isinstance(
        adapter.validate_python({"type": "hosted", "collection": "c"}), HostedSourceSpec
    )
    import pinq_service.models as m

    assert not hasattr(m, "Source")  # the old name would shadow sources.base.Source


@pytest.mark.parametrize("need", [" ", "\n\t ", "\u2003"])
def test_need_must_contain_text(need: str) -> None:
    with pytest.raises(ValidationError, match="need"):
        SeekRequest(need=need)


@pytest.mark.parametrize("key", ["abc", "run-1.2_x:y", "k" * 128])
def test_idempotency_key_pattern_accepts(key: str) -> None:
    assert SeekRequest(need="x", idempotency_key=key).idempotency_key == key


@pytest.mark.parametrize("key", ["", "has space", "k" * 129, "a/b", "é", "a\nb"])
def test_idempotency_key_pattern_rejects(key: str) -> None:
    with pytest.raises(ValidationError):
        SeekRequest(need="x", idempotency_key=key)


@pytest.mark.parametrize(
    "body",
    [
        {"need": "x", "want": {"max_words": True}},
        {"need": "x", "want": {"max_words": "60"}},
        {"need": "x", "want": {"max_words": 60.0}},
        {"need": "x", "want": {"include_evidence": 1}},
        {"need": "x", "want": {"include_evidence": "true"}},
        {"need": "x", "limits": {"max_questions": True}},
        {"need": "x", "limits": {"max_questions": "3"}},
        {"need": "x", "limits": {"deadline_ms": 5000.0}},
        {"need": "x", "limits": {"max_cost_usd": "0.5"}},
        {"need": "x", "limits": {"max_cost_usd": True}},
        {"need": 5},
        {
            "need": "x",
            "sources": [
                {
                    "type": "mcp",
                    "url": "https://m.example.com",
                    "tools": [{"name": "t", "trust_read_only": 1}],
                }
            ],
        },
    ],
)
def test_request_scalars_are_strict(body: dict) -> None:
    with pytest.raises(ValidationError):
        SeekRequest.model_validate(body)


def test_strict_scalars_still_accept_json_and_lists() -> None:
    body = {
        "need": "x",
        "want": {"max_words": 10, "include_evidence": False},
        "limits": {"max_questions": 3, "max_cost_usd": 1},  # an int is a valid float
        "sources": [{"type": "hosted", "collection": "c"}],
    }
    for r in (SeekRequest.model_validate(body), SeekRequest.model_validate_json(json.dumps(body))):
        assert r.limits.max_cost_usd == 1.0 and isinstance(r.sources, tuple)


@pytest.mark.parametrize("value", ["Infinity", "NaN", "-Infinity"])
def test_non_finite_floats_are_rejected(value: str) -> None:
    with pytest.raises(ValidationError):
        Limits.model_validate_json(f'{{"max_cost_usd": {value}}}')
    with pytest.raises(ValidationError):
        Limits(max_cost_usd=float(value.lower().replace("infinity", "inf")))
    usage = {
        "questions": 0,
        "tool_calls": 0,
        "tokens_by_role": {},
        "cost_usd": float("nan"),
        "latency_ms_by_stage": {},
        "models": {},
    }
    with pytest.raises(ValidationError):
        UsageOut.model_validate(usage)


@pytest.mark.parametrize(
    "url",
    [
        "https://user:pw@search.example.com/q",  # pragma: allowlist secret (fake)
        "https://token@search.example.com/q",
    ],
)
@pytest.mark.parametrize("kind", ["http", "mcp"])
def test_credentials_in_source_urls_are_rejected(kind: str, url: str) -> None:
    with pytest.raises(ValidationError, match="headers") as err:
        SeekRequest.model_validate({"need": "x", "sources": [{"type": kind, "url": url}]})
    assert "pw" not in str(err.value) and "token@" not in str(err.value)


def _http(headers: dict) -> dict:
    return {
        "need": "x",
        "sources": [{"type": "http", "url": "https://s.example.com", "headers": headers}],
    }


@pytest.mark.parametrize(
    "headers",
    [
        {"Bad Name": "v"},
        {"X-Ok:": "v"},
        {"": "v"},
        {"X-\u00e9": "v"},
        {"Host": "internal"},
        {"content-length": "0"},
        {"Transfer-Encoding": "chunked"},
        {"Accept-Encoding": "gzip"},  # the service needs identity bodies to cap them
        {"Connection": "close"},
        {"Keep-Alive": "x"},
        {"Upgrade": "h2c"},
        {"TE": "trailers"},
        {"Trailer": "x"},
        {"Proxy-Authorization": "x"},
        {"Proxy-Connection": "x"},
        {"X-Key": "a" * 4097},
        {"X-Key": "line\r\nInjected: 1"},
        {"X-Key": "nul\x00"},
        {"X-Key": "next-line\x85"},  # C1 control
        {"X-Key": "caf\u00e9"},  # non-ASCII would fail later as UnicodeEncodeError
        {"X-Key": "\u2028"},
        {"X-Key": "***"},  # a redacted dump must never validate as a credential
        {"X-Key": "a", "x-key": "b"},
        {f"X-H{i}": "v" for i in range(33)},
    ],
)
def test_bad_headers_are_rejected(headers: dict) -> None:
    with pytest.raises(ValidationError):
        SeekRequest.model_validate(_http(headers))


def test_good_headers_pass() -> None:
    headers = {f"X-H{i}": "v" for i in range(31)} | {"Authorization": "a" * 4096}
    (src,) = SeekRequest.model_validate(_http(headers)).sources
    assert len(src.headers) == 32


def test_header_value_errors_do_not_echo_the_value() -> None:
    with pytest.raises(ValidationError) as err:
        SeekRequest.model_validate(_http({"X-Key": SECRET + "\n"}))
    assert SECRET not in str(err.value)
    assert SECRET not in str(err.value.errors(include_input=False))


def test_a_redacted_dump_does_not_validate_back() -> None:
    dumped = _with_headers().model_dump_json()
    with pytest.raises(ValidationError, match="redacted"):
        SeekRequest.model_validate_json(dumped)


def test_duplicate_mcp_tool_policies_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate tool policy"):
        McpSourceSpec(type="mcp", url="https://m.example.com", tools=[{"name": "t"}, {"name": "t"}])


def test_collections_are_tuples_so_frozen_means_immutable() -> None:
    r = SeekRequest.model_validate(
        {
            "need": "x",
            "sources": [{"type": "mcp", "url": "https://m.example.com", "tools": [{"name": "t"}]}],
        }
    )
    assert isinstance(r.sources, tuple) and isinstance(r.sources[0].tools, tuple)
    resp = _response()
    for value in (
        resp.evidence,
        resp.trail,
        resp.open_questions,
        resp.warnings,
        resp.answer.citations,
        resp.trail[0].tool_calls,
        resp.trail[0].new_evidence_ids,
    ):
        assert isinstance(value, tuple)
    hash(resp.answer), hash(resp.trail[0]), hash(resp.evidence[0]), hash(r.limits), hash(r.want)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch):
    for key in [k for k in os.environ if k.startswith("PINQ_SEEK_")]:
        monkeypatch.delenv(key)
    from pinq_service.settings import Settings

    return Settings(max_questions_limit=10, default_max_questions=4, default_deadline_ms=20000)


def test_clamp_fills_server_defaults(settings) -> None:
    assert Limits().clamp(settings) == Limits(
        max_questions=4, max_tool_calls=8, deadline_ms=20000, max_cost_usd=None
    )


def test_clamp_caps_at_the_server_limit_not_the_protocol_maximum(settings) -> None:
    # 16 is the protocol maximum; this server allows 10.
    clamped = Limits(max_questions=16, max_tool_calls=40, deadline_ms=13000, max_cost_usd=0.5)
    assert clamped.clamp(settings) == Limits(
        max_questions=10, max_tool_calls=40, deadline_ms=13000, max_cost_usd=0.5
    )
    assert Limits(max_questions=16).clamp(settings).max_tool_calls == 20


def test_limits_bounds_are_the_protocol_maxima() -> None:
    fields = Limits.model_fields
    assert {m.le for m in fields["max_questions"].metadata if hasattr(m, "le")} == {16}
    assert "clamp" in (Limits.__doc__ or "")


def test_header_values_may_carry_space_and_tab() -> None:
    (src,) = SeekRequest.model_validate(_http({"Authorization": "Bearer a\tb c~!"})).sources
    assert src.headers["Authorization"].get_secret_value() == "Bearer a\tb c~!"


def test_clamp_refuses_a_deadline_that_leaves_no_time_to_ask(settings) -> None:
    from pinq_service.models import LimitsError

    # The answer reserve plus one estimated turn: (6 + 6) s = 12000 with the defaults.
    reserve_ms = (settings.answer_reserve_s + settings.turn_estimate_s) * 1000
    assert reserve_ms == 12000
    with pytest.raises(LimitsError, match="deadline_ms"):
        Limits(deadline_ms=int(reserve_ms)).clamp(settings)
    with pytest.raises(LimitsError):
        Limits(deadline_ms=2000).clamp(settings)
    assert Limits(deadline_ms=int(reserve_ms) + 1).clamp(settings).deadline_ms == reserve_ms + 1
    assert issubclass(LimitsError, ValueError)


def test_citation_map_is_hashable_and_serializes_as_an_object() -> None:
    a = AnswerOut(
        text="X [E2]. Y [E1].",
        citations=["u2", "u1"],
        hedged=False,
        citation_map={"E2": "u2", "E1": "u1"},
    )
    hash(a)
    assert a.citation_map == (("E2", "u2"), ("E1", "u1"))
    dumped = a.model_dump(mode="json")
    assert dumped["citation_map"] == {"E2": "u2", "E1": "u1"}
    assert list(dumped["citation_map"]) == ["E2", "E1"]
    assert AnswerOut.model_validate(dumped) == a
    assert AnswerOut(text="t", citations=[], hedged=True).citation_map == ()


def test_citation_map_may_only_name_cited_ids() -> None:
    with pytest.raises(ValidationError):
        AnswerOut(text="t", citations=["u1"], hedged=False, citation_map={"E1": "u9"})


def test_evidence_omitted_defaults_false_and_round_trips() -> None:
    resp = _response()
    assert resp.evidence_omitted is False
    flipped = resp.model_copy(update={"evidence": (), "evidence_omitted": True})
    again = SeekResponse.model_validate_json(flipped.model_dump_json())
    assert again.evidence_omitted is True and again.evidence == ()
