"""The request and response models and the settings of `linked`
(docs/SEEK_LINKED.md, "Surfaces", "Volume", "What is returned").

Off is identical: a request without `want.linked` and a response without `linked` serialise to
the bytes the code before this feature produced. Those bytes are the `also_needed`
goldens (still exact when `linked` was added: `test_anticipate_models`), reused
here by import, plus the ones `_linked_base.py` recorded then.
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
    request_schema_sha,
    sha,
)
from tests.seek._linked_base import schema_shas
from tests.seek.test_anticipate_models import BASE_REQUEST, BASE_RESPONSE, BASE_SCHEMAS
from tests.seek.test_anticipate_surfaces import BASE_FORMAT_DESCRIPTION

from pinq_service.models import (
    AlsoNeededOut,
    FormatError,
    LinkedOut,
    LinkOut,
    SeekRequest,
    SeekResponse,
    UsageOut,
    Want,
)
from pinq_service.settings import Settings, env_name

# sha256(canon(settings_defaults())) before `linked`, the path fields left out
BASE_SETTINGS_DEFAULTS_SHA = (
    "c8691ff26f4843ac19b4f47a309d9e7d64aadd450f5399c1d1af37cfb3b750c8"  # pragma: allowlist secret
)
# sha256(canon(SeekRequest.model_json_schema())) before `linked` (with want.anticipate)
BASE_REQUEST_SCHEMA_SHA = (
    "4db23de92ea8cacbb93107638a0524021e1abd10fe3349ccff3f709b62d4f829"  # pragma: allowlist secret
)
NEW_LINKED_SETTINGS = {
    "linked_max_links",
    "linked_max_chars",
    "linked_quote_chars",
    "linked_k",
    "linked_min_s",
}
# Settings that other features added later: the bound on the evidence format's
# passage text, the applicability index (read by `pinq-seek index` only) and its controls
# of the dossier format. Their defaults are pinned by their own tests.
DOSSIER_SETTINGS = {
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
    "dossier_other_chars",
    "dossier_ask_questions",
    "dossier_ask_passages",
    "dossier_ask_looks",
    "dossier_ask_drafter",
    "dossier_ask_askers",
    "dossier_check_points",
    "dossier_reserve_s",
    "dossier_assess_reserve_s",
    "dossier_llm_timeout_s",
}
OTHER_TRACKS_SETTINGS = {
    "embed_threads",  # the threads of a local embedder
    "evidence_digest_chars",
    "applies_model",
    "applies_reasoning_effort",
    "applies_concurrency",
    # First use: empty by default, pinned by tests/seek/test_providers.py
    "llm_api_key_header",
    "role_base_urls",
    "model_prices",
    "model_extra_body",
    "probe_completion_interval_s",  # how often an idle service calls the models (test_idle_cost.py)
} | DOSSIER_SETTINGS


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in NEW_LINKED_SETTINGS:
        monkeypatch.delenv(env_name(name), raising=False)


# ------------------------------------------------------------------------- (a) request


@pytest.mark.parametrize("name", sorted(BASE_REQUEST))
def test_a_request_without_linked_serialises_as_at_the_base_commit(name: str) -> None:
    r = SeekRequest.model_validate(request_bodies()[name])
    assert canon(r.model_dump(mode="json")) == BASE_REQUEST[name]["python"]
    assert r.model_dump_json() == BASE_REQUEST[name]["json"]
    assert "linked" not in r.model_dump()["want"]  # absent, not null


@pytest.mark.parametrize("mode", ["off", "on"])
def test_a_named_linked_is_kept_and_dumped(mode: str) -> None:
    body = {**request_bodies()["minimal"], "want": {"linked": mode}}
    r = SeekRequest.model_validate(body)
    assert r.want.linked == mode
    assert r.model_dump(mode="json")["want"]["linked"] == mode
    assert SeekRequest.model_validate_json(r.model_dump_json()) == r


def test_linked_comes_after_anticipate_in_a_dump_and_each_is_absent_when_unset() -> None:
    w = Want(anticipate="on", linked="on")
    assert list(w.model_dump(mode="json"))[-2:] == ["anticipate", "linked"]
    assert "anticipate" not in Want(linked="on").model_dump()
    assert "linked" not in Want(anticipate="on").model_dump()


@pytest.mark.parametrize("bad", ["ON", "control", "yes", "", 1, True, ["on"]])
def test_an_unknown_linked_value_is_refused_without_echoing_it(bad: Any) -> None:
    with pytest.raises(ValidationError) as e:
        Want.model_validate({"linked": bad})
    if isinstance(bad, str) and bad:
        assert bad not in str(e.value)  # hide_input_in_errors


def test_the_request_schema_differs_from_the_base_by_the_one_field() -> None:
    schema = SeekRequest.model_json_schema()
    want = schema["$defs"]["Want"]["properties"]
    field = want.pop("linked")
    # The evidence and dossier formats add a third and a fourth `format`
    # value and a sentence about each; take that away and the schema is the base's, byte for byte (as test_anticipate_surfaces)
    fmt = want["format"]
    assert fmt["anyOf"][0]["enum"] == ["citing", "brief", "evidence", "dossier"]
    fmt["anyOf"][0]["enum"] = ["citing", "brief"]
    head, tail = BASE_FORMAT_DESCRIPTION.split("Unset:")
    assert fmt["description"].startswith(head) and fmt["description"].endswith("Unset:" + tail)
    fmt["description"] = BASE_FORMAT_DESCRIPTION
    assert sha(canon(schema)) == BASE_REQUEST_SCHEMA_SHA  # the commit before's, byte for byte
    assert field["default"] is None
    assert field["anyOf"][0] == {"enum": ["off", "on"], "type": "string"}
    assert request_schema_sha() != BASE_REQUEST_SCHEMA_SHA  # with the field: one more


# ------------------------------------------------------------------------ (b) response


def test_the_response_schemas_are_the_base_commit_s() -> None:
    now = schema_shas()
    assert now == BASE_SCHEMAS  # linked is SkipJsonSchema: the listing bytes did not move


def test_a_response_without_linked_dumps_the_base_bytes() -> None:
    r = constructed_response()
    assert r.linked is None
    assert canon(r.model_dump(mode="json")) == BASE_RESPONSE["python"]
    assert r.model_dump_json() == BASE_RESPONSE["json"]
    assert "linked" not in r.model_dump()  # absent, not null
    assert "linked_tool_calls" not in r.model_dump()["usage"]  # and no usage field either


def test_the_usage_model_has_no_field_for_the_phase() -> None:
    assert "linked" not in " ".join(UsageOut.model_fields)


# ------------------------------------------------------------------- (c) the block's shape


def link(**kw: Any) -> LinkOut:
    base: dict[str, Any] = {
        "cue": "subject to the conditions in Export Control Procedure",
        "kind": "subject_to",
        "target": "Export Control Procedure",
        "source_evidence_id": "u1",
        "source_doc_id": "d1",
        "cue_span": "26:77",
        "resolved": True,
        "status": "found",
        "target_doc_id": "e1",
        "target_title": "Export Control Procedure",
        "target_evidence_id": "u9",
        "target_uri": "https://d/e1",
        "quote": "Exports need a licence.",
    }
    return LinkOut(**{**base, **kw})


def block(**kw: Any) -> LinkedOut:
    base: dict[str, Any] = {
        "status": "ok",
        "found": 1,
        "shown": 1,
        "self_references": 0,
        "cut": 0,
        "ignored": 0,
        "scan_truncated": False,
        "max_links": 3,
        "max_chars": 2000,
        "chars": 99,
        "note": "",
        "tool_calls": 1,
        "links": (link(),),
    }
    return LinkedOut(**{**base, **kw})


def test_a_response_with_linked_dumps_the_documented_shape() -> None:
    r = constructed_response().model_copy(update={"linked": block()})
    d = json.loads(r.model_dump_json())
    assert d["linked"] == {
        "version": "linked-v1",
        "status": "ok",
        "found": 1,
        "shown": 1,
        "self_references": 0,
        "cut": 0,
        "ignored": 0,
        "scan_truncated": False,
        "max_links": 3,
        "max_chars": 2000,
        "chars": 99,
        "note": "",
        "tool_calls": 1,
        "links": [
            {
                "cue": "subject to the conditions in Export Control Procedure",
                "kind": "subject_to",
                "target": "Export Control Procedure",
                "source_evidence_id": "u1",
                "source_doc_id": "d1",
                "cue_span": "26:77",
                "resolved": True,
                "status": "found",
                "reason": "",
                "target_doc_id": "e1",
                "target_title": "Export Control Procedure",
                "target_evidence_id": "u9",
                "target_uri": "https://d/e1",
                "quote": "Exports need a licence.",
                "quote_cut": False,
                "candidates": [],
            }
        ],
    }
    assert r.model_dump(mode="json") == d
    # the rest of the response is the base's, byte for byte, with the key appended
    rest = {k: v for k, v in d.items() if k != "linked"}
    assert rest == json.loads(BASE_RESPONSE["json"])
    assert list(d)[-1] == "linked"
    assert SeekResponse.model_validate(d) == r  # a stored run reads back


def test_with_also_needed_too_linked_follows_it() -> None:
    r = constructed_response().model_copy(
        update={"also_needed": AlsoNeededOut(status="empty", mode="on"), "linked": block()}
    )
    assert list(r.model_dump(mode="json"))[-2:] == ["also_needed", "linked"]


@pytest.mark.parametrize("status", ["ok", "partial", "skipped_no_evidence", "failed"])
def test_every_block_status_validates(status: str) -> None:
    b = LinkedOut(status=status)  # type: ignore[arg-type]
    d = b.model_dump(mode="json")
    assert d["status"] == status and d["links"] == [] and d["version"] == "linked-v1"
    assert (d["found"], d["shown"], d["cut"], d["self_references"], d["ignored"]) == (0,) * 5
    assert d["note"] == "" and d["scan_truncated"] is False and d["tool_calls"] == 0


@pytest.mark.parametrize(
    "kind", ["subject_to", "except_unless", "supersession", "accordance", "described", "pointer"]
)
def test_every_family_is_a_kind(kind: str) -> None:
    assert link(kind=kind).kind == kind


@pytest.mark.parametrize(
    "status", ["found", "already_read", "not_found", "ambiguous", "not_searched"]
)
def test_every_link_status_validates(status: str) -> None:
    assert link(status=status).status == status


def test_the_block_refuses_what_is_not_its_shape() -> None:
    with pytest.raises(ValidationError):
        LinkedOut(status="done")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        link(kind="anticipation")
    with pytest.raises(ValidationError):
        link(status="maybe")
    with pytest.raises(ValidationError):
        link(extra=1)
    with pytest.raises(ValidationError):
        LinkedOut(status="ok", extra=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        block(found=-1)
    with pytest.raises(ValidationError):
        link().quote = "x"  # type: ignore[misc]  # frozen


# ----------------------------------------------------------------- (d) Want.linked_mode


def test_an_unset_linked_is_off_on_every_server() -> None:
    for mode in ("citing", "brief", "frozen", "attributed"):
        assert Want().linked_mode(Settings(answerer_mode=mode)) == "off"  # type: ignore[arg-type]


@pytest.mark.parametrize("server", ["citing", "brief"])
@pytest.mark.parametrize("named", ["off", "on"])
def test_a_production_server_runs_the_named_mode(server: str, named: str) -> None:
    s = Settings(answerer_mode=server)  # type: ignore[arg-type]
    assert Want(linked=named).linked_mode(s) == named  # type: ignore[arg-type]


@pytest.mark.parametrize("server", ["frozen", "attributed"])
@pytest.mark.parametrize("named", ["off", "on"])
def test_a_research_server_refuses_a_named_mode_as_it_refuses_a_format(
    server: str, named: str
) -> None:
    s = Settings(answerer_mode=server)  # type: ignore[arg-type]
    with pytest.raises(FormatError) as e:
        Want(linked=named).linked_mode(s)  # type: ignore[arg-type]
    assert f"answerer_mode {server!r}, a research mode" in str(e.value)
    assert "want.linked" in str(e.value)


# ------------------------------------------------------------------------ (e) settings


def test_the_new_settings_defaults_are_the_notes() -> None:
    s = Settings()
    assert s.linked_max_links == 3
    assert s.linked_max_chars == 2000
    assert s.linked_quote_chars == 600
    assert s.linked_k == 10
    assert s.linked_min_s == 8.0


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("linked_max_links", 0),
        ("linked_max_links", 11),
        ("linked_max_chars", 199),
        ("linked_max_chars", 20001),
        ("linked_quote_chars", 79),
        ("linked_quote_chars", 1201),
        ("linked_k", 0),
        ("linked_k", 51),
        ("linked_min_s", -0.5),
    ],
)
def test_a_setting_outside_its_bounds_is_refused(name: str, bad: float) -> None:
    with pytest.raises(ValidationError):
        Settings(**{name: bad})


@pytest.mark.parametrize(
    ("name", "edge"),
    [
        ("linked_max_links", 1),
        ("linked_max_links", 10),
        ("linked_max_chars", 200),
        ("linked_max_chars", 20000),
        ("linked_quote_chars", 80),
        ("linked_quote_chars", 1200),
        ("linked_k", 1),
        ("linked_k", 50),
        ("linked_min_s", 0.0),
    ],
)
def test_the_bounds_are_inclusive(name: str, edge: float) -> None:
    assert getattr(Settings(**{name: edge}), name) == edge


def test_the_environment_names_follow_the_prefix_pattern() -> None:
    env = {
        "PINQ_SEEK_LINKED_MAX_LINKS": "5",
        "PINQ_SEEK_LINKED_MAX_CHARS": "3000",
        "PINQ_SEEK_LINKED_QUOTE_CHARS": "300",
        "PINQ_SEEK_LINKED_K": "20",
        "PINQ_SEEK_LINKED_MIN_S": "2",
    }
    assert {env_name(f) for f in NEW_LINKED_SETTINGS} == set(env)
    s = Settings.from_env(env)
    assert (s.linked_max_links, s.linked_max_chars, s.linked_quote_chars) == (5, 3000, 300)
    assert (s.linked_k, s.linked_min_s) == (20, 2.0)


def test_the_settings_are_in_the_dump_and_nothing_else_of_the_run_moves() -> None:
    from tests.seek._anticipate_base import settings_defaults

    now = settings_defaults()
    assert NEW_LINKED_SETTINGS <= set(now)
    without = {k: v for k, v in now.items() if k not in NEW_LINKED_SETTINGS | OTHER_TRACKS_SETTINGS}
    # the digest of every other default before `linked` (tests/seek/_linked_base.py recorded it)
    assert sha(canon(without)) == BASE_SETTINGS_DEFAULTS_SHA


# --------------------------------------------------------------- source_shown (evidence format)


def _link(**kw: Any) -> LinkOut:
    base: dict[str, Any] = {
        "cue": "see Export Control Procedure",
        "kind": "pointer",
        "target": "Export Control Procedure",
        "source_evidence_id": "c/d1",
        "source_doc_id": "d1",
        "cue_span": "0:27",
        "resolved": False,
        "status": "not_found",
    }
    return LinkOut(**{**base, **kw})


def test_source_shown_is_absent_unless_the_format_says_what_the_caller_saw() -> None:
    """`source_shown` is None (absent from a dump, not null) in every format that shows the
    whole pack, and a boolean in the evidence format, whose caller sees only the digest."""
    assert _link().source_shown is None and "source_shown" not in _link().model_dump(mode="json")
    assert "source_shown" not in _link().model_dump_json()
    for flag in (True, False):
        link = _link(source_shown=flag)
        assert link.model_dump(mode="json")["source_shown"] is flag
        assert LinkOut.model_validate(link.model_dump(mode="json")) == link
    with pytest.raises(ValidationError):
        _link(source_shown="maybe")  # pydantic reads "yes" as true


def test_a_link_without_the_field_is_the_dump_it_was() -> None:
    keys = list(_link().model_dump(mode="json"))
    assert keys == [
        "cue",
        "kind",
        "target",
        "source_evidence_id",
        "source_doc_id",
        "cue_span",
        "resolved",
        "status",
        "reason",
        "target_doc_id",
        "target_title",
        "target_evidence_id",
        "target_uri",
        "quote",
        "quote_cut",
        "candidates",
    ]
