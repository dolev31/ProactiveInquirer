"""`linked`: "off is identical" (docs/SEEK_LINKED.md, "Surfaces").

Everything below is pinned against goldens recorded by running the code from BEFORE this
feature with `tests/seek/_linked_base.py` (and `_anticipate_base.py`, for what that pinned
before `also_needed`): the bytes an MCP client and an HTTP client receive, the record the
run store keeps, the listing, the fingerprint, the schemas, the settings. A run that does not
ask for `linked` is those bytes; so is one that names `off`, but for the request it stores.

The goldens were recorded twice and agreed. Run ids are masked (random per run).
"""

from __future__ import annotations

from typing import Any

import pytest
from tests.seek._anticipate_base import (
    canon,
    off_run,
    off_run_golden,
    settings_defaults,
    sha,
    tool_shas,
)
from tests.seek._linked_base import schema_shas, wire
from tests.seek.test_anticipate_driver import BASE_OFF
from tests.seek.test_anticipate_models import BASE_SCHEMAS
from tests.seek.test_linked_models import OTHER_TRACKS_SETTINGS

from pinq_service import driver as driver_mod
from pinq_service.mcp_server import summary
from pinq_service.settings import Settings

LINKED_SETTINGS = {
    "linked_max_links",
    "linked_max_chars",
    "linked_quote_chars",
    "linked_k",
    "linked_min_s",
}
# The settings added since the base are exactly this feature's and the other features' (named in
# test_linked_models.py); each group's defaults are pinned by its own feature's tests.

# what an MCP client and an HTTP client receive of one run (clock frozen at 0, run id masked),
# and what the run store keeps of it, before `linked`
BASE_WIRE: dict[str, Any] = {
    "http_json": (
        "01ef0d17ab1d37a8a98d45a4a6ed0aafa5fff27c11ad42779b1adab5050a1b2a"  # pragma: allowlist secret
    ),
    "http_status": 200,
    "mcp_structured": (
        "01ef0d17ab1d37a8a98d45a4a6ed0aafa5fff27c11ad42779b1adab5050a1b2a"  # pragma: allowlist secret
    ),
    "mcp_text": "Martin Eberhard and Marc Tarpenning founded Tesla [E1][E2].\n\nstop_reason: done; evidence items: 2 cited of 2; questions: 2; run_id: RUN",
    "stored_keys": [
        "prompt_hashes",
        "request",
        "response",
        "run_id",
        "seek_answer_format",
        "seek_answer_template",
        "seek_attribution",
        "seek_brief",
        "seek_cut",
        "seek_cut_calls",
        "seek_error",
        "seek_grounding",
        "seek_meta_opening",
        "seek_meta_opening_unhedged",
        "seek_profile",
        "seek_profile_overrides",
        "seek_questioner",
        "seek_questioner_reasks",
        "seek_questioner_reasks_skipped",
        "seek_reasoning_effort",
        "seek_repeat_allowance",
        "seek_repeats_executed",
        "seek_stop_cause",
        "template_version",
        "trajectory",
    ],
    "stored_record": (
        "f0d968368afdb9a00c76a689e68945d63aa3dd245c431cfdfb05f98ba361dabf"  # pragma: allowlist secret
    ),
    "stored_response": (
        "01ef0d17ab1d37a8a98d45a4a6ed0aafa5fff27c11ad42779b1adab5050a1b2a"  # pragma: allowlist secret
    ),
    "tool": (
        "c6395f92fca98b8d7ffddba207e190c5fcd34fa0709fda64422a7a50ef28010b"  # pragma: allowlist secret
    ),
}

# sha256(canon(settings_defaults())) before `linked`
BASE_SETTINGS_SHA = (
    "c8691ff26f4843ac19b4f47a309d9e7d64aadd450f5399c1d1af37cfb3b750c8"  # pragma: allowlist secret
)
# sha256(canon(tool_shas())) before `linked` (24 listings: both servers, each format, rule, listing)
BASE_TOOLS_SHA = (
    "b6a20a06aed414b8b9f9f099edbb11c8dd606660bb3d8bb34f611cfc39065697"  # pragma: allowlist secret
)


def test_an_mcp_and_an_http_call_without_the_mode_are_the_commit_befores(tmp_path: Any) -> None:
    assert wire(tmp_path) == BASE_WIRE


def test_a_connection_naming_off_is_the_same_but_for_the_request_it_stores(tmp_path: Any) -> None:
    got = wire(tmp_path, mcp_path="/mcp?linked=off")
    for key in set(BASE_WIRE) - {"stored_record"}:
        assert got[key] == BASE_WIRE[key], key  # the listing, the structured result, the text
    assert got["stored_record"] != BASE_WIRE["stored_record"]  # its request says want.linked=off


def test_the_response_and_record_of_a_run_are_the_commit_befores() -> None:
    for mode in ("citing", "brief"):
        assert off_run_golden(mode) == BASE_OFF[mode]


def test_a_named_off_run_is_the_unnamed_run_but_for_the_stored_request() -> None:
    plain = off_run("citing")
    named = _named_off()
    assert named.response.model_dump_json() == plain.response.model_dump_json()
    assert summary(named.response) == summary(plain.response)
    rec_p, rec_n = plain.persistence_record(), named.persistence_record()
    assert set(rec_n) == set(rec_p) and "seek_linked" not in rec_n
    assert rec_n["trajectory"] == rec_p["trajectory"]
    assert rec_n["response"] == rec_p["response"]


def _named_off() -> Any:
    from tests.seek._anticipate_base import HOSTED, NEED, TENANT
    from tests.seek.test_driver import HAPPY, FakeFactory, LLMs

    from pinq_service.driver import SeekDriver
    from pinq_service.models import SeekRequest

    d = SeekDriver(
        Settings(), source_factory=FakeFactory(), llm_factory=LLMs(HAPPY), clock=lambda: 0.0
    )
    body = {
        "need": NEED,
        "context": "The caller knows Tesla makes it.",
        "sources": [HOSTED],
        "want": {"linked": "off"},
    }
    return d.execute(SeekRequest.model_validate(body), tenant=TENANT, run_id="run-1")


@pytest.mark.parametrize("named", [None, "off"])
def test_off_never_reaches_the_phase(monkeypatch: pytest.MonkeyPatch, named: str | None) -> None:
    """The strongest form of "off": the phase's code is not called, so a defect in it cannot
    touch a run that did not ask."""

    def boom(**kw: Any) -> Any:
        raise AssertionError("run_linked was called with linked off")

    monkeypatch.setattr(driver_mod, "run_linked", boom)
    out = off_run("citing") if named is None else _named_off()
    assert out.response.linked is None and out.linked == {}


@pytest.mark.usefixtures("as_written")
def test_every_listing_is_the_commit_befores() -> None:
    assert sha(canon(tool_shas())) == BASE_TOOLS_SHA


def test_the_response_schemas_are_the_commit_befores() -> None:
    assert schema_shas() == BASE_SCHEMAS


def test_no_default_moved_and_the_only_settings_added_are_the_known_ones() -> None:
    now = settings_defaults()
    added = LINKED_SETTINGS | OTHER_TRACKS_SETTINGS
    assert added <= set(now)
    assert sha(canon({k: v for k, v in now.items() if k not in added})) == BASE_SETTINGS_SHA
    assert now["evidence_digest_chars"] == 6000  # the documented default
