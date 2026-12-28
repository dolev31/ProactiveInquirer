"""Every tool description the service can list has at most 1,024 characters: some MCP clients cut a
longer one, and some model APIs refuse the tool."""

from __future__ import annotations

import itertools
import re
from urllib.parse import urlencode

import pytest

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import mcp_server
from pinq_service.mcp_server import (
    ANTICIPATE_SENTENCE,
    CONTEXT_CLAUSE,
    CONTEXT_MODES,
    CONTEXT_USER_CLAUSE,
    LINKED_SENTENCE,
    LISTINGS,
    MAX_DESCRIPTION,
    QUERY_PARAMETERS,
    agent_description,
    connection_query,
    fitted,
    tool_definition,
    tool_description,
)
from pinq_service.models import (
    ANSWER_FORMATS,
    ANTICIPATE_MODES,
    BRIEF_RULES,
    LINKED_MODES,
    REQUEST_FORMATS,
    FormatError,
)
from pinq_service.settings import Settings

VALUES = {
    "format": REQUEST_FORMATS,
    "rule": BRIEF_RULES,
    "listing": LISTINGS,
    "anticipate": ANTICIPATE_MODES,
    "linked": LINKED_MODES,
    "context": CONTEXT_MODES,
}


def servers() -> list[Settings]:
    """Every setting the description reads: the Questioner's kind, the server's own format and rule,
    and the deadline's floor (a long number)."""
    out = []
    for profile, mode, rule in itertools.product(
        ("gateway", "selfhosted"), ANSWER_FORMATS, BRIEF_RULES
    ):
        s = Settings(profile=profile, answerer_mode=mode, brief_answer_rule=rule)
        out.append(s.model_copy(update={"answer_reserve_s": 101.125}))
    return out


def connections(settings: Settings) -> list[tuple]:
    """What every address the service accepts chooses: all values of all parameters together."""
    out = []
    for values in itertools.product(*((None, *VALUES[p]) for p in VALUES)):
        query = urlencode({p: v for p, v in zip(VALUES, values, strict=True) if v is not None})
        try:
            out.append(connection_query(query.encode(), settings))
        except FormatError:
            continue
    return out


def test_every_description_the_service_can_list_fits() -> None:
    assert set(VALUES) == QUERY_PARAMETERS  # a new parameter is tried too
    n, too_long = 0, []
    for settings in servers():
        for choice in connections(settings):
            n += 1
            text = tool_definition(settings, *choice).description or ""
            if len(text) > 1024:
                too_long.append((len(text), choice))
    assert n > 1000 and not too_long, (len(too_long), max(too_long)[:2])


def written(settings: Settings, choice: tuple) -> str:
    """The same description as it is written, whatever its length."""
    fmt, rule, listing, anticipate, linked, context = choice
    text = tool_description(settings, fmt, rule)
    if listing is not None:
        text = agent_description(text, (fmt or settings.answerer_mode) == "brief")
    if anticipate in mcp_server.ANTICIPATE_LISTED:
        text = f"{text} {ANTICIPATE_SENTENCE}"
    if linked in mcp_server.LINKED_LISTED:
        text = f"{text} {LINKED_SENTENCE}"
    if context in mcp_server.CONTEXT_LISTED:
        text = text.replace(CONTEXT_CLAUSE, CONTEXT_USER_CLAUSE)
    return text


def test_one_that_fits_is_listed_as_written_and_a_long_one_still_says_what_matters() -> None:
    settings = Settings(profile="gateway")
    long = 0
    for choice in connections(settings):
        fmt, rule, listing, anticipate, linked, context = choice
        text = tool_definition(settings, *choice).description or ""
        whole = written(settings, choice)
        if len(whole) <= MAX_DESCRIPTION:
            assert text == whole, choice
            continue
        long += 1
        # each option is still named, and what the caller passes, reads and must not obey
        assert ("also_needed" in text) == (anticipate in mcp_server.ANTICIPATE_LISTED), choice
        assert ("It also returns linked" in text) == (linked in mcp_server.LINKED_LISTED), choice
        user = context in mcp_server.CONTEXT_LISTED or fmt == "dossier"
        assert ("the user's situation" in text) == user, choice
        assert "`need` is what you want to find out" in text and "never" in text, choice
        assert ("sources you name" in text) == (listing is None), choice
        if fmt == "brief":
            assert "computed status (answered, partial, evidence_only or not_found)" in text
            assert "Seek's reading of findings" in text and "or search again" in text
        assert text[0].isupper() and text.endswith(".")
        assert not re.search(r"  | [,;]| \.(?!\.)", text), choice  # no seam shows
    assert long > 20


def test_a_text_that_cannot_be_made_to_fit_is_refused() -> None:
    with pytest.raises(ValueError, match="1100 characters"):
        fitted("x" * 1100)
