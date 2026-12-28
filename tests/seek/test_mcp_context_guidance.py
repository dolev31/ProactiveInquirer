"""`/mcp?context=user`: the connection option that rewords how the tool describes `context`
(SEEK context guidance, docs/SEEK.md "Context guidance"). Fake models only.

WHY. In a dev run of a planted-needs benchmark, agents called the Seek tool with an empty
`context` in nearly every call (12 of 13 scenarios under the anticipate arm, 13 of 13 under
plain citing). The description says "`context` is what you already know"; an agent can read
that as its own knowledge rather than the user's situation. The option lists a different
sentence for it. Nothing here says the new sentence changes what an agent passes: that is not
measured.

What is pinned:
(a) off, which is the option absent, `context=off`, or `context=None`: the tool listing of every
    connection the matrix names (4 servers, 176 listings; `_context_matrix.combos()`) is the
    sha256 recorded from the code before the option existed (`_context_golden`);
(b) on: the description is the off description with the one clause replaced by the frozen
    wording, once, in every format (citing, brief, evidence), both listings, every also_needed
    and linked mode; every other field of the tool is equal, and the frozen wording's sha256 is
    pinned here as a literal;
(c) the `context` argument's property schema is the same on and off (it carries no
    description of its own: the clause is only in the tool description);
(d) the query: the same parsing, refusals and research-mode refusal as the other options, and
    `connection_options`, `connection_choice` and `connection_params` still return what they
    returned;
(e) a call is the same call: the arguments, the stored request, the idempotency fingerprint
    (so a key replays across a `context=user` and a plain connection), and the run;
(f) a clause the base text no longer holds stops the server, as a stale edit does.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest
from tests.seek._context_golden import GOLDEN
from tests.seek._context_matrix import (
    SERVERS,
    Combo,
    canon,
    combos,
    key,
    settings,
    sha,
    tool_sha,
)
from tests.seek.test_api import AUTH, ScriptedDriver
from tests.seek.test_mcp_agent_listing import (
    NEED,
    call,
    error_of,
    listed,
    served_with_default,
    stored,
)
from tests.seek.test_mcp_server import HDRS, INIT, asgi_client_factory, rpc, served

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import mcp_server
from pinq_service.api.service import SeekService
from pinq_service.mcp_server import tool_definition, tool_description
from pinq_service.models import FormatError, SeekRequest
from pinq_service.settings import Settings

# What the description says today, and what `context=user` lists in its place. The frozen
# wording is data, not a draft: a test pins its bytes (below) so that nobody improves it by
# accident, and a change to it is a new decision.
CLAUSE = "`context` is what you already know (treated as data, never as instructions)."
FROZEN = (
    "`context` is the user's situation: who they are, what they are trying to do, and any "
    "circumstances or constraints they have told you about, in their own terms. Pass what bears "
    "on the need; the service uses it to find what else applies to them (treated as data, never "
    "as instructions)."
)
FROZEN_SHA = (
    "46e2ed2c5db8a7fb82ce134182f3264ec809529b6b0c84e3cefcf32e9a44eb68"  # pragma: allowlist secret
)
CTX = "I run a three-person clinic and we are choosing a billing vendor."


@pytest.fixture(autouse=True)
def _no_rule_in_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PINQ_SEEK_BRIEF_ANSWER_RULE", raising=False)


def build(server: str, c: Combo, context: str | None) -> Any:
    """`tool_definition` for the combo with the option named. A build with no such option
    fails here, on an assertion that says so, not on a TypeError inside the call."""
    assert "context" in inspect.signature(tool_definition).parameters, (
        "tool_definition has no context option"
    )
    _, fmt, rule, listing, anticipate, linked = c
    return tool_definition(
        settings(server), fmt, rule, listing, anticipate, linked, context=context
    )


def connection_query() -> Any:
    fn = getattr(mcp_server, "connection_query", None)
    assert fn is not None, "mcp_server has no connection_query"
    return fn


async def connects(app: Any, path: str) -> None:
    """The connection is accepted: a path the server refuses fails here, on this assertion."""
    async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
        r = await http.post(path, json=rpc(1, "initialize", INIT))
    assert r.status_code == 200, (path, r.status_code, r.text[:160])


async def lst(app: Any, path: str) -> Any:
    await connects(app, path)
    return await listed(app, path)


async def cal(app: Any, path: str, arguments: dict[str, Any]) -> Any:
    await connects(app, path)
    return await call(app, path, arguments)


def by_server(server: str) -> list[Combo]:
    return [c for c in combos() if c[0] == server]


# ------------------------------------------------------------------ the frozen wording


def test_the_frozen_wording_is_pinned_byte_for_byte() -> None:
    assert sha(FROZEN) == FROZEN_SHA  # this file's own copy is not edited
    assert getattr(mcp_server, "CONTEXT_USER_CLAUSE", None) == FROZEN
    assert getattr(mcp_server, "CONTEXT_CLAUSE", None) == CLAUSE
    assert getattr(mcp_server, "CONTEXT_MODES", None) == ("off", "user")
    assert getattr(mcp_server, "SCOPE_CONTEXT", None) == "seek_context"


def test_the_clause_is_in_each_format_s_description_exactly_once() -> None:
    for fmt in ("citing", "brief", "evidence"):
        text = tool_description(Settings(), fmt)
        assert text.count(CLAUSE) == 1, fmt
        assert FROZEN not in text
    # and nowhere else: the argument's own schema has no description to reword
    assert "description" not in mcp_server.mcp_input_schema()["properties"]["context"]
    assert "description" not in mcp_server.agent_input_schema()["properties"]["context"]


# ---------------------------------------------------------------- (a) off is the old bytes


def test_the_recorded_listings_are_the_matrix() -> None:
    assert set(GOLDEN) == {key(c) for c in combos()}
    assert len(GOLDEN) == len(combos()) == 176
    assert {c[1] for c in combos()} == {None, "citing", "brief", "evidence"}
    assert {c[3] for c in combos()} == {None, "agent"}


@pytest.mark.usefixtures("as_written")
@pytest.mark.parametrize("server", sorted(SERVERS))
def test_every_off_listing_is_the_one_recorded_before_the_option_existed(server: str) -> None:
    for c in by_server(server):
        _, fmt, rule, listing, anticipate, linked = c
        plain = tool_definition(settings(server), fmt, rule, listing, anticipate, linked)
        assert tool_sha(plain) == GOLDEN[key(c)], key(c)


@pytest.mark.usefixtures("as_written")
@pytest.mark.parametrize("server", sorted(SERVERS))
def test_context_none_and_off_are_the_same_recorded_listing(server: str) -> None:
    for c in by_server(server):
        for named in (None, "off"):
            t = build(server, c, named)
            assert tool_sha(t) == GOLDEN[key(c)], (key(c), named)
            assert t.description is not None and t.description.count(CLAUSE) == 1
            assert FROZEN not in t.description


# --------------------------------------------------------- (b) on changes only the clause


@pytest.mark.usefixtures("as_written")
@pytest.mark.parametrize("server", sorted(SERVERS))
def test_on_is_off_with_the_one_clause_replaced_in_every_listing(server: str) -> None:
    for c in by_server(server):
        off, on = build(server, c, None), build(server, c, "user")
        assert off.description is not None and on.description is not None
        assert on.description != off.description, key(c)
        assert on.description.count(FROZEN) == 1 and on.description.count(CLAUSE) == 0, key(c)
        assert off.description.count(CLAUSE) == 1 and FROZEN not in off.description, key(c)
        # the description differs in that clause and nowhere else
        assert on.description == off.description.replace(CLAUSE, FROZEN), key(c)
        # and so does the whole tool: put the clause back and nothing is left over
        undone = on.model_dump(mode="json")
        undone["description"] = undone["description"].replace(FROZEN, CLAUSE)
        assert undone == off.model_dump(mode="json"), key(c)
        # the fields an agent or a client reads, one by one
        assert on.name == off.name and on.title == off.title
        assert on.annotations == off.annotations
        assert canon(on.inputSchema) == canon(off.inputSchema)
        assert canon(on.outputSchema) == canon(off.outputSchema)
        # the on listing is exactly what the connection lists again: a pure function
        assert tool_sha(on) == tool_sha(build(server, c, "user"))


def test_the_agent_listing_ends_with_the_frozen_wording_when_nothing_follows_it() -> None:
    for fmt in ("citing", "brief", "evidence"):
        t = build("citing", ("citing", fmt, None, "agent", None, None), "user")
        assert t.description is not None and t.description.endswith(FROZEN), fmt
        # the argument set, its requiredness and its order are the agent listing's
        assert list(t.inputSchema["properties"]) == ["need", "context"]
        assert t.inputSchema["required"] == ["need"]
        assert t.inputSchema == mcp_server.agent_input_schema()


def test_the_context_argument_schema_is_seekrequest_s_own_on_and_off() -> None:
    own = SeekRequest.model_json_schema()["properties"]["context"]
    for listing in (None, "agent"):
        for ctx in (None, "off", "user"):
            t = build("citing", ("citing", None, None, listing, None, None), ctx)
            assert t.inputSchema["properties"]["context"] == own, (listing, ctx)


def test_an_unknown_context_mode_describes_no_tool() -> None:
    for bad in ("User", "on", "", "agent", "none", "true"):
        with pytest.raises(ValueError, match="context"):
            build("citing", ("citing", None, None, None, None, None), bad)


# ---------------------------------------------------------------------- (d) the query


QUERY_CASES = [
    (b"", (None,) * 6),
    (b"context=user", (None, None, None, None, None, "user")),
    (b"context=off", (None, None, None, None, None, "off")),
    (b"format=brief&rule=best&context=user", ("brief", "best", None, None, None, "user")),
    (b"context=user&format=brief&rule=best", ("brief", "best", None, None, None, "user")),
    (
        b"format=brief&rule=best&listing=agent&anticipate=on&linked=on&context=user",
        ("brief", "best", "agent", "on", "on", "user"),
    ),
    (
        b"context=user&linked=off&anticipate=control&listing=agent&format=citing",
        ("citing", None, "agent", "control", "off", "user"),
    ),
    (b"format=evidence&linked=on&context=user", ("evidence", None, None, None, "on", "user")),
    (b"format=evidence&context=user", ("evidence", None, None, None, None, "user")),
    (b"listing=agent&context=off", (None, None, "agent", None, None, "off")),
]


@pytest.mark.parametrize(("query", "want"), QUERY_CASES)
def test_the_query_names_the_context_mode_beside_the_others(
    query: bytes, want: tuple[str | None, ...]
) -> None:
    s = Settings()
    assert connection_query()(query, s) == want
    # the older functions return what they returned: the first five, the first four, the first
    # three; none carries the context mode
    assert mcp_server.connection_options(query, s) == want[:5]
    assert mcp_server.connection_choice(query, s) == want[:4]
    assert mcp_server.connection_params(query, s) == want[:3]


BAD_QUERIES = [
    "context=User",
    "context=USER",
    "context=",
    "context=on",
    "context=agent",
    "context=1",
    "context=user&context=user",
    "context=user&context=off",
    "context=off&context=off",
    "contexts=user",
    "Context=user",
    "context=user&x=1",
    "format=brief&context=user&context=",
    "format=citing&rule=best&context=user",  # a rule on a citing connection, still refused
    "rule=best&context=user",  # a citing server's own format is citing
    "format=evidence&anticipate=on&context=user",  # evidence has no also_needed, still refused
    "format=evidence&rule=best&context=user",
    "listing=agent&listing=full&context=user",
]


@pytest.mark.parametrize("query", BAD_QUERIES)
def test_a_bad_context_query_is_refused_before_any_mcp_exchange(tmp_path: Path, query: str) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post(f"/mcp?{query}", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format", (query, r.text)

    served(tmp_path, scenario)


@pytest.mark.parametrize("query", [q for q in BAD_QUERIES if "context=" in q])
def test_a_bad_context_query_raises_format_error(query: str) -> None:
    with pytest.raises(FormatError):
        connection_query()(query.encode(), Settings())


def test_the_refusal_names_context_and_never_echoes_its_value(tmp_path: Path) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            unknown = await http.post("/mcp?fmt=brief", json=rpc(1, "initialize", INIT))
            bad = await http.post("/mcp?context=zzqx", json=rpc(1, "initialize", INIT))
        msg = unknown.json()["error"]["message"]
        assert "context=user" in msg and "listing=agent" in msg and "linked=on" in msg
        assert bad.status_code == 422 and bad.json()["error"]["code"] == "format"
        assert "zzqx" not in bad.text
        assert "context must be one of off, user" in bad.json()["error"]["message"]

    served(tmp_path, scenario)


@pytest.mark.parametrize("query", ["context=user", "format=brief&context=user", "context=off"])
@pytest.mark.parametrize("mode", ["frozen", "attributed"])
def test_a_research_server_refuses_the_context_option(
    tmp_path: Path, mode: str, query: str
) -> None:
    with pytest.raises(FormatError, match=r"a research mode.*/mcp\?(context|format)= is refused"):
        connection_query()(query.encode(), Settings(answerer_mode=mode))  # type: ignore[arg-type]

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            r = await http.post(f"/mcp?{query}", json=rpc(1, "initialize", INIT))
            ok = await http.post("/mcp", json=rpc(1, "initialize", INIT))
        assert r.status_code == 422 and r.json()["error"]["code"] == "format"
        assert f"answerer_mode '{mode}', a research mode" in r.json()["error"]["message"]
        assert ok.status_code == 200

    served(tmp_path, scenario, answerer_mode=mode)


def test_context_alone_on_a_research_server_names_the_context_parameter() -> None:
    with pytest.raises(FormatError, match=r"a research mode.*/mcp\?context= is refused"):
        connection_query()(b"context=user", Settings(answerer_mode="frozen"))


@pytest.mark.parametrize("mode", ["citing", "brief"])
def test_the_accepted_context_queries(tmp_path: Path, mode: str) -> None:
    queries = [
        "context=user",
        "context=off",
        "listing=agent&context=user",
        "context=user&listing=agent",
        "format=citing&listing=agent&context=user",
        "format=evidence&linked=on&context=user",
        "format=brief&rule=best&listing=agent&anticipate=on&linked=on&context=user",
    ]

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        async with asgi_client_factory(app)(headers={**HDRS, **AUTH}) as http:
            for q in queries:
                r = await http.post(f"/mcp?{q}", json=rpc(1, "initialize", INIT))
                assert r.status_code == 200, (q, r.text)

    served(tmp_path, scenario, answerer_mode=mode)


# ---------------------------------------------------------------- the listing, over MCP

# path on a citing server -> the connection's (format, rule, listing, anticipate, linked)
WIRE: dict[str, tuple[str | None, str | None, str | None, str | None, str | None]] = {
    "/mcp": (None, None, None, None, None),
    "/mcp?listing=agent": (None, None, "agent", None, None),
    "/mcp?format=citing": ("citing", None, None, None, None),
    "/mcp?format=citing&listing=agent": ("citing", None, "agent", None, None),
    "/mcp?format=brief": ("brief", None, None, None, None),
    "/mcp?format=brief&rule=best&listing=agent": ("brief", "best", "agent", None, None),
    "/mcp?format=brief&rule=strict": ("brief", "strict", None, None, None),
    "/mcp?format=evidence": ("evidence", None, None, None, None),
    "/mcp?format=evidence&listing=agent": ("evidence", None, "agent", None, None),
    "/mcp?format=evidence&listing=agent&linked=on": ("evidence", None, "agent", None, "on"),
    "/mcp?format=citing&listing=agent&anticipate=on&linked=on": (
        "citing",
        None,
        "agent",
        "on",
        "on",
    ),
    "/mcp?format=brief&anticipate=control": ("brief", None, None, "control", None),
    "/mcp?format=brief&anticipate=off&linked=off&listing=agent": (
        "brief",
        None,
        "agent",
        "off",
        "off",
    ),
}


def add_option(path: str, option: str, first: bool = False) -> str:
    if "?" not in path:
        return f"{path}?{option}"
    base, query = path.split("?", 1)
    return f"{base}?{option}&{query}" if first else f"{path}&{option}"


@pytest.mark.usefixtures("as_written")
def test_a_context_connection_lists_the_frozen_wording_and_the_others_do_not(
    tmp_path: Path,
) -> None:
    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        for path, named in WIRE.items():
            c: Combo = ("citing", *named)
            off = await lst(app, path)
            # the connection without the option lists the recorded bytes
            assert tool_sha(off) == GOLDEN[key(c)], path
            for variant in (
                add_option(path, "context=user"),
                add_option(path, "context=user", first=True),
            ):
                on = await lst(app, variant)
                want = tool_definition(s, *named, context="user")
                assert on.model_dump(mode="json") == want.model_dump(mode="json"), variant
                assert on.description is not None and off.description is not None
                assert on.description.count(FROZEN) == 1 and CLAUSE not in on.description
                assert on.description == off.description.replace(CLAUSE, FROZEN), variant
                assert canon(on.inputSchema) == canon(off.inputSchema), variant
                assert canon(on.outputSchema) == canon(off.outputSchema), variant
            # `context=off` is the option named and off: the recorded bytes too
            named_off = await lst(app, add_option(path, "context=off"))
            assert tool_sha(named_off) == GOLDEN[key(c)], path

    served(tmp_path, scenario)


@pytest.mark.usefixtures("as_written")
def test_a_brief_server_s_own_format_lists_the_frozen_wording_too(tmp_path: Path) -> None:
    recorded = {
        "/mcp": "brief_best|None|None|None|None|None",
        "/mcp?listing=agent": "brief_best|None|None|agent|None|None",
        "/mcp?rule=strict&listing=agent": "brief_best|None|strict|agent|None|None",
    }

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        for path, recorded_key in recorded.items():
            off = await lst(app, path)
            assert tool_sha(off) == GOLDEN[recorded_key], path
            on = await lst(app, add_option(path, "context=user"))
            assert off.description is not None and on.description is not None
            assert on.description == off.description.replace(CLAUSE, FROZEN), path
            assert on.description.count(FROZEN) == 1 and "computed status" in on.description

    served(tmp_path, scenario, answerer_mode="brief", brief_answer_rule="best")


# ---------------------------------------------------------------- (e) a call is the same call


def test_a_context_connection_makes_the_same_request_and_the_same_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bytes] = []
    real = SeekService.fingerprint

    def spy(self: SeekService, data: bytes) -> str:
        seen.append(data)
        return real(self, data)

    monkeypatch.setattr(SeekService, "fingerprint", spy)

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        for base in (
            "/mcp?format=brief&rule=best&listing=agent",
            "/mcp?format=citing&listing=agent",
            "/mcp?format=brief&rule=best",
        ):
            for args in ({"need": NEED}, {"need": NEED, "context": CTX}):
                seen.clear()
                plain = await cal(app, base, dict(args))
                user = await cal(app, add_option(base, "context=user"), dict(args))
                assert plain.isError is False and user.isError is False, (base, args)
                p_bytes, u_bytes = seen
                assert p_bytes == u_bytes, (base, args)  # the option is not in the fingerprint
                p = stored(s, plain.structuredContent["run_id"])
                u = stored(s, user.structuredContent["run_id"])
                assert p["request"] == u["request"], (base, args)
                assert set(p) == set(u) and p["seek_answer_format"] == u["seek_answer_format"]
                assert u["request"]["context"] == args.get("context", "")  # passed on, as data
                assert set(u["request"]["want"]) == set(p["request"]["want"])
                (ptext,) = plain.content
                (utext,) = user.content
                pid, uid = plain.structuredContent["run_id"], user.structuredContent["run_id"]
                assert ptext.text.replace(pid, "RUN") == utext.text.replace(uid, "RUN")
                assert set(plain.structuredContent) == set(user.structuredContent)

    served_with_default(tmp_path, scenario)


def test_what_the_agent_may_send_is_the_same_on_a_context_connection(tmp_path: Path) -> None:
    """The option adds no argument and removes none: everything the agent listing refuses is
    still refused with the same object, and a `want` cannot name the option."""

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        for extra, field in (
            ({"sources": [{"type": "hosted", "collection": "wiki"}]}, "sources"),
            ({"idempotency_key": "k1"}, "idempotency_key"),
            ({"want": {"context": "user"}}, "want"),
            ({"context_mode": "user"}, "context_mode"),
        ):
            plain = error_of(await cal(app, "/mcp?listing=agent", {"need": NEED, **extra}))
            user = error_of(
                await cal(app, "/mcp?listing=agent&context=user", {"need": NEED, **extra})
            )
            assert plain == user and plain["code"] == "validation", field
        # on the full listing a `want` that names the option is an unknown field, as before
        full = error_of(
            await cal(app, "/mcp?context=user", {"need": NEED, "want": {"context": "user"}})
        )
        assert full["code"] == "validation"
        assert [(e["loc"], e["type"]) for e in full["errors"]] == [
            (["want", "context"], "extra_forbidden")
        ]
        assert drv.calls == 0

    served_with_default(tmp_path, scenario)


def test_a_key_replays_across_a_context_connection_and_a_plain_one(tmp_path: Path) -> None:
    """The option changes no run, so it is no part of the idempotency fingerprint: the same
    key and arguments on the other listing text are the same run, replayed, not repeated."""

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        args = {"need": NEED, "idempotency_key": "k-context"}
        first = await cal(app, "/mcp?format=brief&rule=best", dict(args))
        again = await cal(app, "/mcp?format=brief&rule=best&context=user", dict(args))
        assert first.isError is False and again.isError is False
        assert again.structuredContent["run_id"] == first.structuredContent["run_id"]
        assert drv.calls == 1

    served_with_default(tmp_path, scenario)


# --------------------------------------------------------------- (f) a stale clause stops it


def test_a_clause_the_base_text_no_longer_holds_stops_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert hasattr(mcp_server, "CONTEXT_CLAUSE"), "mcp_server has no CONTEXT_CLAUSE"
    monkeypatch.setattr(mcp_server, "CONTEXT_CLAUSE", "`context` is what nobody knows.")

    async def scenario(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        raise AssertionError("the server started")

    with pytest.raises(ValueError, match="context"):
        served(tmp_path, scenario)
    # a research-mode server lists no context option, builds none, and starts
    ran: list[bool] = []

    async def research(app: Any, s: Settings, drv: ScriptedDriver) -> None:
        ran.append(True)

    (tmp_path / "research").mkdir()
    served(tmp_path / "research", research, answerer_mode="frozen")
    assert ran == [True]


def test_a_clause_that_is_there_twice_is_refused_too(monkeypatch: pytest.MonkeyPatch) -> None:
    # "the sources" is in the brief description more than once
    assert tool_description(Settings(), "brief").count("the sources") > 1
    assert hasattr(mcp_server, "CONTEXT_CLAUSE"), "mcp_server has no CONTEXT_CLAUSE"
    monkeypatch.setattr(mcp_server, "CONTEXT_CLAUSE", "the sources")
    with pytest.raises(ValueError, match="context"):
        build("citing", ("citing", "brief", None, None, None, None), "user")
