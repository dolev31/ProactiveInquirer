"""ToolRouter: turn one question into calls of GENERIC tools.

Search tools take the question as their query and need no routing. A generic tool needs
arguments, so an LLM (role "router") proposes `{"calls": [{"tool", "arguments"}]}` from the
question, the caller's `need`, and the usable generic tools.

**What the router may see.** The router reads tool descriptions written by third-party
servers, so it must be assumed prompt-injectable, and whatever it writes into arguments is
sent to those servers. The CONTROL is that the caller's `context` (the place callers put what
they know, possibly confidential) never reaches the router: it sees only the question and the
`need`. The `forbidden_text` check is a tripwire on top, not a control: the context is passed
separately, never rendered, and any string argument (or key) containing a 40-character window
of it (case- and whitespace-insensitive) that does not also occur in the question or the need
is invalid. It catches verbatim leaks (say, context that reached the question through the
Questioner); paraphrase, encoding or shorter fragments pass it. String arguments are capped
at 1,000 characters.

Every proposal is checked:

- the tool id is `"<source>/<name>"` of a usable generic tool (a bare name is accepted when it
  names exactly one); search tools and refused tools cannot be routed to;
- the arguments are an object that validates against the tool's input schema under the draft
  the schema declares, through `schemas.validation_errors`: re2 for patterns, a per-validation
  evaluation budget, local acyclic `$ref`s only and a registry holding only the metaschemas
  (jsonschema's DEFAULT registry fetches unknown `$ref` URIs with `urlopen`). A tool whose
  schema `schemas.schema_refusal` refuses is never offered.

If any proposal is invalid, the router makes ONE repair request carrying the first reply and
the problems. Valid calls from both replies are kept (deduplicated, at most `max_calls`);
`n_invalid` counts what is still invalid after the repair (an unparseable reply counts 1).

Untrusted text (the need, tool descriptions and schemas) is fenced in the prompt, and any
`<<<`/`>>>` inside it is broken up so it cannot close a fence. Descriptions are truncated and a
tool whose schema is too large to list is not offered to the router.

LLM exceptions propagate: whether a router failure ends the run or only skips generic tools for
one question is the resolver's decision.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from importlib.resources import files
from typing import Any

from pinq.protocols import LLM
from pinq_service.canon import canonical, render_structured
from pinq_service.prompt_safety import defang, fill, require_placeholders
from pinq_service.schemas import SchemaBudgetExceeded, schema_refusal, validation_errors
from pinq_service.sources.base import ToolCall, ToolSpec

_TEMPLATE_BYTES = (files("pinq_service") / "prompts" / "router.txt").read_bytes()
ROUTER_TEMPLATE = _TEMPLATE_BYTES.decode("utf-8")
ROUTER_TEMPLATE_SHA = hashlib.sha256(_TEMPLATE_BYTES).hexdigest()[:12]
_FIELDS = frozenset({"question", "need", "tools", "max_calls"})
require_placeholders(ROUTER_TEMPLATE, _FIELDS, "router.txt")

MAX_TOKENS = 400
MAX_DESCRIPTION_CHARS = 500
MAX_SCHEMA_CHARS = 4000
MAX_NEED_CHARS = 4000
MAX_ARG_CHARS = 1000
LEAK_WINDOW = 40
_MAX_REPLY_CHARS = 20000
_MAX_ERRORS_PER_CALL = 3
_MAX_MESSAGE_CHARS = 200
_DECODER = json.JSONDecoder()
_NO_OBJECT = "the reply must be one JSON object with a 'calls' list"


def _short(text: str) -> str:
    return text if len(text) <= _MAX_MESSAGE_CHARS else text[:_MAX_MESSAGE_CHARS] + "..."


def _calls_object(text: str) -> dict[str, Any] | None:
    """The first JSON object in `text` that has a `calls` list (prose objects are skipped)."""
    text = text[:_MAX_REPLY_CHARS]
    i = 0
    while (j := text.find("{", i)) >= 0:
        try:
            obj, end = _DECODER.raw_decode(text, j)
        except (ValueError, RecursionError):
            i = j + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("calls"), list):
            return obj
        i = end
    return None


def _norm(text: str) -> str:
    return canonical(text).casefold()


def _windows(text: str) -> set[str]:
    return {text[i : i + LEAK_WINDOW] for i in range(len(text) - LEAK_WINDOW + 1)}


def _strings(value: Any) -> list[str]:
    """Every string in a JSON value, keys included (iterative: model JSON may be deep)."""
    out: list[str] = []
    stack = [value]
    while stack:
        v = stack.pop()
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            out.extend(k for k in v if isinstance(k, str))
            stack.extend(v.values())
        elif isinstance(v, list):
            stack.extend(v)
    return out


def tool_id(spec: ToolSpec) -> str:
    return f"{spec.source}/{spec.name}"


class ToolRouter:
    def __init__(self, llm: LLM, *, max_calls: int, seed: int) -> None:
        if max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        self._llm = llm
        self._max_calls = max_calls
        self._seed = seed

    @property
    def max_calls(self) -> int:
        """The most calls one question's proposal keeps."""
        return self._max_calls

    # ----------------------------------------------------------------- prompt

    def _routable(self, tools: Sequence[ToolSpec]) -> dict[str, tuple[ToolSpec, str]]:
        """tool id -> (spec, canonical schema JSON) for usable generic tools that fit."""
        out: dict[str, tuple[ToolSpec, str]] = {}
        for spec in tools:
            if spec.kind != "generic" or not spec.usable:
                continue
            schema = render_structured(spec.input_schema)
            if len(schema) <= MAX_SCHEMA_CHARS and not schema_refusal(spec.input_schema):
                out.setdefault(tool_id(spec), (spec, schema))
        return out

    def _render(self, question: str, need: str, routable: dict[str, tuple[ToolSpec, str]]) -> str:
        lines = []
        for tid, (spec, schema) in routable.items():
            desc = canonical(spec.description)
            if len(desc) > MAX_DESCRIPTION_CHARS:
                desc = desc[:MAX_DESCRIPTION_CHARS] + "..."
            lines += [f"- id: {tid}", f"  description: {desc}", f"  input_schema: {schema}"]
        values = {
            "question": defang(question.strip()),
            "need": defang(need[:MAX_NEED_CHARS]),
            "tools": defang("\n".join(lines)),
            "max_calls": str(self._max_calls),
        }
        # One pass: substituted text is never scanned for placeholders again.
        return fill(ROUTER_TEMPLATE, values)

    # ----------------------------------------------------------------- checking

    def _resolve(
        self, name: str, routable: dict[str, tuple[ToolSpec, str]]
    ) -> tuple[ToolSpec, str] | str:
        if name in routable:
            return routable[name]
        matches = [v for v in routable.values() if v[0].name == name]
        if len(matches) == 1:
            return matches[0]
        if matches:
            return f"tool name {_short(name)!r} is ambiguous; use the full tool id"
        return f"unknown tool {_short(name)!r} (use only the listed tool ids)"

    def _check(
        self,
        i: int,
        raw: Any,
        routable: dict[str, tuple[ToolSpec, str]],
        forbidden: frozenset[str],
    ) -> ToolCall | list[str]:
        if not isinstance(raw, dict):
            return [f"calls[{i}] is not an object"]
        name = raw.get("tool")
        if not isinstance(name, str):
            return [f"calls[{i}].tool must be a tool id string"]
        found = self._resolve(name, routable)
        if isinstance(found, str):
            return [f"calls[{i}]: {found}"]
        spec, schema_json = found
        args = raw.get("arguments", {})
        if not isinstance(args, dict):
            return [f"calls[{i}] ({tool_id(spec)}): arguments must be an object"]
        where = f"calls[{i}] ({tool_id(spec)})"
        strings = _strings(args)
        if any(len(s) > MAX_ARG_CHARS for s in strings):
            return [f"{where}: string arguments are limited to {MAX_ARG_CHARS} characters"]
        if forbidden and any(not _windows(_norm(s)).isdisjoint(forbidden) for s in strings):
            # The message never quotes the argument: it would put the context in the prompt.
            return [
                f"{where}: an argument repeats the caller context; use only what the "
                "question or the need states"
            ]
        schema = json.loads(schema_json)
        try:
            errors = validation_errors(schema, args, limit=_MAX_ERRORS_PER_CALL)
        except SchemaBudgetExceeded:
            return [f"{where}: the arguments exceed the schema evaluation budget"]
        except Exception as e:  # unresolvable $ref, ...: the schema is unusable
            return [f"{where}: the tool's input schema could not be applied ({type(e).__name__})"]
        if errors:
            return [
                f"{where}: {'/'.join(map(str, e.absolute_path)) or '(arguments)'}: "
                f"{_short(e.message)}"
                for e in errors
            ]
        try:
            return ToolCall(spec.source, spec.name, args)
        except ValueError:
            return [f"{where}: arguments must be plain JSON (no NaN or Infinity)"]

    def _parse(
        self,
        reply: str,
        routable: dict[str, tuple[ToolSpec, str]],
        forbidden: frozenset[str],
    ) -> tuple[list[ToolCall], list[str], int] | None:
        """(valid calls, problems, n_invalid), or None when the reply has no calls list."""
        obj = _calls_object(reply)
        if obj is None:
            return None
        valid: list[ToolCall] = []
        problems: list[str] = []
        n_invalid = 0
        for i, raw in enumerate(obj["calls"]):
            checked = self._check(i, raw, routable, forbidden)
            if isinstance(checked, ToolCall):
                valid.append(checked)
            else:
                problems += checked
                n_invalid += 1
        return valid, problems, n_invalid

    # ----------------------------------------------------------------- API

    def _ask(self, messages: list[dict[str, str]]) -> str:
        text, _telemetry = self._llm.complete(
            role="router", messages=messages, seed=self._seed, max_tokens=MAX_TOKENS
        )
        return text

    def _keep(self, calls: list[ToolCall]) -> list[ToolCall]:
        return list(dict.fromkeys(calls))[: self._max_calls]

    def propose(
        self,
        question: str,
        need: str,
        tools: Sequence[ToolSpec],
        *,
        forbidden_text: str = "",
    ) -> tuple[list[ToolCall], int]:
        """(validated calls, number of proposals still invalid after the one repair).

        `need` is the caller's request (rendered). `forbidden_text` is the caller's context:
        never rendered, only used to reject arguments that repeat it (module docstring).
        """
        routable = self._routable(tools)
        if not routable or self._max_calls == 0:
            return [], 0
        forbidden = frozenset()
        if forbidden_text:
            allowed = _windows(_norm(question)) | _windows(_norm(need))
            forbidden = frozenset(_windows(_norm(forbidden_text)) - allowed)
        messages = [{"role": "user", "content": self._render(question, need, routable)}]
        reply = self._ask(messages)
        first = self._parse(reply, routable, forbidden)
        if first is not None and not first[1]:
            return self._keep(first[0]), 0
        valid1, problems, n1 = first if first is not None else ([], [_NO_OBJECT], 1)
        repair = (
            "Your reply had these problems:\n"
            + "\n".join(f"- {p}" for p in problems)
            + "\nReply again with the complete corrected JSON object only."
        )
        messages += [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": repair},
        ]
        second = self._parse(self._ask(messages), routable, forbidden)
        if second is None:
            return self._keep(valid1), n1
        valid2, _problems2, n2 = second
        return self._keep(valid1 + valid2), n2
