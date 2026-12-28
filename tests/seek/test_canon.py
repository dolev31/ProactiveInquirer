"""canon: one spelling per identity, and loud failure for anything that has no JSON spelling."""

from __future__ import annotations

import pytest

from pinq_service.canon import freeze, render_structured
from pinq_service.sources.base import ToolCall


def _nest(depth: int) -> object:
    obj: object = "leaf"
    for _ in range(depth):
        obj = {"k": [obj]}
    return obj


@pytest.mark.parametrize("fn", [freeze, render_structured])
def test_non_string_keys_are_rejected(fn) -> None:
    # json.dumps would spell {1: "a"} as {"1": "a"}: two different values, one identity.
    with pytest.raises(ValueError, match="key"):
        fn({1: "a"})
    with pytest.raises(ValueError, match="key"):
        fn({"ok": [{(1, 2): "a"}]})


def test_int_and_str_keys_cannot_collide_in_a_tool_call() -> None:
    with pytest.raises(ValueError):
        ToolCall(source="s", tool="t", arguments={1: "a"})  # type: ignore[dict-item]
    assert ToolCall(source="s", tool="t", arguments={"1": "a"}).key[2] == '{"1":"a"}'


@pytest.mark.parametrize("value", [{1, 2}, frozenset({"a"})])
def test_freeze_rejects_sets(value) -> None:
    with pytest.raises(ValueError, match="set"):
        freeze({"x": value})


@pytest.mark.parametrize("fn", [freeze, render_structured])
def test_deep_nesting_is_a_value_error_not_a_recursion_error(fn) -> None:
    with pytest.raises(ValueError, match="deep"):
        fn(_nest(5000))
    fn(_nest(30))  # 61 container levels: fine


def test_the_depth_limit_is_64_containers() -> None:
    ok: object = "leaf"
    for _ in range(64):
        ok = [ok]
    freeze(ok) and render_structured(ok)
    with pytest.raises(ValueError):
        freeze([ok])
    with pytest.raises(ValueError):
        render_structured([ok])
