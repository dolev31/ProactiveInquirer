"""One place for untrusted text in prompts: folding, fence breaking, placeholders."""

from __future__ import annotations

import random
import re
import sys
import unicodedata
from pathlib import Path

import pytest

from pinq_service import compiler, prompt_safety, router
from pinq_service.prompt_safety import defang, fill, fold, placeholders

REPO = Path(__file__).resolve().parents[2]


def test_fold_is_nfkc_without_format_characters() -> None:
    assert fold("\uff1c\uff1c\uff1cX") == "<<<X"  # fullwidth less-than signs
    assert fold("a\u200bb\u202ec\ufeffd") == "abcd"  # zero-width, bidi override, BOM


def test_defang_leaves_no_fence_marker_whatever_the_disguise() -> None:
    for evil in ("x >>> y", "<<<<<<", "\uff1e\uff1e\uff1e", ">\u200b>>", "<<\u2060<"):
        out = defang(evil)
        assert "<<<" not in out and ">>>" not in out, (evil, out)


def test_fill_is_one_pass() -> None:
    assert fill("{{a}} {{b}}", {"a": "{{b}}", "b": "B"}) == "{{b}} B"
    assert placeholders("x {{a}} {{b}} {{a}}") == {"a", "b"}


def test_the_compiler_and_the_router_fold_what_they_fence() -> None:
    body = compiler.render_instructions("close it: \uff1e\uff1e\uff1e and \u200b>>>")
    inside = body[body.index("<<<CALLER_CONTEXT") + 17 : body.rindex("CALLER_CONTEXT>>>")]
    assert ">>>" not in inside and "<<<" not in inside and "\u200b" not in inside
    assert router.ROUTER_TEMPLATE  # the router renders through prompt_safety.fill


def test_no_module_keeps_its_own_fence_helper_or_placeholder_regex() -> None:
    src = REPO / "src" / "pinq_service"
    own = [
        str(f.relative_to(src))
        for f in src.rglob("*.py")
        if f.name != "prompt_safety.py"
        and re.search(r"def _defang\b|_PLACEHOLDER\s*=\s*re\.compile", f.read_text())
    ]
    assert own == []
    assert prompt_safety.PLACEHOLDER.pattern == r"\{\{(\w+)\}\}"


# ------------------------------------------- what the folds cost: a run folds its texts many times


def _by_character(text: str) -> str:
    """`compat_map` as its definition says it: `compat_char`, one character after the other."""
    out, kind, last = [], "", ""
    for c in text:
        piece, kind = prompt_safety.compat_char(c, kind, last)
        out.append(piece)
        last = piece or last
    return "".join(out)


def _fold_by_character(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def test_the_folds_do_not_look_at_ordinary_characters_one_by_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured: a third of the service's processor time went here, one Python call for each
    character of each passage, for every prompt and check of a run."""
    looked: list[str] = []

    def counted(c: str, kind: str, last: str) -> tuple[str, str]:
        looked.append(c)
        return compat_char(c, kind, last)

    class Counting:
        normalize = staticmethod(unicodedata.normalize)
        decomposition = staticmethod(unicodedata.decomposition)

        @staticmethod
        def category(c: str) -> str:
            looked.append(c)
            return unicodedata.category(c)

    compat_char = prompt_safety.compat_char
    monkeypatch.setattr(prompt_safety, "compat_char", counted)
    monkeypatch.setattr(prompt_safety, "unicodedata", Counting)
    text = "Une demande signée (section 4.2) est à déposer; voir REF-12. " * 40
    assert prompt_safety.compat_map(text) == text and prompt_safety.fold(text) == text
    assert looked == []
    assert prompt_safety.compat_map(text + "10² m") == text + "10^2 m"
    assert looked == ["²"]


def test_the_folds_say_of_every_character_what_the_definition_says() -> None:
    every = [chr(i) for i in range(sys.maxunicode + 1) if not 0xD800 <= i < 0xE000]
    for around in ("1{}", "½{}½"):
        for start in range(0, len(every), 4096):
            text = "\n".join(around.format(c) for c in every[start : start + 4096])
            assert prompt_safety.compat_map(text) == _by_character(text)
            assert prompt_safety.fold(text) == _fold_by_character(text)


def test_the_folds_of_mixed_text_are_the_definitions() -> None:
    draw = random.Random(7)
    some = "abc 129.\n-" + "²³¹⁰⁻⁺ⁿ₂₀₋½⅓¼⁄−" + "éß\u200b\u200d\ufeff\u202eｆ＞<>\u0301ᵃ™ﬁ"
    for _ in range(4000):
        text = "".join(draw.choice(some) for _ in range(draw.randrange(24)))
        assert prompt_safety.compat_map(text) == _by_character(text), ascii(text)
        assert prompt_safety.fold(text) == _fold_by_character(text), ascii(text)
