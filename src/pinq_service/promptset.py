"""The prompt set the service renders, checked at boot (`serve` and the app lifespan).

The research prompt loader (`pinq.promptlib`) lets `PI_PROMPT_OVERLAY` replace any template
with a file from another directory: how a prompt candidate is evaluated in research. In the
service that would silently change what the trained Questioner sees, so:

- every variable that makes promptlib swap templates (`OVERLAY_VARS`) must be unset;
- the templates the trained components actually render (`prompt_hashes_of`, which loads them
  through promptlib exactly as a request does) must hash to the files shipped in
  `pinq/prompts/`: a mismatch is refused even when the variable is hidden from this check;
- the hashes, with the service's own templates (instructions, router, citing answerer;
  package data only), are returned for the start-up log.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Mapping
from typing import Any

from pinq import promptlib
from pinq.budget import BudgetLedger
from pinq_expt.components import UNIT_CHARS, prompt_hashes_of
from pinq_service import answerer, attribution, compiler, router
from pinq_service.settings import SettingsError

OVERLAY_VARS = (promptlib.OVERLAY_ENV,)


class PromptSetError(SettingsError):
    """The service would render templates other than the shipped ones."""


class _NoLLM:
    """Components are built, never called: no model is reached by this check."""

    def complete(self, **kw: Any) -> Any:  # pragma: no cover - never called
        raise RuntimeError("the prompt-set check makes no model call")


def shipped_sha(name: str) -> str:
    """The hash promptlib.sha would give the shipped file, read the way promptlib reads it."""
    text = (promptlib.PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_prompt_set(
    env: Mapping[str, str] | None = None, *, answer_template: str = answerer.DEFAULT_TEMPLATE
) -> dict[str, str]:
    """name -> sha256 of every template a request renders; PromptSetError otherwise. The
    citing answerer's entry is the SELECTED template's (`Settings.answer_template`), keyed
    `answer_citing:<name>` so the start-up log names it."""
    if answer_template not in answerer.TEMPLATES:
        raise PromptSetError(f"unknown citing template {answer_template!r}")
    from pinq_service.driver import trained_components  # driver imports the world

    env = os.environ if env is None else env
    set_vars = [v for v in OVERLAY_VARS if env.get(v)]
    if set_vars:
        raise PromptSetError(
            f"{', '.join(set_vars)} is set: the service renders the shipped prompts only "
            "(the trained Questioner was measured on them); unset it"
        )
    ledger = BudgetLedger(cap=1)
    comps = trained_components(_NoLLM(), ledger, UNIT_CHARS)
    rendered = dict(prompt_hashes_of(comps.inquirer, comps.drafter, comps.answerer))
    changed = sorted(n for n, sha in rendered.items() if sha != shipped_sha(n))
    if changed:
        raise PromptSetError(
            f"the template(s) {', '.join(changed)} differ from the shipped files: something "
            "swaps prompts in this environment"
        )
    rendered.update(
        {
            "seek_instructions": compiler.TEMPLATE_SHA,
            "seek_router": hashlib.sha256(router.ROUTER_TEMPLATE.encode()).hexdigest(),
            f"answer_citing:{answer_template}": answerer.TEMPLATES[answer_template].sha,
            "seek_attribute": attribution.TEMPLATE_SHA,
        }
    )
    return dict(sorted(rendered.items()))
