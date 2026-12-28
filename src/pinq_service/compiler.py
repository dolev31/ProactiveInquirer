"""RequestCompiler: a SeekRequest becomes the TaskView the research loop runs on.

- `question` = `need`, stripped;
- `instructions` = `GENERIC_INSTRUCTIONS` (`prompts/instructions_generic.txt`) when the
  request carries no context (whitespace only counts as none). The paper's QA suites each
  rendered a fixed suite instruction in this slot (musique: "Answer the question using a
  closed pool of 20 paragraphs. ..."), so the trained Questioner has always seen one; the
  generic one says the same thing without naming a pool. With context, it is followed by
  `prompts/instructions.txt`: the context fenced between `<<<CALLER_CONTEXT` /
  `CALLER_CONTEXT>>>` as data, folded and with fence markers broken up
  (`prompt_safety.defang`) so it cannot close its fence, cut at `MAX_CONTEXT_CHARS` with "[truncated]". The answer style and word cap are
  NOT here: they are the answerer's (`answerer.CitingAnswerer`; the frozen answerer reads
  `word_cap`);
- `word_cap` = `want.max_words`; `suite_id` = "seek"; `task_id` = the run id; `corpus_id`
  and `corpus_hash` name the run's source set (the Resolver's).

The instructions reach the Questioner, Drafter and frozen Answerer prompts, so they never
carry a limit (deadline, ceilings, cost): the Questioner is budget-blind. `TEMPLATE_VERSION`
names the rule and the template and is recorded with every run; change either only together
with a new version.

The view is built through `pinq.view.make_view`, the research loop's only constructor.
"""

from __future__ import annotations

import hashlib
from importlib.resources import files

from pinq.types import TaskView
from pinq.view import make_view
from pinq_service.models import SeekRequest
from pinq_service.prompt_safety import defang, fill, require_placeholders
from pinq_service.settings import Settings

TEMPLATE_VERSION = "seek-instr-v4"  # v4: the context is folded (prompt_safety) before fencing
_TEMPLATE_BYTES = (files("pinq_service") / "prompts" / "instructions.txt").read_bytes()
_GENERIC_BYTES = (files("pinq_service") / "prompts" / "instructions_generic.txt").read_bytes()
TEMPLATE = _TEMPLATE_BYTES.decode("utf-8")
GENERIC_INSTRUCTIONS = _GENERIC_BYTES.decode("utf-8").strip()
# Both files render into the instructions: the hash covers both.
TEMPLATE_SHA = hashlib.sha256(_GENERIC_BYTES + b"\0" + _TEMPLATE_BYTES).hexdigest()
SUITE_ID = "seek"
MAX_CONTEXT_CHARS = 16000
TRUNCATED = "[truncated]"
require_placeholders(TEMPLATE, frozenset({"context"}), "instructions.txt")


def render_instructions(context: str) -> str:
    """The instructions for `context`: the generic instructions, then (when there is
    context) the fenced context block."""
    context = context.strip()
    if not context:
        return GENERIC_INSTRUCTIONS
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + TRUNCATED
    # One pass: substituted text is never scanned for placeholders again.
    block = fill(TEMPLATE, {"context": defang(context)}).strip()
    return f"{GENERIC_INSTRUCTIONS}\n{block}"


def compile(
    req: SeekRequest, *, settings: Settings, run_id: str, corpus_id: str, corpus_hash: str
) -> tuple[TaskView, str]:
    """(view, template version). `settings` is accepted for future template parameters."""
    view = make_view(
        task_id=run_id,
        suite_id=SUITE_ID,
        question=req.need.strip(),
        instructions=render_instructions(req.context),
        corpus_id=corpus_id,
        corpus_hash=corpus_hash,
        word_cap=req.want.max_words,
    )
    return view, TEMPLATE_VERSION
