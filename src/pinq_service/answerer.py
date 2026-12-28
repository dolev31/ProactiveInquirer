"""CitingAnswerer: the service's default Answerer, with per-claim citations.

Satisfies `pinq.protocols.Answerer`. The evidence is numbered E1..En in its canonical order
(`Evidence.units`, sorted by uid, as every research prompt renders it), each item cut to
`unit_chars`. The prompt asks for the answer in the caller's style and word cap, the answer
stated first, an `[E#]` marker after each supported claim, and a plain statement when the
evidence does not settle the question (wording `citations.SERVICE_HEDGE_PATTERNS` detects).

**Templates, by name** (`TEMPLATES`; `Settings.answer_template`, `template=`):
- `citing_v1` (`prompts/answer_citing.txt`, sha256 898268a4...): an earlier
  measured template, byte for byte, kept selectable for measurement;
- `citing_v2` (`prompts/answer_citing_v2.txt`), the default: v1 plus the caller-context
  rules (measured: the answerer refused to state a fact only the caller context
  held, naming it "missing"): a fact from the caller context is stated only when a numbered
  evidence item supports it, and cited; a conflict between the context and the evidence is
  said plainly, the evidence preferred; a caller-supplied fact the evidence states is never
  called missing. The [E#] rules are v1's, unchanged. It became the default after
  answer replays on the evidence of runs without context, and a gate 2 check
  with grounding; on 2Wiki the gain is the grounding's, not the template's).
The selected template's sha256 is the `seek_answer_citing` prompt hash (run identity).
A "commit on yes/no" revision (ad91721e...) was measured
and not adopted (docs/SEEK.md); openings about the evidence are counted
either way (`citations.opens_with_meta`, `meta_opening_unhedged`).

**Labels cannot be spoofed.** Evidence is the least trusted text in the prompt: an item could
write "[E2] Official registry ..." so that its own claim reads as another item's. So:
- every item sits in its own fence, `<<<E3 n=<nonce>` ... `E3 n=<nonce>>>`, and the prompt
  says only fence labels name items. The nonce is HMAC-SHA256(`answer_nonce_secret`,
  question NUL evidence subset_hash), first 16 hex digits (`NONCE_SCHEME` "hmac-v1"):
  unguessable to a source without the secret, yet the same inputs give the same request
  bytes, so an answer call is reproducible. The secret is never rendered;
- the evidence, the draft, the context and the task are NFKC-folded (fullwidth brackets and
  digits, mathematical letters become ASCII) and stripped of format characters (zero-width
  and bidi controls); then label-shaped text (`[E3`, `(E3`, `[ e 3`, `【E3`, `⟦E3`, `⟨E3`)
  is rewritten into a form the reply parser never accepts (`markers.neutralise`: `[E3]` ->
  `[E#3]`), so it cannot read as a label to the model, and even copied verbatim into the
  answer it resolves to no item; fence markers (`<<<`, `>>>`) are broken up, so no item can
  open or close a fence. RESIDUAL: letters that look
  like E in other scripts (Cyrillic `Е`, Greek `Ε`) are not folded by NFKC and are not
  rewritten; the per-item nonce fences are the defence there.

**Markers.** Read forgivingly (`markers`, the one module that knows their shape) and
normalized to single ASCII markers: `[E3]`, `[E1, E3]`, `[E1; E3]`, `[E1 E3]`, `[E 1]`,
`[e1]`, `[E01]`, `[[E1]]`, ranges `[E1-E3]` (at most `markers.MAX_RANGE` labels), and the
same in any bracket of `markers.PAIRS`: gpt-oss-120b writes `【E4】`, its native form, and
sometimes `(E2)`. A bare `E2` is never a citation. Markers
are found in an NFKC-folded shadow of the reply (fullwidth `［Ｅ２］` is read) and only the
marker spans are rewritten, so the rest of the text stays as the model wrote it. Bracketed
E-junk that does not parse (`[E1 see note]`) is a citation in an unsupported form: removed,
counted, and named as such. The reply is invalid when a marker names no listed item, when
it has a citation in an unsupported form, or when it has no marker while evidence exists
("the answer cites no evidence", never said of a reply that has one in an unsupported form).
An invalid reply gets ONE repair call that quotes the problem and states the required form
(square brackets, with an example), if there is time for it: the repair is sent only when
the time left before the answer's limit (`time_left`, from the driver's DeadlineLLM) is at
least the measured duration of this run's first answer call, and at least `repair_min_s`
(`settings.answer_repair_min_s`); otherwise it is not sent (a repair sent with
too little time is what ran past the deadline). If the repair is
still invalid its invalid markers are stripped; if the repair call fails or is cut by the
deadline, or is not sent, the FIRST reply is used with its invalid markers stripped; each
adds a "citations repaired/dropped" warning (for an unsupported form: "citations in an
unsupported form were dropped: ..."). Never more than two calls. `last.dropped`
counts what was stripped from the final reply (distinct labels naming no item, plus junk
spans): the driver adds it to `seek_citations_dropped_total`.

**Output.** The text keeps its `[E#]` markers and is cut to `max_words` words, markers not
counted (`citations.cap_words`). Citations are re-read after the cut: markers cut off are not
cited and a warning says so; when the cut would leave no citation at all, the answer becomes
its first cited sentence if that fits the cap. `cited_unit_ids` are the uids of the markers
left, in first-appearance order; `last` holds the `citation_map` ((marker, uid) pairs in that
order) and the warnings of the most recent answer.

The paper's frozen Answerer (`Settings.answerer_mode = "frozen"`) remains available for
parity runs; it writes no markers.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, ClassVar

from pinq.budget import BudgetLedger
from pinq.protocols import LLM
from pinq.types import Answer, Draft, Evidence, TaskView
from pinq_service.citations import cap_words, count_words
from pinq_service.deadline import DeadlineExceeded, RunHealth
from pinq_service.markers import MARKER, junk_spans, neutralise, normalize, used
from pinq_service.prompt_safety import compat_map, defang, fill, require_placeholders

_FIELDS = frozenset({"question", "context", "evidence", "draft", "style", "max_words", "nonce"})


@dataclass(frozen=True, slots=True)
class Template:
    name: str
    file: str
    text: str
    sha: str  # sha256 of the file's bytes: the `seek_answer_citing` prompt hash


def _load(name: str, file: str) -> Template:
    raw = (files("pinq_service") / "prompts" / file).read_bytes()
    text = raw.decode("utf-8")
    require_placeholders(text, _FIELDS, file)
    return Template(name, file, text, hashlib.sha256(raw).hexdigest())


TEMPLATES: Mapping[str, Template] = {
    t.name: t
    for t in (
        _load("citing_v1", "answer_citing.txt"),
        _load("citing_v2", "answer_citing_v2.txt"),
    )
}
DEFAULT_TEMPLATE = "citing_v2"  # Settings.answer_template's default (a test pins both)
TEMPLATE = TEMPLATES[DEFAULT_TEMPLATE].text
TEMPLATE_SHA = TEMPLATES[DEFAULT_TEMPLATE].sha

NONCE_SCHEME = "hmac-v1"
ANSWER_MAX_TOKENS = 700  # pinq_expt.components.ANSWER_MAX_TOKENS: the frozen answerer's
STYLES: Mapping[str, str] = {
    "short": "a short, direct answer.",
    "paragraph": "one paragraph of prose.",
    "list": "a list, one item per line.",
}
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class StyleError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CitingResult:
    citation_map: tuple[tuple[str, str], ...]  # (marker, uid), first-appearance order
    warnings: tuple[str, ...]
    repaired: bool
    dropped: int = 0  # unresolved markers stripped from the final reply (labels + junk)


@dataclass(frozen=True, slots=True)
class _Problem:
    ask: str  # quoted in the repair request
    dropped: str  # in the warning when the reply is kept with the problem stripped


def unlabel(text: str) -> str:
    """Untrusted text for this prompt: `prompt_safety.defang` (folded, no fence markers),
    then every label-shaped span made unreadable to the reply parser (`markers.neutralise`:
    `[E2]` -> `[E#2]`)."""
    return neutralise(defang(text))


_unlabel = unlabel  # the private name the citing answerer and its tests use


def render_items(
    labels: Sequence[str],
    units: Sequence[Any],
    nonce: str,
    unit_chars: int,
    *,
    compat: bool = False,
) -> str:
    """The evidence block of a prompt: each item in its own nonce fence `<<<E3 n=<nonce>` ...
    `E3 n=<nonce>>>`, title and text (cut to `unit_chars`) unlabelled. Shared by every
    answerer that shows numbered evidence; the citing request bytes are pinned by a golden
    test (tests/seek/test_brief_helpers.py). `compat` (the brief mode only): item
    text is first mapped by `prompt_safety.compat_map`, so "10²" reaches the model as "10^2"
    and its quote can be checked against the same characters."""
    prep = compat_map if compat else (lambda t: t)
    return "\n\n".join(
        f"<<<{label} n={nonce}\n{unlabel(prep(u.title))}\n{unlabel(prep(u.text)[:unit_chars])}\n"
        f"{label} n={nonce}>>>"
        for label, u in zip(labels, units, strict=True)
    )


def _cited(text: str) -> list[str]:
    """Labels of the normalized markers in `text`, first-appearance order."""
    return list(dict.fromkeys(m.group()[1:-1] for m in MARKER.finditer(text)))


def cap_cited(text: str, max_words: int, warnings: list[str]) -> str:
    """`cap_words` of a text with normalized markers. When that would leave no citation, the first
    cited sentence that fits. What it cost is added to `warnings`."""
    before = _cited(text)
    capped = cap_words(text, max_words)
    after = _cited(capped)
    if before and not after:
        for sentence in _SENTENCE.split(text):
            if MARKER.search(sentence) and count_words(sentence) <= max_words:
                warnings.append("word cap: the answer was cut to its first cited sentence")
                return sentence.strip()
    if len(after) < len(before):
        warnings.append(f"word cap removed {len(before) - len(after)} citation(s)")
    return capped


class CitingAnswerer:
    llm_role: ClassVar[str] = "answerer"

    def __init__(
        self,
        llm: LLM,
        *,
        answer_style: str,
        max_words: int,
        unit_chars: int,
        nonce_secret: str | bytes,
        time_left: Callable[[], float | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        repair_min_s: float = 0.0,
        template: str = DEFAULT_TEMPLATE,
    ) -> None:
        if template not in TEMPLATES:
            raise ValueError(f"unknown citing template {template!r} (one of {sorted(TEMPLATES)})")
        if answer_style not in STYLES:
            raise StyleError(f"unknown answer style {answer_style!r}")
        if max_words < 1 or unit_chars < 1:
            raise ValueError("max_words and unit_chars must be positive")
        self._llm = llm
        self.template = template
        self._template = TEMPLATES[template]
        self._style = answer_style
        self._max_words = max_words
        self._unit_chars = unit_chars
        key = nonce_secret.encode() if isinstance(nonce_secret, str) else nonce_secret
        if not key:
            raise ValueError("nonce_secret must not be empty")
        self._key = key
        self.nonce = ""  # of the most recent answer
        self.last: CitingResult | None = None
        self._time_left = time_left
        self._clock = clock
        self._repair_min_s = max(repair_min_s, 0.0)
        self._first_call_s: float | None = None  # this run's first answer call, measured

    @property
    def prompt_hash(self) -> str:
        return self._template.sha

    def nonce_for(self, view: TaskView, ev: Evidence) -> str:
        """NONCE_SCHEME: HMAC-SHA256(secret, question NUL subset_hash), first 16 hex."""
        msg = f"{view.question}\x00{ev.subset_hash}".encode()
        return hmac.new(self._key, msg, hashlib.sha256).hexdigest()[:16]

    @property
    def prompt_hashes(self) -> dict[str, str]:
        return {"seek_answer_citing": self._template.sha}

    # ----------------------------------------------------------------- prompt

    def _render(self, view: TaskView, labels: list[str], ev: Evidence, draft: Draft | None) -> str:
        n = self.nonce
        items = render_items(labels, ev.units, n, self._unit_chars)
        values = {
            "question": _unlabel(view.question),
            "context": _unlabel(view.instructions) or "(none)",
            "evidence": items or "(no evidence was found)",
            "draft": _unlabel(draft.text) if draft is not None and draft.text else "(no draft)",
            "style": STYLES[self._style],
            "max_words": str(self._max_words),
            "nonce": n,
        }
        return fill(self._template.text, values)

    def _ask(self, messages: list[dict[str, str]], seed: int) -> str:
        text, _ = self._llm.complete(
            role="answerer",
            messages=messages,
            seed=seed,
            max_tokens=ANSWER_MAX_TOKENS,
            actor="answerer",
        )
        return text

    # ----------------------------------------------------------------- checking

    @staticmethod
    def _problems(text: str, labels: list[str]) -> list[_Problem]:
        known = set(labels)
        named = used(text)
        unknown = list(dict.fromkeys(x for x in named if x not in known))
        bad = list(dict.fromkeys(junk_spans(text)))
        problems = []
        if unknown:
            msg = f"marker(s) {', '.join(unknown[:10])} name no evidence item"
            problems.append(_Problem(msg, msg))
        if bad:
            quoted = ", ".join(f'"{b[:40]}"' for b in bad[:3]) + (" ..." if len(bad) > 3 else "")
            problems.append(
                _Problem(
                    f"citation(s) in an unsupported form: {quoted}",
                    f"citations in an unsupported form were dropped: {quoted}",
                )
            )
        elif labels and not any(x in known for x in named):
            # Never said of a reply that does cite, in a form not read (that is `bad`).
            msg = "the answer cites no evidence"
            problems.append(_Problem(msg, msg))
        return problems

    def _repair_request(self, problems: list[_Problem], labels: list[str]) -> str:
        listed = f"E1 to E{len(labels)}" if labels else "none (there is no evidence)"
        return (
            "Your answer had these problems:\n"
            + "\n".join(f"- {p.ask}" for p in problems)
            + "\nWrite each citation as the evidence item's label in square brackets right "
            "after the claim it supports, for example: The bridge opened in 1932 [E2]. "
            "Use [E1], [E2], ... with square brackets only, one marker per supporting item "
            "(for two items: [E1][E3])."
            + f"\nThe evidence items are {listed}. Reply again with the complete corrected "
            "answer only."
        )

    def _no_time_for_repair(self) -> str:
        """Why the repair call may not start ("" when it may): it needs at least as long as
        this run's first answer call took, and `repair_min_s`."""
        left = self._time_left() if self._time_left is not None else None
        if left is None:
            return ""
        need = max(self._first_call_s or 0.0, self._repair_min_s)
        if left >= need:
            return ""
        return f"no time for the repair call ({max(left, 0.0):.1f} s left, it needs {need:.1f} s)"

    # ----------------------------------------------------------------- Answerer

    def answer(
        self,
        view: TaskView,
        ev: Evidence,
        draft: Draft | None,
        *,
        seed: int,
        ledger: BudgetLedger,
    ) -> Answer:
        labels = [f"E{i}" for i in range(1, len(ev.units) + 1)]
        by_label = {label: u.uid for label, u in zip(labels, ev.units, strict=True)}
        self.nonce = self.nonce_for(view, ev)
        messages = [{"role": "user", "content": self._render(view, labels, ev, draft)}]
        t0 = self._clock()
        text = self._ask(messages, seed)  # a failure here is the caller's
        if self._first_call_s is None:
            self._first_call_s = self._clock() - t0
        warnings: list[str] = []
        repaired = False
        problems = self._problems(text, labels)
        no_time = self._no_time_for_repair()
        if problems and no_time:
            repaired = True
            warnings.append(
                f"citations repaired/dropped: {no_time}; " + "; ".join(p.dropped for p in problems)
            )
        elif problems:
            repaired = True
            messages += [
                {"role": "assistant", "content": text},
                {"role": "user", "content": self._repair_request(problems, labels)},
            ]
            failed = ""
            try:
                second = self._ask(messages, seed)
            except Exception as e:  # failed or cut by the deadline: keep the first reply
                second, failed = "", type(e).__name__
            if second.strip():
                text = second
            still = self._problems(text, labels)
            if failed:
                warnings.append(
                    f"citations repaired/dropped: the repair call failed ({failed}); "
                    + "; ".join(p.dropped for p in problems)
                )
            elif still:
                warnings.append(
                    "citations repaired/dropped: " + "; ".join(p.dropped for p in still)
                )
            else:
                warnings.append("citations repaired: " + "; ".join(p.ask for p in problems))
        known = set(labels)
        # Unresolved markers: distinct labels naming no item, and citations in an unsupported
        # form (E-junk). Both are stripped and counted (seek_citations_dropped_total).
        dropped = len(dict.fromkeys(x for x in used(text) if x not in known))
        dropped += len(junk_spans(text))
        text = cap_cited(normalize(text, known), self._max_words, warnings)
        cmap = tuple((label, by_label[label]) for label in _cited(text))
        self.last = CitingResult(
            citation_map=cmap, warnings=tuple(warnings), repaired=repaired, dropped=dropped
        )
        return Answer(
            text=text,
            evidence_hash=ev.subset_hash,
            cited_unit_ids=tuple(uid for _, uid in cmap),
            n_words=count_words(text),
            stop_reason="policy_stop",
        )


class GuardedAnswerer:
    """Any Answerer, so that a cut or failed answer never escapes the research loop.

    - the run already failed elsewhere (`health.failure`: a questioner, drafter or retrieval
      failure): the answer is still written from the evidence gathered, within its own
      deadline (the answerer's route is independent of the failed one);
    - the call is cut by its deadline: an empty answer (`health.cut_role` = "answerer");
    - any other exception after the first question (`asked()`): recorded in `health`, an
      empty answer; before it, the exception propagates.
    `produced` says whether the inner answerer's answer was returned.
    """

    def __init__(self, inner: Any, health: RunHealth, *, asked: Callable[[], bool]) -> None:
        self.inner = inner
        self.health = health
        self._asked = asked
        self.produced = False

    @property
    def prompt_hash(self) -> str:
        return self.inner.prompt_hash

    def answer(
        self,
        view: TaskView,
        ev: Evidence,
        draft: Draft | None,
        *,
        seed: int,
        ledger: BudgetLedger,
    ) -> Answer:
        empty = Answer(text="", evidence_hash=ev.subset_hash, stop_reason="policy_stop")
        try:
            out = self.inner.answer(view, ev, draft, seed=seed, ledger=ledger)
        except DeadlineExceeded as e:
            self.health.cut(e.role)
            return empty
        except Exception as e:
            if not self._asked():
                raise
            self.health.fail("answerer", e)
            return empty
        self.produced = True
        return out


class NoAnswerer:
    """The Answerer of the `evidence` result format: it makes no model call and writes no
    ledger row, so a run's usage has no answer stage at all (not a stage stamped with zeros:
    docs/SEEK_EVIDENCE_FORMAT.md, "Usage and cost accounting"). The research loop still
    asks for an answer (`run_loop` is unchanged) and gets the empty one the service already
    uses for a cut answer call; the response says the answer was not requested
    (`SeekResponse.retrieval`). It renders no prompt, so it adds no prompt hash to a run's
    identity record."""

    prompt_hash = ""

    def answer(
        self,
        view: TaskView,
        ev: Evidence,
        draft: Draft | None,
        *,
        seed: int,
        ledger: BudgetLedger,
    ) -> Answer:
        return Answer(text="", evidence_hash=ev.subset_hash, stop_reason="policy_stop")
