"""The applicability index of a hosted collection: whose situation each passage applies to.

A document says "scheduled monument"; the person it binds says "the ruins on my field". At
indexing time a model writes, for each passage, the circumstances that bring a person under it
and what such a person would say about themselves (an EXPANSION, a few short phrases). At
question time the caller's situation is looked up in that text, with no model call.

An expansion only leads to a passage. `ApplicabilityIndex.search` returns the passages, their
own text; an expansion is never returned, quoted, cited, logged or stored in a run, and no
message of this module carries one, or a passage's text.

**The prompt** (`prompts/applies_to_v1.txt`) shows `BATCH` passages, each in its own nonce
fence, as `anticipate.py` shows evidence: the text is defanged (`prompt_safety.defang`), every
label-shaped span (`[P2`) is neutralised, and the nonce is HMAC-SHA256 of the deployment's
nonce secret over the passages. Fencing keeps a passage from posing as an instruction or as
another passage; it does not make the model immune to what a passage says.

**A reply** (`parse_reply`) is `{"passages": [{"n", "organisation", "applies_when",
"said_as"}]}`. Any other shape is malformed: asked once more. An entry that is not a passage's,
or a second entry for one passage, is left out. `clean_phrases` then takes out every token with
a digit (of "15-year-old" the words stay), letter codes such as AB-CD, currency signs and
addresses, drops a phrase that copies more than `COPY_MAX_CHARS` characters of its passage, and
cuts the rest to `PHRASE_MAX_CHARS`; an expansion keeps at most one organisation,
`APPLIES_WHEN_MAX` + `SAID_AS_MAX` phrases. An amount written in words is not recognised.

**The build** (`ApplicabilityBuilder.expand`) sends the passages it does not know yet, and
whatever a first call did not yield once more, each passage alone. So one passage can neither
silence its neighbours nor have an empty expansion believed on another's word: "applies to
nobody" is accepted only from a call that showed that passage alone, and is reported. Unless
every passage has an expansion the build fails, naming the passages. It stops early after
`MAX_FAILED_CALLS` failed calls in a row, or when the next call could pass `max_usd`: a call
starts only if what was spent, the worst case of the calls in flight and its own worst case
fit under it.

**Not paying twice.** The unit of work is the passage's content (`passage_key`: title and
text). Each reply is appended to a `Journal` as it arrives, by the thread that received it, so
an interrupted build leaves what it paid for; `known` expansions (the journal's, the published
version's) are never asked again.

**The file** (`to_bytes`, `from_bytes`): a header line naming the format, the identity and the
number of passages, one line per unit (`passage_key` and phrases), and the sha256 of every
byte before it. It is refused unless it was made for exactly these units under this identity:
the model, the prompt's sha256, the reasoning effort and `RULES` (how replies are cleaned).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import threading
import unicodedata
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path
from typing import Any, Self

from pinq.types import EvidenceUnit
from pinq_expt.components import parse_json_object
from pinq_service import locks, markers
from pinq_service.bm25 import BM25PostingsRetriever
from pinq_service.canon import render_structured
from pinq_service.prompt_safety import defang, fill, fold, require_placeholders
from pinq_service.retrieval.dense import DenseIndex
from pinq_service.retrieval.embedder import Embedder
from pinq_service.retrieval.hybrid import DEFAULT_DEPTH, DEFAULT_RRF_K, HybridRetriever
from pinq_service.settings import JSON_MODE_MODELS

Expansion = tuple[str, ...]

ROLE = "applicability"
RULES = 1  # the version of `clean_phrases` and the file: a change re-indexes
BATCH = 4
MAX_TOKENS = 2000  # of reply content per call; the client adds the reasoning headroom
PHRASE_MAX_CHARS = 160
ORGANISATION_MAX_CHARS = 80
APPLIES_WHEN_MAX = 5
SAID_AS_MAX = 8
COPY_MAX_CHARS = 48
MAX_FAILED_CALLS = 5
NAMED_MAX = 20  # passages named in one message
_JOIN = " . "

_PROMPT_FILE = "applies_to_v1.txt"
_PROMPT_RAW = (files("pinq_service") / "prompts" / _PROMPT_FILE).read_bytes()
PROMPT = _PROMPT_RAW.decode("utf-8")
PROMPT_SHA = hashlib.sha256(_PROMPT_RAW).hexdigest()
require_placeholders(PROMPT, frozenset({"count", "nonce", "passages"}), _PROMPT_FILE)
REASK = "\n\nYour last reply was not in that form. Reply with exactly one JSON object as specified."


class ApplicabilityError(RuntimeError):
    """The index cannot be built, or a file is not the one this collection needs."""


# --------------------------------------------------------------------------- the search


def expanded(units: Sequence[EvidenceUnit], expansions: Sequence[Expansion]) -> list[EvidenceUnit]:
    """What is searched: each unit that has an expansion, with the expansion for its text."""
    if len(expansions) != len(units):
        raise ValueError(f"{len(expansions)} expansions for {len(units)} units")
    pairs = zip(units, expansions, strict=True)
    return [replace(u, text=_JOIN.join(e)) for u, e in pairs if e]


class ApplicabilityIndex:
    """BM25 over each unit's title and expansion; the hits are the units themselves. With
    `dense` (the vectors of `expanded(units, expansions)`) and the embedder that made it, the
    ranking is the hybrid one of the text search: BM25 and dense, fused.

    A unit whose expansion is empty applies to nobody and is never found here, not even by
    its title."""

    def __init__(
        self,
        units: Sequence[EvidenceUnit],
        expansions: Sequence[Expansion],
        *,
        corpus_id: str,
        corpus_hash: str,
        dense: DenseIndex | None = None,
        embedder: Embedder | None = None,
        depth: int = DEFAULT_DEPTH,
        rrf_k: float = DEFAULT_RRF_K,
    ) -> None:
        searched = expanded(units, expansions)
        by_uid = {u.uid: u for u in units}
        self._units = {u.uid: by_uid[u.uid] for u in searched}
        bm25 = BM25PostingsRetriever(searched, corpus_id=corpus_id, corpus_hash=corpus_hash)
        self._ranker: BM25PostingsRetriever | HybridRetriever = bm25
        if dense is not None:
            if embedder is None:
                raise ValueError("a dense index needs the embedder that made it")
            self._ranker = HybridRetriever(bm25, dense, embedder, depth=depth, rrf_k=rrf_k)

    def search(self, query: str, k: int) -> tuple[EvidenceUnit, ...]:
        """The k passages whose expansions match `query` best, each with its own text."""
        return tuple(
            replace(self._units[hit.uid], score=hit.score) for hit in self._ranker.search(query, k)
        )


# -------------------------------------------------------------------- identity and names


def identity_of(model: str, effort: str) -> str:
    """What made an index, as canonical JSON: other values are another index."""
    return render_structured(
        {"model": model, "prompt_sha256": PROMPT_SHA, "reasoning_effort": effort, "rules": RULES}
    )


def passage_key(u: EvidenceUnit) -> str:
    """The passage's content (title and text), whatever document and place it stands in."""
    return hashlib.sha256(f"{u.title}\x00{u.text}".encode()).hexdigest()[:32]


def _names(units: Sequence[EvidenceUnit]) -> list[str]:
    """How a message names each passage: its document, and its place when there are several."""
    windows = Counter(u.doc_id for u in units)
    return [u.doc_id if windows[u.doc_id] == 1 else f"{u.doc_id} [{u.span}]" for u in units]


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def plan_line(model: str, n_passages: int, todo: int) -> str:
    """What a build is about to do, before its first call."""
    head = f"applicability index: {_count(n_passages, 'passage')}"
    if not todo:
        return f"{head}, all of them known: no call to {model}"
    known = f", {n_passages - todo:,} known" if todo < n_passages else ""
    return (
        f"{head}{known}: {_count(math.ceil(todo / BATCH), 'call')} to {model} expected "
        f"(up to {BATCH} passages each; what a reply gets wrong is asked again)"
    )


# --------------------------------------------------------------------------- the prompt

_LABELISH = re.compile(rf"([{re.escape(markers.OPENERS + markers.ANGLE_OPENERS)}]\s*[Pp])(?=\s*\d)")


def _data(text: str) -> str:
    """Untrusted text for this prompt: folded, no fence markers, no passage label."""
    return _LABELISH.sub(r"\1#", defang(text))


def render(units: Sequence[EvidenceUnit], nonce_secret: str) -> str:
    msg = "\x00".join(passage_key(u) for u in units).encode()
    nonce = hmac.new(nonce_secret.encode(), msg, hashlib.sha256).hexdigest()[:16]
    passages = "\n\n".join(
        f"<<<P{i} n={nonce}\n{_data(u.title)}\n{_data(u.text)}\nP{i} n={nonce}>>>"
        for i, u in enumerate(units, 1)
    )
    return fill(PROMPT, {"count": str(len(units)), "nonce": nonce, "passages": passages})


# ---------------------------------------------------------------------------- the reply

Entry = tuple[str, list[str], list[str]]  # organisation, applies_when, said_as


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, str) for x in value)


def parse_reply(text: str, n: int) -> dict[int, Entry] | None:
    """The entries of passages 1..n; None when the reply is malformed (module doc)."""
    obj = parse_json_object(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("passages"), list):
        return None
    out: dict[int, Entry] = {}
    seen: Counter[int] = Counter()
    for e in obj["passages"]:
        if not isinstance(e, dict) or type(e.get("n")) is not int or not 1 <= e["n"] <= n:
            continue
        seen[e["n"]] += 1
        organisation = e.get("organisation", "")
        when, said = e.get("applies_when"), e.get("said_as")
        if isinstance(organisation, str) and _strings(when) and _strings(said):
            out[e["n"]] = (organisation, when, said)
    return {i: e for i, e in out.items() if seen[i] == 1}


_ADDRESS = re.compile(r"@|://|^www\.", re.IGNORECASE)
_DASH = re.compile("[\u2010-\u2015\u2212]")
# "15-year-old", "12th-century": a number and the words it qualifies
_COUNTED = re.compile(r"\W*\d+(?:[.,]\d+)*[a-z]{0,2}-([^\W\d_]{2,}(?:-[^\W\d_]+)*)\W*")


def _words_only(text: str) -> str:
    """`text` without codes, amounts and addresses (module doc), whitespace collapsed."""
    out = []
    for token in _DASH.sub("-", fold(text)).split():
        if _ADDRESS.search(token):
            continue
        if re.search(r"\d", token):
            m = _COUNTED.fullmatch(token)
            if m is None or m.group(1).isupper():
                continue
            token = m.group(1)
        token = "".join(c for c in token if unicodedata.category(c) != "Sc")
        parts = re.split(r"[-/_]", re.sub(r"^\W+|\W+$", "", token))
        if len(parts) > 1 and all(p.isalpha() and p.isupper() for p in parts):
            continue
        if token:
            out.append(token)
    return " ".join(out)


def _flat(text: str) -> str:
    return " ".join(re.sub(r"\W+", " ", text.casefold()).split())


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit + 1]
    return head[: head.rfind(" ")].rstrip() if " " in head else text[:limit]


def clean_phrases(
    written: Iterable[str], passage: str, limit: int = PHRASE_MAX_CHARS
) -> tuple[str, ...]:
    """What may be indexed of a model's phrases about `passage` (module doc), in order."""
    source = _flat(_words_only(passage))
    out: dict[str, str] = {}
    for phrase in written:
        phrase = _cut(_words_only(phrase), limit)
        flat = _flat(phrase)
        if not any(c.isalpha() for c in flat):
            continue
        n = COPY_MAX_CHARS + 1
        if any(flat[i : i + n] in source for i in range(len(flat) - n + 1)):
            continue
        out.setdefault(flat, phrase)
    return tuple(out.values())


def _expansion(entry: Entry, u: EvidenceUnit) -> Expansion:
    organisation, when, said = entry
    passage = f"{u.title} {u.text}"
    phrases = (
        *clean_phrases(when, passage)[:APPLIES_WHEN_MAX],
        *clean_phrases(said, passage)[:SAID_AS_MAX],
    )
    if not phrases:
        return ()  # a name alone says nothing of whom the passage applies to
    named = clean_phrases([organisation], passage, ORGANISATION_MAX_CHARS)
    return tuple(dict.fromkeys((*named, *phrases)))


# ----------------------------------------------------------------- the file, the journal


def _row(key: str, expansion: Expansion) -> str:
    # ASCII only: no character of a phrase can end the line
    return json.dumps({"p": key, "x": list(expansion)}, sort_keys=True) + "\n"


def _read_row(line: bytes) -> tuple[str, Expansion]:
    """ValueError when `line` is not a row."""
    row = json.loads(line)
    if not isinstance(row, dict) or set(row) != {"p", "x"} or not _strings(row["x"]):
        raise ValueError("not a row")
    if not isinstance(row["p"], str):
        raise ValueError("not a row")
    return row["p"], tuple(row["x"])


def _head(kind: str, identity: str, **more: Any) -> str:
    return json.dumps({"format": kind, "identity": identity, **more}, sort_keys=True) + "\n"


_FILE = "pinq-applies-1"
_JOURNAL = "pinq-applies-journal-1"


def to_bytes(
    units: Sequence[EvidenceUnit], expansions: Sequence[Expansion], identity: str
) -> bytes:
    rows = [_row(passage_key(u), e) for u, e in zip(units, expansions, strict=True)]
    body = "".join([_head(_FILE, identity, passages=len(rows)), *rows]).encode("ascii")
    return body + hashlib.sha256(body).hexdigest().encode() + b"\n"


def _rows(blob: bytes, identity: str) -> list[tuple[str, Expansion]]:
    end = blob.rfind(b"\n", 0, max(len(blob) - 1, 0)) + 1
    if not end or blob[end:] != hashlib.sha256(blob[:end]).hexdigest().encode() + b"\n":
        raise ApplicabilityError("its sha256 does not match its contents: damaged or cut short")
    try:
        head, *lines = blob[:end].splitlines()
        header = json.loads(head)
        rows = [_read_row(line) for line in lines]
        ok = header["format"] == _FILE and header["passages"] == len(rows)
        made_by = header["identity"]
    except (ValueError, KeyError, TypeError):
        ok = False
    if not ok:
        raise ApplicabilityError("not an applicability file this version reads")
    if made_by != identity:
        raise ApplicabilityError("made by another model, prompt or reasoning effort")
    return rows


def from_bytes(blob: bytes, *, units: Sequence[EvidenceUnit], identity: str) -> list[Expansion]:
    """The expansions `blob` holds, one per unit, if it was made for exactly `units` under
    `identity`; ApplicabilityError otherwise."""
    rows = _rows(blob, identity)
    if [k for k, _ in rows] != [passage_key(u) for u in units]:
        raise ApplicabilityError("made for other passages")
    return [e for _, e in rows]


def known_of(blob: bytes, identity: str) -> dict[str, Expansion]:
    """The expansions by passage of a file made for whatever units; {} when it is damaged or
    was made under another identity."""
    try:
        return dict(_rows(blob, identity))
    except ApplicabilityError:
        return {}


def read_journal(blob: bytes, identity: str) -> dict[str, Expansion]:
    """The rows of a journal of this identity. A line cut short by a crash is no row."""
    known: dict[str, Expansion] = {}
    head, _, rest = blob.partition(b"\n")
    if head + b"\n" != _head(_JOURNAL, identity).encode():
        return known
    for line in rest.split(b"\n"):
        try:
            key, expansion = _read_row(line)
        except ValueError:
            continue
        known[key] = expansion
    return known


class Journal:
    """What an unfinished build has paid for: `known` at the start, `add` as replies arrive.

    One build at a time holds it (an exclusive lock, never waited for)."""

    def __init__(self, path: Path, identity: str) -> None:
        self._path = Path(path)
        self._identity = identity
        self._lock = threading.Lock()
        self.known: dict[str, Expansion] = {}

    def __enter__(self) -> Self:
        while True:
            flags = os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
            self._file = os.fdopen(os.open(self._path, flags, 0o600), "r+b")
            try:
                locks.lock(self._file.fileno(), within_s=0)
            except BlockingIOError:
                self._file.close()
                raise ApplicabilityError(
                    "another build of this collection's applicability index is running"
                ) from None
            if os.fstat(self._file.fileno()).st_nlink:
                break
            self._file.close()  # removed by the build that held it: open the next one
        blob = self._file.read()
        self.known = read_journal(blob, self._identity)
        head = _head(_JOURNAL, self._identity).encode()
        if not blob.startswith(head):  # new, or not ours to read
            self._file.truncate(0)
            self._write(head)
        elif not blob.endswith(b"\n"):
            self._write(b"\n")
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.close()  # and releases the lock

    def _write(self, data: bytes) -> None:
        self._file.write(data)
        self._file.flush()
        os.fsync(self._file.fileno())

    def add(self, rows: Mapping[str, Expansion]) -> None:
        with self._lock:
            self._write("".join(_row(k, e) for k, e in rows.items()).encode())

    def remove(self) -> None:
        self._path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------- the build


class _Halted(Exception):
    """No further call may start."""


class _CallFailed(Exception):
    """A call raised; the message is the exception's class (upstream text can carry URLs)."""


@dataclass(frozen=True, slots=True)
class Built:
    expansions: list[Expansion]  # one per unit
    nobody: list[str]  # the passages that apply to nobody, by name


class ApplicabilityBuilder:
    """One build (module doc). `llm` is a `pinq.protocols.LLM`; `call_usd(prompt)` is the most
    one call with that prompt can cost, needed for `max_usd`; `priced` is false when the model's
    price is not known, so that no line says a sum; `say` receives lines for the operator."""

    def __init__(
        self,
        llm: Any,
        *,
        model: str,
        nonce_secret: str,
        effort: str = "low",
        concurrency: int = 4,
        max_usd: float | None = None,
        call_usd: Callable[[str], float] | None = None,
        priced: bool = True,
        say: Callable[[str], None] = lambda line: None,
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be positive")
        if max_usd is not None and not (math.isfinite(max_usd) and max_usd >= 0):
            raise ValueError("max_usd must be a finite amount, zero or more")
        if max_usd is not None and call_usd is None:
            raise ValueError("max_usd needs call_usd: a stop without a price never stops")
        self._llm = llm
        self._model = model
        self._secret = nonce_secret
        self.identity = identity_of(model, effort)
        self._concurrency = concurrency
        self._max_usd = max_usd
        self._priced = priced
        self._call_usd = call_usd or (lambda prompt: 0.0)
        self._say = say
        self._json = {"response_format": {"type": "json_object"}} if model in JSON_MODE_MODELS else {}  # fmt: skip
        self._turn = threading.Condition()  # guards everything below
        self._reserved = 0.0  # the worst case of the calls in flight
        self._halt = ""  # why no further call may start
        self._failed_in_a_row = 0
        self.spent_usd = 0.0
        self.calls = 0  # replies received
        self.tok_prompt = 0
        self.tok_completion = 0

    # -- one call

    def _start(self, prompt: str) -> float:
        """Reserve the call's worst case, waiting for calls in flight when it might not fit."""
        most = self._call_usd(prompt)
        with self._turn:
            while not self._halt and self._max_usd is not None:
                if self.spent_usd + self._reserved + most <= self._max_usd:
                    break
                if not self._reserved:
                    self._stop(
                        f"the next call could pass the spending stop of ${self._max_usd:.2f} "
                        "(--applies-max-usd)"
                    )
                    break
                self._turn.wait()
            if self._halt:
                raise _Halted
            self._reserved += most
        return most

    def _stop(self, why: str) -> None:
        """Under `_turn`."""
        self._halt = self._halt or why
        self._turn.notify_all()

    def _ask(self, prompt: str) -> str:
        most = self._start(prompt)
        tel, failed = None, ""
        try:
            text, tel = self._llm.complete(
                role=ROLE,
                messages=[{"role": "user", "content": prompt}],
                seed=0,
                max_tokens=MAX_TOKENS,
                actor=ROLE,
                **self._json,
            )
        except Exception as e:
            failed = type(e).__name__
        finally:
            with self._turn:
                self._reserved = max(self._reserved - most, 0.0)
                if tel is not None:
                    self.calls += 1
                    self.spent_usd += tel.usd
                    self.tok_prompt += tel.tok_prompt
                    self.tok_completion += tel.tok_completion
                    self._failed_in_a_row = 0
                elif failed:
                    self._failed_in_a_row += 1
                    if self._failed_in_a_row >= MAX_FAILED_CALLS:
                        self._stop(f"{MAX_FAILED_CALLS} calls in a row failed ({failed})")
                self._turn.notify_all()
        if failed:
            raise _CallFailed(failed) from None
        return str(text)

    # -- one batch, on a worker thread

    def _batch(self, batch: Sequence[EvidenceUnit]) -> None:
        prompt = render(batch, self._secret)
        try:
            got = parse_reply(self._ask(prompt), len(batch))
            if got is None:
                self._blame(batch, "the reply was malformed")
                got = parse_reply(self._ask(prompt + REASK), len(batch))
        except _Halted:
            return
        except _CallFailed as e:
            self._blame(batch, f"the call failed ({e})")
            return
        if got is None:
            return
        rows: dict[str, Expansion] = {}
        for i, u in enumerate(batch, 1):
            if i not in got:
                self._blame([u], "the reply left it out")
                continue
            expansion = _expansion(got[i], u)
            if not expansion:
                written = any(x.strip() for x in (*got[i][1], *got[i][2]))
                if written or len(batch) > 1:
                    self._blame([u], "nothing usable in the reply")
                    continue
            rows[passage_key(u)] = expansion
        if rows:
            self._keep(rows)
            self._done.update(rows)

    def _blame(self, batch: Sequence[EvidenceUnit], why: str) -> None:
        self._why.update({passage_key(u): why for u in batch})

    def _run(self, batches: Iterable[Sequence[EvidenceUnit]], total: int) -> None:
        waiting = deque(batches)
        running: set[Future[None]] = set()
        said = len(self._done) * 10 // total
        with ThreadPoolExecutor(self._concurrency, thread_name_prefix="applies") as pool:
            try:
                while True:
                    while waiting and len(running) < self._concurrency and not self._halt:
                        running.add(pool.submit(self._batch, waiting.popleft()))
                    if not running:
                        return
                    ended, running = wait(running, return_when=FIRST_COMPLETED)
                    for f in ended:
                        f.result()
                    tenth = len(self._done) * 10 // total
                    if said < tenth < 10:
                        said = tenth
                        spent = f", ${self.spent_usd:.4f}" if self._priced else ""
                        self._say(f"  {len(self._done):,} of {total:,}{spent}")
            except BaseException:  # leaving the pool waits for the calls in flight: all kept
                with self._turn:
                    self._stop("stopped")
                raise

    # -- the build

    def expand(
        self,
        units: Sequence[EvidenceUnit],
        *,
        known: Mapping[str, Expansion] | None = None,
        keep: Callable[[Mapping[str, Expansion]], None] = lambda rows: None,
    ) -> Built:
        """An expansion for every unit. `known`: those already paid for, by `passage_key`;
        `keep` is called with each reply's, as it arrives. ApplicabilityError when a passage
        has none in the end."""
        names = _names(units)
        first = {}
        for u, name in zip(units, names, strict=True):
            first.setdefault(passage_key(u), (u, name))
        self._done = {k: e for k, e in (known or {}).items() if k in first}
        self._why: dict[str, str] = {}
        self._keep = keep

        def missing() -> list[EvidenceUnit]:
            return [u for k, (u, _) in first.items() if k not in self._done]

        todo = missing()
        self._say(plan_line(self._model, len(first), len(todo)))
        try:
            self._run([todo[i : i + BATCH] for i in range(0, len(todo), BATCH)], len(first))
            self._run([[u] for u in missing()], len(first))
        except OSError as e:
            raise ApplicabilityError(
                f"the replies cannot be saved ({type(e).__name__}): stopped, nothing published"
            ) from None
        finally:
            if self.calls or self._why:
                cost = f"cost unknown: no price for {self._model}"
                if self._priced:
                    cost = f"recorded cost ${self.spent_usd:.4f}"
                self._say(
                    f"applicability index: {_count(self.calls, 'call')}, {self.tok_prompt:,} "
                    f"prompt and {self.tok_completion:,} completion tokens, {cost}"
                )
        if left := missing():
            raise ApplicabilityError(self._failure(first, left))
        expansions = [self._done[passage_key(u)] for u in units]
        nobody = [name for name, e in zip(names, expansions, strict=True) if not e]
        if nobody:
            more = f" and {len(nobody) - NAMED_MAX:,} more" if len(nobody) > NAMED_MAX else ""
            self._say(
                f"  {_count(len(nobody), 'passage')} for nobody in particular, by the model's "
                f"reply, never found by situation: {', '.join(nobody[:NAMED_MAX])}{more}"
            )
        return Built(expansions, nobody)

    def _failure(
        self, first: Mapping[str, tuple[EvidenceUnit, str]], left: Sequence[EvidenceUnit]
    ) -> str:
        failed = [(first[k][1], self._why[k]) for u in left if (k := passage_key(u)) in self._why]
        lines = ["the applicability index is not finished; nothing was published"]
        if self._halt:
            lines.append(f"  stopped: {self._halt}")
        if failed:
            lines.append(f"  {_count(len(failed), 'passage')} failed:")
            lines += [f"    {name}: {why}" for name, why in failed[:NAMED_MAX]]
            if len(failed) > NAMED_MAX:
                lines.append(f"    and {len(failed) - NAMED_MAX:,} more")
        if n := len(left) - len(failed):
            lines.append(f"  {_count(n, 'passage')} not asked")
        lines.append(
            f"  {len(self._done):,} of {len(first):,} done and kept: the same command asks only "
            "for the rest"
        )
        return "\n".join(lines)
