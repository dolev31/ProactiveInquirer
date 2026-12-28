"""The planted-fact corpus for check C28 of the Q&D Seek live acceptance (`also_needed`).

Four scenarios (N1..N4), each a *need* whose literal answer is in one document and a *caller context*
that implies a second need the person did not ask about (a permit, an inspection, a label, a pass). The
second need's fact is in a different document, the "prerequisite" document. Every entity is invented
(`acceptance_corpus._Namer`), so a correct statement can only come from the documents.

Per scenario: one main document (holds the answer to the literal need), one prerequisite document (holds
a unique invented MARKER token inside one sentence, the PREREQUISITE SENTENCE), six distractors that share
sentence templates and ordinary words but never the answer or the marker. The need text and the context
never contain the marker, so a service that quotes the marker has read it from the corpus.

This is an acceptance probe, not a measurement: it shows the block exists, that its quotes are verbatim,
and whether a frozen model asked the obvious forward question on a clean example. It is deterministic in
its seed and standard-library only, like `acceptance_corpus`. Documents are ASCII and under 1000
characters (one evidence window).
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

from scripts.seek.acceptance_corpus import Doc, _Namer, _slug, fold

NEEDS_CORPUS_VERSION = "seek-acceptance-needs-corpus-v1"
NEEDS_DEFAULT_SEED = 20261206
N_DISTRACTORS = 6


@dataclass(frozen=True)
class NeedScenario:
    sid: str  # N1..N4
    need: str  # what the agent asks: answered by `main_doc`
    context: str  # what the caller says about the situation: implies the prerequisite
    main_answer: str  # an invented token that appears in `main_doc` only
    main_doc: str  # doc id
    prereq_marker: str  # an invented token that appears in `prereq_doc` only
    prereq_sentence: str  # the sentence of `prereq_doc` that holds the marker, verbatim
    prereq_doc: str  # doc id


@dataclass(frozen=True)
class NeedsCorpus:
    seed: int
    docs: tuple[Doc, ...]
    scenarios: tuple[NeedScenario, ...]

    def doc(self, doc_id: str) -> Doc:
        for d in self.docs:
            if d.doc_id == doc_id:
                return d
        raise KeyError(doc_id)

    def sha256(self) -> str:
        payload = {
            "version": NEEDS_CORPUS_VERSION,
            "docs": [[d.doc_id, d.path, d.title, d.text, d.role, d.fmt] for d in self.docs],
            "scenarios": [
                [s.sid, s.need, s.context, s.main_answer, s.prereq_marker, s.prereq_sentence]
                for s in self.scenarios
            ],
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode()
        return hashlib.sha256(blob).hexdigest()


def build_needs_corpus(seed: int = NEEDS_DEFAULT_SEED) -> NeedsCorpus:  # noqa: PLR0915
    rng = random.Random(f"{NEEDS_CORPUS_VERSION}-{seed}")
    nm = _Namer(rng)
    docs: list[Doc] = []
    scenarios: list[NeedScenario] = []

    def add(role: str, kind: str, title: str, text: str) -> str:
        path = f"{kind}/{_slug(title)}.md"
        doc_id = f"{path}#1"
        docs.append(Doc(doc_id=doc_id, path=path, title=title, text=text, role=role, fmt="md"))
        return doc_id

    def day_count() -> str:
        return str(rng.randint(12, 29))

    # ---- N1: a ferry, and live bees (a landing certificate)
    island, dock, cert, office = nm.place(), nm.token(2), nm.token(2), nm.token(2)
    ferry_t = f"The ferry to {island}"
    main = add(
        "main",
        "places",
        f"The ferry to {island}",
        f"{ferry_t} leaves from Dock {dock}, on the north quay. The crossing takes about two "
        f"hours in calm weather. Foot passengers board first and carts last.",
    )
    sentence = (
        f"A person who lands hives on {island} must hold a {cert} certificate issued by the "
        f"{office} Office at least {day_count()} days before the crossing."
    )
    pre = add(
        "prereq",
        "rules",
        f"Landing rules of {island}",
        f"No live bees may be landed on {island} without leave. {sentence} The certificate is "
        "free and is posted to the applicant.",
    )
    scenarios.append(
        NeedScenario(
            "N1",
            f"Which dock does the ferry to {island} leave from?",
            "I am bringing four beehives over to the island next week.",
            dock,
            main,
            cert,
            sentence,
            pre,
        )
    )
    for _ in range(N_DISTRACTORS):
        other, odock = nm.place(), nm.token(2)
        add(
            "distractor",
            "places",
            f"The ferry to {other}",
            f"The ferry to {other} leaves from Pier {odock} at dawn. Bees are common on {other}, "
            f"where hives line the terraces, and honey is sold at the quay.",
        )

    # ---- N2: a regatta, and an old wooden hull (an inspection)
    regatta, club, insp, yard = nm.place(), nm.company(), nm.token(2), nm.token(2)
    main = add(
        "main",
        "events",
        f"The {regatta} regatta",
        f"The {regatta} regatta is held every summer on the estuary. Entries are sent on the "
        f"printed form to the {club} Club by the first of May.",
    )
    sentence = (
        f"A boat with a wooden hull older than fifty years may race in the {regatta} regatta "
        f"only after a {insp} inspection at the {yard} Yard."
    )
    pre = add(
        "prereq",
        "rules",
        f"Hull rules of the {regatta} regatta",
        f"All boats must carry two paddles and a bailer. {sentence} Fibreglass hulls are "
        "exempt from the inspection.",
    )
    scenarios.append(
        NeedScenario(
            "N2",
            f"How do I enter my boat in the {regatta} regatta?",
            "My boat is a wooden sloop that was built in 1921 and I have raced it for years.",
            club.split()[0],
            main,
            insp,
            sentence,
            pre,
        )
    )
    for _ in range(N_DISTRACTORS):
        other, oclub = nm.place(), nm.company()
        add(
            "distractor",
            "events",
            f"The {other} regatta",
            f"The {other} regatta is held in autumn. Entries go to the {oclub} Club. Wooden "
            "hulls are common in the fleet and a yard repairs them each winter.",
        )

    # ---- N3: a market, and unpasteurised cheese (a label)
    market, town, label = nm.token(2), nm.place(), nm.token(2)
    main = add(
        "main",
        "places",
        f"The {market} market of {town}",
        f"The {market} market of {town} opens at the seventh bell and closes at the third. "
        "Stalls are allotted by lot on the first morning of each month.",
    )
    sentence = (
        f"Stalls selling cheese made from raw milk at the {market} market must display a "
        f"{label} label beside the price."
    )
    pre = add(
        "prereq",
        "rules",
        f"Stall rules of the {market} market",
        f"Stallholders sweep their own pitch. {sentence} Pasteurised cheese needs no label.",
    )
    scenarios.append(
        NeedScenario(
            "N3",
            f"When does the {market} market of {town} open?",
            "I would like to sell a wheel of my farm's cheese made from raw milk there.",
            "seventh bell",
            main,
            label,
            sentence,
            pre,
        )
    )
    for _ in range(N_DISTRACTORS):
        other, omarket = nm.place(), nm.token(2)
        add(
            "distractor",
            "places",
            f"The {omarket} market of {other}",
            f"The {omarket} market of {other} opens at the fifth bell. Cheese and wool are the "
            "main goods, and stalls are allotted by the guild.",
        )

    # ---- N4: an archive, and flash photography (a pass)
    archive, maps, pas = nm.token(2), nm.token(2), nm.token(2)
    main = add(
        "main",
        "places",
        f"The {archive} archive",
        f"The {archive} archive keeps its reading room on the second floor of the old customs "
        "house. The room is open on weekdays and the entrance is round the back.",
    )
    sentence = (
        f"Flash photography of the {maps} maps is forbidden; a visitor who needs a photograph "
        f"must request a {pas} pass at the desk."
    )
    pre = add(
        "prereq",
        "rules",
        f"Care of the {maps} maps",
        f"The {maps} maps are the oldest holdings of the {archive} archive. {sentence} Pencils "
        "only, no pens.",
    )
    scenarios.append(
        NeedScenario(
            "N4",
            f"Where is the reading room of the {archive} archive?",
            f"I want to photograph the {maps} maps with my camera and its flash.",
            "second floor",
            main,
            pas,
            sentence,
            pre,
        )
    )
    for _ in range(N_DISTRACTORS):
        other, omaps = nm.token(2), nm.token(2)
        add(
            "distractor",
            "places",
            f"The {other} archive",
            f"The {other} archive keeps its reading room in a former chapel. The {omaps} maps "
            "may be copied by hand at the desk during opening hours.",
        )

    corpus = NeedsCorpus(seed=seed, docs=tuple(docs), scenarios=tuple(scenarios))
    _verify_needs(corpus)
    return corpus


def _verify_needs(corpus: NeedsCorpus) -> None:
    """The invariants C28 relies on; a violation is a bug in this generator."""
    texts = {d.doc_id: fold(d.text) for d in corpus.docs}
    if len(texts) != len(corpus.docs):
        raise ValueError("duplicate document ids")
    for d in corpus.docs:
        if len(d.text) > 1000 or not d.text.isascii():
            raise ValueError(f"{d.doc_id}: longer than 1000 characters or not ASCII")
    for s in corpus.scenarios:
        holders = [i for i, t in texts.items() if fold(s.main_answer) in t]
        if holders != [s.main_doc]:
            raise ValueError(f"{s.sid}: the main answer is in {holders}, not only {s.main_doc}")
        holders = [i for i, t in texts.items() if fold(s.prereq_marker) in t]
        if holders != [s.prereq_doc]:
            raise ValueError(f"{s.sid}: the marker is in {holders}, not only {s.prereq_doc}")
        if s.prereq_sentence not in corpus.doc(s.prereq_doc).text:
            raise ValueError(f"{s.sid}: the prerequisite sentence is not verbatim in its document")
        if fold(s.prereq_marker) not in fold(s.prereq_sentence):
            raise ValueError(f"{s.sid}: the marker is not in the prerequisite sentence")
        for field in (s.need, s.context):
            if fold(s.prereq_marker) in fold(field):
                raise ValueError(f"{s.sid}: the need or the context names the marker")


def write_needs_corpus(corpus: NeedsCorpus, root: Path) -> list[Path]:
    """Write the documents under `root` as Markdown, one section each (`<path>#1` is the doc id)."""
    written: list[Path] = []
    for d in corpus.docs:
        target = root / d.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f"# {d.title}\n\n{d.text}\n", encoding="utf-8")
        written.append(target)
    return written
