"""The digest of the `evidence` result format: which passages of the run's pack the caller
gets, and in what order (docs/SEEK_EVIDENCE_FORMAT.md, "What it returns").

Pure: a function of the response's evidence, the trail and the operator's bound. It invents no
order and no judgment. The pack is a set (canonically sorted by passage id, which is not an
order of anything the caller can use), so the digest uses the two orders the run itself
recorded: the trail's (a passage belongs to the first question that found it, `TrailOut.
new_evidence_ids`) and, within a question, the order the search returned the passages in.

Under the bound, passages are ADMITTED in rank order across the trail (rank 0 of every
question, then rank 1 of every question, ...; the way the Resolver merges the calls of one
question) and admission stops at the first passage that does not fit: a prefix of one
priority order, never a pick of whatever is short enough, and never a partial passage. The
admitted passages are then LISTED in trail order. Nothing here reads what a passage says, so
what is left out is decided by the two recorded orders and the bound only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from pinq_service.models import EvidenceOut, TrailOut


@dataclass(frozen=True)
class Digest:
    """`items`: the admitted passages in trail order, then retrieval order. `available` and
    `chars_available`: the pack's size (passages, characters of passage text)."""

    items: tuple[EvidenceOut, ...]
    available: int
    chars_available: int

    @property
    def chars_returned(self) -> int:
        return sum(len(e.text) for e in self.items)


def question_order(
    evidence: Sequence[EvidenceOut], trail: Sequence[TrailOut]
) -> list[list[EvidenceOut]]:
    """The pack grouped by trail entry, each group in the order the search returned it. A
    passage the trail lists under two entries belongs to the first; a pack member no entry
    lists (its `found_by_question` names the entry) follows that entry's own passages, in
    the pack's order; one whose entry does not exist is appended to the last."""
    by_id = {e.id: e for e in evidence}
    if not trail:  # a pack with no trail (never in a run): one group, the pack's order
        return [list(evidence)] if evidence else []
    groups: list[list[EvidenceOut]] = [[] for _ in trail]
    placed: set[str] = set()
    for group, entry in zip(groups, trail, strict=True):
        for uid in entry.new_evidence_ids:
            if uid in by_id and uid not in placed:
                placed.add(uid)
                group.append(by_id[uid])
    position = {entry.index: i for i, entry in enumerate(trail)}
    for e in evidence:
        if e.id not in placed:
            groups[position.get(e.found_by_question, len(groups) - 1)].append(e)
    return groups


def digest_evidence(
    evidence: Sequence[EvidenceOut], trail: Sequence[TrailOut], budget_chars: int
) -> Digest:
    """The digest of `evidence` (the run's pack, in any order) under `budget_chars` characters
    of passage text (module docstring)."""
    groups = question_order(evidence, trail)
    used = 0
    admitted: set[str] = set()
    longest = max((len(g) for g in groups), default=0)
    refused = False
    for rank in range(longest):
        for group in groups:
            if rank >= len(group):
                continue
            passage = group[rank]
            if used + len(passage.text) > budget_chars:
                refused = True
                break
            used += len(passage.text)
            admitted.add(passage.id)
        if refused:
            break
    items = tuple(e for group in groups for e in group if e.id in admitted)
    return Digest(
        items=items,
        available=len(evidence),
        chars_available=sum(len(e.text) for e in evidence),
    )
