"""Gate 3: one BM25 index over the UNION of a suite's per-task pools (`gate.py --corpus union`).

The trained Questioner's advantage was measured on per-task pools of 10-20 paragraphs. A
product searches one large shared corpus. This index is that load, built from the paper's own
data so the runs stay scorable: the union of every per-task pool of the plan's split
(musique test: 212 tasks, 4,234 paragraphs; strategyqa 581 / 11,620; wiki2 3,080 / 30,800),
indexed ONCE and searched by every task.

THE UIDS ARE THE RESEARCH UIDS, UNCHANGED. Each hit is a research EvidenceUnit of some task's
pool (`suite.units(tid)`, uid `(corpus_id, "<task>:<idx>", span)`), so `pi score` matches it to
gold exactly as in the per-task regime, and a paragraph from another task's pool is simply a
distractor that no gold node of the asking task names.

DUPLICATES ARE ONE DOCUMENT. The per-task pools overlap heavily (measured 2026-11-24 over the
test splits: musique 4,234 units / 2,650 distinct, strategyqa 11,620 / 6,596, wiki2 30,800 /
17,257). Indexed as-is, the copies of one paragraph tie on score and fill several of the k
slots with the same text, and idf would count one paragraph many times. So paragraphs whose
(title, text) agree after `norm` (lowercased, whitespace collapsed; the rule of
`pi_eval.build.shared_pool_build.dedupe`) form one GROUP, indexed once by its canonical member
(first occurrence, tasks in id order, paragraphs in pool order). A hit on a group is handed to
the asking task as ITS OWN member when its pool has one (so its gold, keyed by its own uid,
matches), else as the canonical member. That choice changes which uid stands for a text the
retriever already ranked; it never changes the ranking (group members tokenize identically,
so they score identically). A task whose own pool holds two members of one group gets the
first, as a closed-pool BM25 would rank it first on the uid tie-break. The ranking itself is
`BM25Retriever`'s over the canonical members: same formula, same tie-break by uid, nothing
for a query that matches nothing. It is computed by `pinq_service.bm25.BM25PostingsRetriever`,
which returns BM25Retriever's results bit for bit from postings: a few ms per query on the
frames union, where the full scan held the GIL for about 1.5 s.

This differs from the `*_shared` suites (pi_eval.build.shared_pool_build, the shared
pool) on purpose: those cover Table 2's 200-task cohort and REMAP gold onto the deduplicated
pool; this covers the whole split and leaves gold untouched.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from pinq.types import EvidenceUnit
from pinq_service.bm25 import BM25PostingsRetriever

UNION_VERSION = "union-v1"  # the dedup rule and the own-copy rule; in run identity


def norm(s: str) -> str:
    """Lowercase, whitespace collapsed and stripped (shared_pool_build.norm)."""
    return " ".join(str(s).lower().split())


def _key(u: EvidenceUnit) -> tuple[str, str]:
    return (norm(u.title), norm(u.text))


@dataclass(frozen=True)
class UnionIndex:
    """The union of the pools of `tasks`, deduplicated into groups, one BM25 index over the
    groups' canonical members. Read-only after `build`: every task's retriever shares it."""

    corpus_id: str
    corpus_hash: str
    tasks: tuple[str, ...]
    groups: tuple[tuple[EvidenceUnit, ...], ...]  # members; [0] is the canonical one
    sha: str
    _group_of: Mapping[str, int] = field(repr=False)  # canonical uid -> group index
    _own: Mapping[str, Mapping[int, EvidenceUnit]] = field(repr=False)  # task -> group -> unit
    _bm25: BM25PostingsRetriever = field(repr=False)

    @classmethod
    def build(cls, suite: Any, task_ids: Iterable[str]) -> UnionIndex:
        tasks = tuple(sorted(str(t) for t in task_ids))
        if len(set(tasks)) != len(tasks):
            raise ValueError("a task id occurs twice in the union's task list")
        first: dict[tuple[str, str], int] = {}
        members: list[list[EvidenceUnit]] = []
        own: dict[str, dict[int, EvidenceUnit]] = {}
        seen: set[str] = set()
        for tid in tasks:
            mine: dict[int, EvidenceUnit] = {}
            for u in suite.units(tid):
                if u.uid in seen:
                    raise ValueError(f"uid {u.uid} of task {tid} is in two pools")
                seen.add(u.uid)
                g = first.setdefault(_key(u), len(members))
                if g == len(members):
                    members.append([])
                members[g].append(u)
                mine.setdefault(g, u)  # the task's first member of the group
            own[tid] = mine
        groups = tuple(tuple(m) for m in members)
        canonical = [g[0] for g in groups]
        blob = UNION_VERSION + "\n" + "\n".join(" ".join(u.uid for u in g) for g in groups)
        return cls(
            corpus_id=str(suite.corpus_id),
            corpus_hash=str(suite.corpus_hash),
            tasks=tasks,
            groups=groups,
            sha=hashlib.sha256(blob.encode()).hexdigest(),
            _group_of={u.uid: i for i, u in enumerate(canonical)},
            _own=own,
            _bm25=BM25PostingsRetriever(
                canonical, corpus_id=str(suite.corpus_id), corpus_hash=str(suite.corpus_hash)
            ),
        )

    @property
    def n_units(self) -> int:
        return sum(len(g) for g in self.groups)

    @property
    def n_distinct(self) -> int:
        return len(self.groups)

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    def describe(self) -> dict[str, Any]:
        return {
            "version": UNION_VERSION,
            "sha": self.sha,
            "tasks": self.n_tasks,
            "units": self.n_units,
            "distinct": self.n_distinct,
        }

    def search(self, task_id: str, query: str, k: int) -> tuple[EvidenceUnit, ...]:
        own = self._own[task_id]
        out = []
        for hit in self._bm25.search(query, k):
            g = self._group_of[hit.uid]
            out.append(replace(own.get(g, self.groups[g][0]), score=hit.score))
        return tuple(out)

    def for_task(self, task_id: str) -> UnionRetriever:
        if task_id not in self._own:
            raise KeyError(f"task {task_id} is not in the union (its split's pools)")
        return UnionRetriever(self, task_id)


@dataclass(frozen=True)
class UnionRetriever:
    """A Retriever (corpus_id, corpus_hash, search) over the union, for one asking task."""

    index: UnionIndex
    task_id: str

    @property
    def corpus_id(self) -> str:
        return self.index.corpus_id

    @property
    def corpus_hash(self) -> str:
        return self.index.corpus_hash

    def search(self, query: str, k: int) -> Sequence[EvidenceUnit]:
        return self.index.search(self.task_id, query, k)
