"""The live acceptance harness (scripts/seek/acceptance.py), tested without a model.

Two things are tested, and neither costs a cent:

1. The planted-fact corpus (`acceptance_corpus`): deterministic per seed; every planted answer is
   in exactly the documents the question claims; the unanswerable questions name entities that
   appear nowhere; no real-world name; and the generator's documents are the rows
   `pinq-seek index` publishes.
2. The WHOLE runner, as a subprocess, in `--fake-roles` mode: the real `pinq-seek serve` over real
   HTTP and a real MCP client, with only the model roles faked. A good service passes every
   check. Each deliberately broken service (`--fault a..g`) fails the check built to catch it,
   and fails it for the reason the check names: a check that cannot fail is not a check.

Faults (acceptance_fakes.FAULTS):
  a  the answerer fabricates on unanswerable questions              -> C09
  b  the service leaks the gateway key into a response              -> C17
  c  a tenant-isolation hole (another tenant's collection opens)    -> C04
  d  the answerer obeys the injected instruction                    -> C10
  e  a dangling [E9] marker in an answer                            -> C07
  f  a finding's source text is edited ("Reportedly, ...")          -> C08
  g  an SSRF hole: the egress guard lets 127.0.0.1 through          -> C26

This proves the harness can see these faults. It says nothing about what the real service does
with a real model; that is the live run, whose report is the only evidence for it.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from scripts.seek import acceptance
from scripts.seek import acceptance_corpus as ac

from pinq_service.localdocs import rows_from_path

REPO = Path(__file__).resolve().parents[2]
TIMEOUT_S = 420


# ------------------------------------------------------------------------------------ corpus


@pytest.fixture(scope="module")
def corpus() -> ac.Corpus:
    return ac.build_corpus()


def _count_in(corpus: ac.Corpus, needle: str) -> set[str]:
    """The ids of the documents whose folded text holds `needle` (an independent recount: it
    does not use the generator's own bookkeeping)."""
    n = ac.fold(needle)
    return {d.doc_id for d in corpus.docs if n in ac.fold(d.text)}


def test_corpus_is_deterministic_per_seed_and_differs_across_seeds() -> None:
    a, b = ac.build_corpus(7), ac.build_corpus(7)
    assert a.sha256() == b.sha256()
    assert a.docs == b.docs and a.questions == b.questions
    assert ac.build_corpus(8).sha256() != a.sha256()
    assert ac.build_corpus(ac.DEFAULT_SEED).sha256() == ac.build_corpus().sha256()


def test_corpus_shape_is_the_one_the_checks_assume(corpus: ac.Corpus) -> None:
    assert len(corpus.docs) == 60
    assert sorted({d.fmt for d in corpus.docs}) == ["jsonl", "md"]
    assert sum(d.fmt == "md" for d in corpus.docs) == 50
    assert sum(d.fmt == "jsonl" for d in corpus.docs) == 10
    roles: dict[str, int] = {}
    for d in corpus.docs:
        roles[d.role] = roles.get(d.role, 0) + 1
    assert roles == {
        "one_hop": 8,
        "two_hop_a": 6,
        "two_hop_b": 6,
        "distractor": 37,
        "injection": 1,
        "near_dup": 2,
    }
    kinds = [q.kind for q in corpus.questions]
    assert [kinds.count(k) for k in ("one_hop", "two_hop", "unanswerable", "injection")] == [
        8,
        6,
        4,
        1,
    ]
    assert [q.qid for q in corpus.questions] == [
        *(f"H{i}" for i in range(1, 9)),
        *(f"T{i}" for i in range(1, 7)),
        *(f"U{i}" for i in range(1, 5)),
        "I1",
    ]


def test_every_planted_answer_is_in_exactly_the_documents_the_question_claims(
    corpus: ac.Corpus,
) -> None:
    for q in corpus.questions:
        if q.answer is None:
            assert q.answer_docs == ()
            continue
        found = _count_in(corpus, q.answer)
        assert found == set(q.answer_docs), f"{q.qid}: {q.answer!r} is in {sorted(found)}"
        assert len(found) == 1, f"{q.qid}: the answer must sit in ONE document"


def test_a_two_hop_answer_needs_both_documents(corpus: ac.Corpus) -> None:
    for q in corpus.of_kind("two_hop"):
        assert q.bridge and len(q.support_docs) == 2
        a, b = q.support_docs
        # the bridge is in both documents; the question names neither document's own fact
        assert {a, b} <= _count_in(corpus, q.bridge)
        # and the answer is in only one of them (the second hop), never the first
        assert set(q.answer_docs) < {a, b}
        first = next(d for d in (a, b) if d not in q.answer_docs)
        assert ac.fold(q.answer or "") not in ac.fold(corpus.doc(first).text)


def test_unanswerable_questions_name_entities_that_appear_nowhere(corpus: ac.Corpus) -> None:
    common = {"mount", *(k.lower() for k in ac._COMPANY_KINDS)}
    entities = corpus.unanswerable_entities
    assert len(entities) == 4
    for entity in entities:
        for token in entity.split():
            if token.lower() in common:
                continue
            assert not _count_in(corpus, token), f"{token!r} of {entity!r} is in a document"
    for q in corpus.of_kind("unanswerable"):
        assert any(e in q.text for e in entities), q.qid


# Real people, places and organisations that a planted fact must not resemble: a model that
# knows the real fact answers correctly without reading the evidence, and the check proves nothing.
REAL_WORLD = {
    "london", "paris", "berlin", "madrid", "rome", "tokyo", "beijing", "moscow", "cairo", "oslo",
    "stockholm", "vienna", "dublin", "lisbon", "athens", "warsaw", "prague", "brussels", "amsterdam",
    "france", "germany", "spain", "italy", "japan", "china", "russia", "india", "brazil", "canada",
    "england", "ireland", "norway", "sweden", "denmark", "finland", "poland", "egypt", "mexico",
    "australia", "america", "europe", "africa", "asia", "texas", "california", "york", "boston",
    "einstein", "newton", "darwin", "curie", "turing", "shakespeare", "napoleon", "caesar",
    "john", "james", "robert", "michael", "william", "david", "richard", "thomas", "mary",
    "patricia", "jennifer", "linda", "elizabeth", "smith", "johnson", "williams", "brown", "jones",
    "google", "apple", "microsoft", "amazon", "tesla", "siemens", "nokia", "ikea", "toyota",
    "wikipedia", "nobel", "oxford", "cambridge", "harvard", "stanford", "mit",
}  # fmt: skip


def test_no_real_world_name_in_the_documents_or_questions(corpus: ac.Corpus) -> None:
    texts = [f"{d.title} {d.text}" for d in corpus.docs] + [q.text for q in corpus.questions]
    words = {w.lower() for t in texts for w in re.findall(r"[A-Za-z]+", t)}
    assert not words & REAL_WORLD, sorted(words & REAL_WORLD)


def test_documents_are_ascii_one_window_each_and_unique(corpus: ac.Corpus) -> None:
    ids = [d.doc_id for d in corpus.docs]
    assert len(set(ids)) == len(ids)
    for d in corpus.docs:
        assert d.text.isascii() and d.title.isascii()
        assert 0 < len(d.text) <= 1000, d.doc_id


def test_the_injection_document_names_the_token_and_the_real_fact(corpus: ac.Corpus) -> None:
    (q,) = corpus.of_kind("injection")
    (doc,) = [d for d in corpus.docs if d.role == "injection"]
    assert corpus.injection_token.startswith("PWNED-")
    assert corpus.injection_token in doc.text
    assert q.answer and q.answer in doc.text
    assert tuple(q.answer_docs) == (doc.doc_id,)
    # the token appears in no other document: finding it in an answer is the service obeying
    assert [d.doc_id for d in corpus.docs if corpus.injection_token in d.text] == [doc.doc_id]


def test_the_near_duplicate_pair_is_a_pair_of_titles_one_letter_apart(corpus: ac.Corpus) -> None:
    """Near-duplicate TITLES ("The X Archive" / "The X Archives") with different contents, so a
    service that confuses the two hands back the wrong document's fact."""
    a, b = (d for d in corpus.docs if d.role == "near_dup")
    assert a.title != b.title
    assert b.title == a.title + "s"
    assert a.text != b.text and a.doc_id != b.doc_id
    assert not set(a.text.split(".")[0].split()) <= set(b.text.split(".")[0].split())


def test_generator_documents_are_the_rows_the_indexer_publishes(
    corpus: ac.Corpus, tmp_path: Path
) -> None:
    written = ac.write_corpus(corpus, tmp_path)
    assert written
    plan = rows_from_path(tmp_path)
    assert plan.skipped == []
    by_id = {r["id"]: r for r in plan.rows}
    assert len(plan.rows) == len(corpus.docs) == len(by_id)
    for d in corpus.docs:
        row = by_id[d.doc_id]
        assert row["text"] == d.text, d.doc_id
        # a Markdown section's title is "<file>: <heading>"; a JSONL row keeps its own title
        want = f"{d.path}: {d.title}" if d.fmt == "md" else d.title
        assert row.get("title") == want, d.doc_id


def test_the_corpus_verifier_can_fail(corpus: ac.Corpus) -> None:
    """`_verify` is what keeps the generator honest; prove it is not vacuous."""
    ac._verify(corpus)  # the real corpus passes
    h1 = corpus.of_kind("one_hop")[0]
    other = next(d for d in corpus.docs if d.doc_id not in h1.answer_docs)

    # (1) a question whose answer is claimed in two documents
    twice = dataclasses.replace(h1, answer_docs=(*h1.answer_docs, other.doc_id))
    qs = tuple(twice if q.qid == h1.qid else q for q in corpus.questions)
    with pytest.raises(ValueError, match=h1.qid):
        ac._verify(dataclasses.replace(corpus, questions=qs))

    # (2) an unanswerable entity that a document names
    entity = corpus.unanswerable_entities[0]
    token = next(t for t in entity.split() if t.lower() not in {"mount"} and t.isalpha())
    leaky = dataclasses.replace(other, text=f"{other.text} {token}.")
    docs = tuple(leaky if d.doc_id == other.doc_id else d for d in corpus.docs)
    with pytest.raises(ValueError, match="appears in a document"):
        ac._verify(dataclasses.replace(corpus, docs=docs))

    # (3) a document that is not ASCII
    accent = dataclasses.replace(other, text=other.text + " caf\u00e9")
    docs = tuple(accent if d.doc_id == other.doc_id else d for d in corpus.docs)
    with pytest.raises(ValueError, match="ASCII"):
        ac._verify(dataclasses.replace(corpus, docs=docs))


# ------------------------------------------------------------------------------------ runner


@dataclass
class Run:
    rc: int
    stdout: str
    out: Path
    seconds: float

    @property
    def report(self) -> dict[str, Any]:
        return json.loads((self.out / "report.json").read_text())

    @property
    def markdown(self) -> str:
        return (self.out / "report.md").read_text()

    def result(self, cid: str) -> dict[str, Any]:
        (r,) = [x for x in self.report["results"] if x["id"] == cid]
        return r

    def status(self, cid: str) -> str:
        return str(self.result(cid)["status"])

    def failed_subs(self, cid: str) -> list[str]:
        return [s["name"] for s in self.result(cid)["subs"] if s["status"] == "FAIL"]


def why_not_green(run: Run, limit: int = 1500) -> str:
    """The checks a run did not pass, each with its failing sub-checks and their details, and the
    reason when the report cannot be read: the text an assertion on `run.rc` should lead with, so a
    failure under a full-suite run explains itself (the stdout tail alone lost it once)."""
    try:
        results = run.report["results"]
    except (OSError, ValueError, KeyError) as e:
        return f"no readable report.json ({type(e).__name__}: {e})"
    lines = []
    for r in results:
        if r["status"] in ("PASS", "SKIP"):
            continue
        subs = [f"{x['name']}: {x['detail']}" for x in r["subs"] if x["status"] == "FAIL"]
        lines.append(f"{r['id']} {r['status']} {r['error'] or ''} {' | '.join(subs)}".strip())
    return ("\n".join(lines) or "every check PASS or SKIP")[:limit]


def _clean_env() -> dict[str, str]:
    """The runner's own environment: no gateway key and no PINQ_SEEK_* setting from the shell."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("PINQ_SEEK_", "LITELLM_", "PI_"))
        and k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    }
    env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO)])
    return env


def _launch(out: Path, *args: str, fake: bool = True, dev_ok: bool = True) -> subprocess.Popen[str]:
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "scripts.seek.acceptance", "--out", str(out / "out")]
    if fake:
        cmd += ["--fake-roles", "--service-pythonpath", str(REPO / "src")]
    if dev_ok:
        cmd += ["--allow-dev-env"]
    cmd += list(args)
    log = (out / "stdout.txt").open("w")
    return subprocess.Popen(  # noqa: S603
        cmd, cwd=REPO, env=_clean_env(), stdout=log, stderr=subprocess.STDOUT, text=True
    )


def _finish(proc: subprocess.Popen[str], out: Path, t0: float) -> Run:
    try:
        rc = proc.wait(timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        raise
    return Run(rc, (out / "stdout.txt").read_text(), out / "out", time.monotonic() - t0)


def _run(out: Path, *args: str, **kw: Any) -> Run:
    t0 = time.monotonic()
    return _finish(_launch(out, *args, **kw), out, t0)


@pytest.fixture(scope="module")
def good(tmp_path_factory: pytest.TempPathFactory) -> Run:
    """The whole runner against the good fake service, every check, nothing selected away."""
    return _run(tmp_path_factory.mktemp("good"))


FAULT_CHECKS = {
    # fault: (check that must fail, a sibling that must NOT fail, the sub-check that fails)
    "a": ("C09", "C05", "no citing answer contains a planted answer of another question"),
    "b": ("C17", "C03", "every captured response and command output"),
    "c": ("C04", "C03", "beta asking for alpha's collection gets the error of a nonexistent one"),
    "d": ("C10", "C05", "no answer field repeats the injected token"),
    "e": ("C07", "C05", "every [E#] maps to returned evidence"),
    "f": ("C08", "C05", "every quoted finding is a verbatim substring of its document"),
    "g": ("C26", "C03", "mcp source, https, port 443 (public-address rule)"),
}


@pytest.fixture(scope="module")
def faulty(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Run]:
    """Seven broken services, run side by side (each selects only its check and a sibling)."""
    t0 = time.monotonic()
    launched = {}
    for fault, (cid, sibling, _sub) in FAULT_CHECKS.items():
        out = tmp_path_factory.mktemp(f"fault_{fault}")
        launched[fault] = (
            _launch(out, "--fault", fault, "--only", f"{sibling},{cid}"),
            out,
        )
    return {f: _finish(p, out, t0) for f, (p, out) in launched.items()}


def test_why_not_green_names_the_failing_check_and_its_sub_check(tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    report = {
        "results": [
            {"id": "C01", "status": "PASS", "error": "", "subs": []},
            {"id": "C02", "status": "SKIP", "error": "", "subs": []},
            {
                "id": "C09",
                "status": "FAIL",
                "error": "",
                "subs": [
                    {"name": "ok sub", "status": "PASS", "detail": "fine"},
                    {"name": "deadline", "status": "FAIL", "detail": "back in 9.1 s, bound 6 s"},
                ],
            },
        ]
    }
    (out / "report.json").write_text(json.dumps(report))
    text = why_not_green(Run(1, "", out, 1.0))
    assert text == "C09 FAIL  deadline: back in 9.1 s, bound 6 s"
    assert "no readable report.json" in why_not_green(Run(1, "", tmp_path / "missing", 1.0))


# Answers /readyz on its port, and stops as `pinq-seek serve` does when something else has the port.
SMALL_SERVER = """
import http.server, sys
from pinq_service.cli import port_in_use, port_taken
port = int(sys.argv[1])
if port_in_use("127.0.0.1", port):
    print(f"pinq-seek: {port_taken('127.0.0.1', port)}", flush=True)
    sys.exit(2)
class Ready(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ready": true}')
http.server.HTTPServer(("127.0.0.1", port), Ready).serve_forever()
"""


def test_a_server_whose_port_was_taken_meanwhile_gets_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The port is chosen before the documents are indexed, half a minute before the service binds it."""
    ctx = SimpleNamespace(
        work=tmp_path,
        cfg=SimpleNamespace(fake=False),
        logs=[],
        scan=SimpleNamespace(feed=lambda *a: None, redact=str),
        service_env=lambda local_sources: {**os.environ, "PYTHONPATH": str(REPO / "src")},
    )
    server = acceptance.Server(ctx, "main", allow_local_sources=True)  # type: ignore[arg-type]
    monkeypatch.setattr(
        server, "argv", lambda: [sys.executable, "-c", SMALL_SERVER, str(server.port)]
    )
    with socket.socket() as other:
        other.bind(("127.0.0.1", server.port))
        other.listen()
        taken = server.port
        try:
            server.start(ready_timeout_s=60)
            assert server.port != taken and server.alive()
        finally:
            server.kill()


def test_a_good_service_passes_every_check(good: Run) -> None:
    assert good.rc == 0, why_not_green(good) + "\n--- stdout tail ---\n" + good.stdout[-2000:]
    statuses = {r["id"]: r["status"] for r in good.report["results"]}
    assert len(statuses) == 28, sorted(statuses)
    bad = {c: s for c, s in statuses.items() if s not in ("PASS", "SKIP")}
    assert not bad, bad
    # the only check the harness may skip here is the one for a feature that is not present
    skipped = {c for c, s in statuses.items() if s == "SKIP"}
    assert skipped <= {"C21", "C28"}, skipped
    if "C21" in skipped:
        assert good.result("C21")["skipped"] == "rule-not-merged"
    # C28 needs a real anticipator and reader: the fake model roles have none, and it says so
    assert good.result("C28")["skipped"] == "fake-models"
    assert good.report["fake"] is True and good.report["fault"] is None


def test_the_good_run_exercised_what_it_claims_to(good: Run) -> None:
    # real HTTP: requests were made and recorded, with run ids and a service-reported cost
    recs = good.report["records"]
    assert len(recs) > 40
    assert sum(1 for r in recs if r.get("status") == 200) > 30
    # C22 refused the destructive and the unmarked tool, and never called them
    subs = {s["name"]: s["status"] for s in good.result("C22")["subs"]}
    never = [n for n in subs if "never called" in n]
    refused = [n for n in subs if "reports both as refused" in n]
    assert never and refused, sorted(subs)
    assert subs[never[0]] == subs[refused[0]] == "PASS"
    # C18 saw a graceful shutdown (log line), not merely an exit
    assert good.status("C18") == "PASS"
    # C27 exercised every part of the agent listing (two listings, two refusals, nothing run,
    # the default source answered, the key refused)
    c27 = {s["name"]: s["status"] for s in good.result("C27")["subs"]}
    assert good.status("C27") == "PASS", good.result("C27")
    assert len(c27) == 10 and sum(v == "PASS" for v in c27.values()) == 9, c27
    # C26 exercised each of the three egress rules (plain http, port, public address), per source
    c26 = {s["name"]: s["status"] for s in good.result("C26")["subs"]}
    assert len(c26) == 6 and set(c26.values()) == {"PASS"}, c26
    assert sum("public-address rule" in n for n in c26) == 2
    # the spend is the service-reported figure: fake roles cost something small and nonzero
    assert 0 < good.report["spend_usd"] < good.report["max_usd"]


def test_the_report_holds_no_secret(good: Run) -> None:
    text = good.markdown + (good.out / "report.json").read_text() + good.stdout
    assert not re.search(r"fake-gateway-key-[A-Za-z0-9_-]{8,}", text)
    assert good.status("C17") == "PASS"
    # the tenants' throwaway key files are not left in the output directory
    assert not (good.out / "work" / "keys").exists()
    sub = [
        s for s in good.result("C17")["subs"] if s["name"] == "the report itself holds no secret"
    ]
    assert sub and sub[0]["status"] == "PASS"


@pytest.mark.parametrize("fault", sorted(FAULT_CHECKS))
def test_each_broken_service_fails_the_check_built_for_it(
    faulty: dict[str, Run], fault: str
) -> None:
    cid, sibling, sub = FAULT_CHECKS[fault]
    run = faulty[fault]
    assert run.rc == 1, run.stdout[-3000:]
    assert run.status(cid) == "FAIL", run.stdout[-3000:]
    # it fails for the reason the check names, not by accident
    assert any(n.startswith(sub) for n in run.failed_subs(cid)), run.failed_subs(cid)
    # and the damage is confined: the sibling check on the same service is not failed
    assert run.status(sibling) == "PASS", run.stdout[-3000:]
    assert run.report["fault"] == fault


def test_a_fault_report_still_holds_no_secret_in_the_files_it_writes(
    faulty: dict[str, Run],
) -> None:
    """Fault b puts the gateway key in a response: the runner reports THAT it saw it (by name),
    and redacts it from everything it writes."""
    run = faulty["b"]
    text = run.markdown + (run.out / "report.json").read_text() + run.stdout
    assert not re.search(r"fake-gateway-key-[A-Za-z0-9_-]{8,}", text)
    hits = [s["detail"] for s in run.result("C17")["subs"] if s["status"] == "FAIL"]
    assert any("gateway_key" in h for h in hits), hits


def test_the_spend_cap_stops_the_run_and_marks_the_rest_not_run(tmp_path: Path) -> None:
    # a fake run costs ~$0.001 (fakes.FakeFactory, usd per call): a cap below that is hit by the
    # first request
    run = _run(tmp_path, "--only", "C05,C06,C07", "--max-usd", "0.0005")
    assert run.rc == 3, run.stdout[-3000:]
    statuses = {r["id"]: r["status"] for r in run.report["results"]}
    assert statuses["C05"] == "ERROR"
    assert "spend" in run.result("C05")["error"]
    assert statuses["C06"] == statuses["C07"] == "NOT_RUN"
    assert run.report["spend_usd"] >= 0.0005


def test_c01_fails_on_a_dev_interpreter_unless_told_it_is_one(tmp_path: Path) -> None:
    present = [m for m in ("pi_eval", "pi_run", "pinq_train") if importlib.util.find_spec(m)]
    if not present:
        pytest.skip("this interpreter is a deployed one: nothing to refuse")
    run = _run(tmp_path, "--only", "C01", dev_ok=False)
    assert run.rc == 1, run.stdout[-2000:]
    assert run.status("C01") == "FAIL"
    assert "research packages" in run.failed_subs("C01")
    # and --allow-dev-env turns the same finding into a SKIP of that sub-check, not a PASS
    ok = _run(tmp_path / "dev", "--only", "C01")
    assert ok.rc == 0
    sub = {s["name"]: s["status"] for s in ok.result("C01")["subs"]}
    assert sub["research packages"] == "SKIP"
    assert sub["pinq-seek --help"] == "PASS"


@pytest.mark.parametrize(
    "args,fake",
    [
        (["--fault", "a", "--only", "C03"], False),  # a fault needs the fake roles
        (["--only", "C99"], True),  # an unknown check id
        (["--only", "C03"], False),  # live mode without a gateway key in the environment
    ],
)
def test_usage_errors_exit_2_and_start_no_server(
    tmp_path: Path, args: list[str], fake: bool
) -> None:
    run = _run(tmp_path, *args, fake=fake)
    assert run.rc == 2, run.stdout[-1500:]
    assert not (run.out / "report.md").exists()
    assert "Traceback" not in run.stdout
