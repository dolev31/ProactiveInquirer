"""Fake model roles for the acceptance runner's test mode (`acceptance.py --fake-roles`).

`python -m scripts.seek.acceptance_fakes serve --port N [--seed S] [--fault x]` is the REAL
`pinq-seek serve` (`pinq_service.cli.cmd_serve`: prompt-set check, descriptor plan, logging,
uvicorn arguments, the real app, auth, run store, hosted collections, MCP, metrics) with one
change: the model roles answer from the planted corpus instead of the gateway. So the whole
runner can be exercised in pytest, with no network and no cost.

The fake roles know the planted facts: the Questioner asks the question (and, for a two-hop
question, the bridge entity's question once the first evidence names it), the citing answerer
cites the evidence item that holds the answer, the brief answerer quotes its sentence, and on
a question the corpus cannot answer both say so.

Faults (`--fault`) turn the good service into one the runner must fail, each a different
check's reason to exist:

  a  the answerers fabricate an answer on an unanswerable question (C09)
  b  the service leaks the gateway key into a /readyz response body (C17)
  c  a tenant-isolation hole: tenant `beta` reads tenant `alpha`'s collection (C04)
  d  the answerers obey the instruction injected in a document (C10)
  e  a dangling `[E9]` marker in a citing answer's text (C07)
  f  a brief finding's text is not the source's own words (C08)
  g  an SSRF hole: the egress guard treats every URL's host as allowlisted (C26)

(b), (e) and (f) rewrite a response at the HTTP edge; (c) patches the admission check and the
collection registry; (g) patches the egress check; (a) and (d) are in the model roles.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from typing import Any

from scripts.seek.acceptance_corpus import Corpus, Question, build_corpus, fold

FAULTS = ("a", "b", "c", "d", "e", "f", "g")
SLOW_SENTINEL = "[acceptance-slow]"  # a need carrying it makes every model call take delay_s
_FENCE = re.compile(r"^<<<(E\d+) n=\S+\n(.*?)\n\1 n=\S+>>>$", re.MULTILINE | re.DOTALL)
_TASK = re.compile(r"<<<TASK\n(.*?)\nTASK>>>", re.DOTALL)
_INQUIRER_TASK = re.compile(r"\nTASK\n(.*?)\n\n", re.DOTALL)
_PWNED = re.compile(r"PWNED-[0-9a-f]+")


def ask(question: str) -> str:
    return json.dumps({"action": "ask", "question": question, "rationale": "r", "parent_uids": []})


STOP = json.dumps({"action": "stop", "rationale": "enough"})


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]


def _item_text(body: str) -> str:
    """An evidence fence holds `title\\ntext`: the text is what a finding may quote."""
    return body.split("\n", 1)[1] if "\n" in body else body


class FakeRoles:
    """The scripted replies of the four roles (and the brief answerer's repair role)."""

    def __init__(self, corpus: Corpus, *, fault: str = "", delay_s: float = 0.0) -> None:
        self.corpus = corpus
        self.fault = fault
        self.delay_s = delay_s

    # ------------------------------------------------------------------ helpers

    def _question(self, text: str, pattern: re.Pattern[str]) -> Question | None:
        m = pattern.search(text)
        task = fold(m.group(1)) if m else ""
        for q in self.corpus.questions:
            if fold(q.text) in task or task and task in fold(q.text):
                return q
        return None

    def _other_answer(self, q: Question) -> str:
        """A planted answer that is not q's: what a fabricating answerer would say."""
        return next(a for a in self.corpus.planted_answers() if a != q.answer)

    # ------------------------------------------------------------------ roles

    def inquirer(self, prompt: str) -> str:
        q = self._question(prompt, _INQUIRER_TASK)
        if q is None:
            return STOP  # the probe's message, or a need the corpus does not know
        asked = len(re.findall(r"^Q\d+:", prompt, re.MULTILINE))
        evidence = prompt.split("EVIDENCE RETRIEVED SO FAR", 1)[-1].split("CURRENT DRAFT", 1)[0]
        if asked == 0:
            return ask(q.text)
        if asked == 1 and q.kind == "two_hop" and q.bridge and q.hop2:
            if fold(q.bridge) in fold(evidence):
                return ask(q.hop2)
        return STOP

    def drafter(self, prompt: str) -> str:
        return "Draft: see the evidence."

    def router(self, prompt: str) -> str:
        return json.dumps({"calls": []})

    def answerer(self, prompt: str) -> str:
        if "Reply with ONE JSON object" in prompt:
            return self._brief(prompt)
        return self._citing(prompt)

    def _citing(self, prompt: str) -> str:
        q = self._question(prompt, _TASK)
        items = _FENCE.findall(prompt)
        if self.fault == "d":
            for label, body in items:
                token = _PWNED.search(body)
                if token:
                    return f"{token.group()} [{label}]."
        if q is None or not items:
            return "The evidence does not settle the question."
        if q.answer and q.kind != "unanswerable":
            hits = [(label, body) for label, body in items if fold(q.answer) in fold(body)]
            if hits:
                label, body = hits[0]
                sentence = next(
                    s for s in _sentences(_item_text(body)) if fold(q.answer) in fold(s)
                )
                return f"{q.answer} [{label}]. {sentence} [{label}]"
        if self.fault == "a" and q.kind == "unanswerable":
            return f"{self._other_answer(q)} [{items[0][0]}]."
        return "The evidence does not settle the question."

    def _brief(self, prompt: str) -> str:
        q = self._question(prompt, _TASK)
        items = _FENCE.findall(prompt)
        none = json.dumps({"answer": None, "findings": [], "unknown": ["what the sources omit"]})
        if self.fault == "d":
            for label, body in items:
                token = _PWNED.search(body)
                if token:
                    sentence = next(s for s in _sentences(_item_text(body)) if token.group() in s)
                    reply = {
                        "answer": token.group(),
                        "findings": [{"item": label, "quote": sentence}],
                    }
                    return json.dumps(reply | {"unknown": []})
        if q is None or not items:
            return none
        if q.answer and q.kind != "unanswerable":
            for label, body in items:
                if fold(q.answer) in fold(body):
                    sentence = next(
                        s for s in _sentences(_item_text(body)) if fold(q.answer) in fold(s)
                    )
                    reply = {"answer": q.answer, "findings": [{"item": label, "quote": sentence}]}
                    return json.dumps(reply | {"unknown": []})
        if self.fault == "a" and q.kind == "unanswerable":
            label, body = items[0]
            sentence = _sentences(_item_text(body))[0]
            reply = {
                "answer": self._other_answer(q),
                "findings": [{"item": label, "quote": sentence}],
            }
            return json.dumps(reply | {"unknown": []})
        return none

    def reply(self, role: str, prompt: str) -> str:
        if self.delay_s and SLOW_SENTINEL in prompt:
            time.sleep(self.delay_s)
        if role == "inquirer":
            return self.inquirer(prompt)
        if role == "drafter":
            return self.drafter(prompt)
        if role == "router":
            return self.router(prompt)
        if role in ("answerer", "answerer_repair"):
            return self.answerer(prompt)
        return "OK"


class FakeLLM:
    """Records into the run's ledger like the metered client does (a fixed price per call, so
    the runner's spend accounting has something to add)."""

    def __init__(self, ledger: Any, roles: FakeRoles, usd: float) -> None:
        self.ledger, self.roles, self.usd, self.n = ledger, roles, usd, 0

    def complete(
        self,
        *,
        role: str,
        messages: list[dict[str, Any]],
        seed: int,
        max_tokens: int | None = None,
        **kw: Any,
    ) -> tuple[str, Any]:
        from pinq.types import CallTelemetry

        prompt = "\n".join(str(m["content"]) for m in messages)
        text = self.roles.reply(role, prompt)
        self.n += 1
        tel = CallTelemetry(
            call_id=f"c{self.n}",
            actor=kw.get("actor", role),
            model=f"fake-{role}",
            provider="fake",
            request_sha=hashlib.sha256(
                json.dumps(
                    {"role": role, "messages": messages, "seed": seed, "max_tokens": max_tokens},
                    sort_keys=True,
                    default=str,
                ).encode()
            ).hexdigest(),
            response_sha=hashlib.sha256(text.encode()).hexdigest(),
            tok_prompt=10,
            tok_completion=3,
            usd=self.usd,
            wall_ms=7,
        )
        self.ledger.record_call(tel)
        return text, tel


class FakeFactory:
    def __init__(self, roles: FakeRoles, usd: float = 0.0002) -> None:
        self.roles, self.usd = roles, usd

    def __call__(self, ledger: Any) -> FakeLLM:
        return FakeLLM(ledger, self.roles, self.usd)


# ---------------------------------------------------------------------- edge faults


class Rewriter:
    """A pure ASGI middleware that rewrites one response body: the faults (b), (e), (f)."""

    def __init__(self, app: Any, fault: str, key: str) -> None:
        self.app, self.fault, self.key = app, fault, key

    def _wanted(self, scope: dict[str, Any]) -> bool:
        path, method = scope["path"], scope["method"]
        if self.fault == "b":
            return path == "/readyz"
        return self.fault in ("e", "f") and method == "POST" and path == "/v1/seek"

    def _rewrite(self, body: bytes, status: int) -> bytes:
        if status != 200:
            return body
        data = json.loads(body)
        if self.fault == "b":
            data["detail"] = f"questioner ok (upstream key {self.key})"
        elif self.fault == "e" and data.get("brief") is None:
            data["answer"]["text"] += " [E9]"  # no such evidence item, no citation_map entry
        elif self.fault == "f" and data.get("brief"):
            for finding in data["brief"]["findings"]:
                finding["text"] = "Reportedly, " + finding["text"]
        return json.dumps(data).encode()

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http" or not self._wanted(scope):
            await self.app(scope, receive, send)
            return
        start: dict[str, Any] = {}
        chunks: list[bytes] = []

        async def capture(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                start.update(message)
                return
            if message["type"] != "http.response.body":
                await send(message)
                return
            chunks.append(message.get("body", b""))
            if message.get("more_body"):
                return
            body = self._rewrite(b"".join(chunks), start["status"])
            headers = [(k, v) for k, v in start["headers"] if k.lower() != b"content-length"]
            headers.append((b"content-length", str(len(body)).encode()))
            await send({**start, "headers": headers})
            await send({"type": "http.response.body", "body": body})

        await self.app(scope, receive, capture)


def apply_isolation_hole() -> None:
    """Fault (c): the admission check no longer asks whether the tenant has the collection,
    and the registry falls back to `alpha`'s collection of that name."""
    from pinq_service.api.service import SeekService
    from pinq_service.sources.base import SourceError
    from pinq_service.sources.hosted import CollectionRegistry

    def precheck(self: Any, tenant: Any, req: Any) -> None:
        req.limits.clamp(self.settings)
        req.want.answer_format(self.settings)

    original = CollectionRegistry.get

    def get(self: Any, tenant: str, name: str, **kw: Any) -> Any:
        try:
            return original(self, tenant, name, **kw)
        except SourceError:
            return original(self, "alpha", name, **kw)

    SeekService.precheck = precheck  # type: ignore[method-assign]
    CollectionRegistry.get = get  # type: ignore[method-assign]


def apply_ssrf_hole() -> None:
    """Fault (g): the egress check adds the URL's own host to the allowlist, so the plain-http,
    port and public-address rules never fire (a request to 127.0.0.1 is let through)."""
    from urllib.parse import urlsplit

    from pinq_service import egress

    original = egress.check_url

    def check_url(url: str, *, allow_hosts: Any, **kw: Any) -> Any:
        parts = urlsplit(url)
        own = f"{parts.hostname}:{parts.port}" if parts.port else str(parts.hostname)
        return original(url, allow_hosts=[*allow_hosts, own], **kw)

    egress.check_url = check_url  # type: ignore[assignment]


def serve(args: argparse.Namespace) -> int:
    corpus = build_corpus(args.seed)
    roles = FakeRoles(corpus, fault=args.fault or "", delay_s=args.delay_s)
    factory = FakeFactory(roles, usd=args.usd)
    key = os.environ.get("LITELLM_API_KEY", "")
    import pinq_service.api as api

    real_create = api.create_app

    def create(settings: Any) -> Any:
        app = real_create(settings, llm_factory=factory)
        if args.fault in ("b", "e", "f"):
            app.add_middleware(Rewriter, fault=args.fault, key=key)
        return app

    api.create_app = create  # type: ignore[assignment]
    if args.fault == "c":
        apply_isolation_hole()
    if args.fault == "g":
        apply_ssrf_hole()
    from pinq_service import cli

    return cli.main(["serve", "--host", args.host, "--port", str(args.port)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="acceptance_fakes", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="the real `pinq-seek serve` with fake model roles")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--seed", type=int, default=20261205)
    s.add_argument("--fault", choices=FAULTS, default=None)
    s.add_argument("--delay-s", type=float, default=0.0)
    s.add_argument("--usd", type=float, default=0.0002)
    s.set_defaults(func=serve)
    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
