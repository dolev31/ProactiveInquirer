"""An OpenAI-compatible gateway on a loopback port, with scripted replies: enough of one for a real
`pinq-seek` process to become ready and answer a request, with no model and no cost."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

ASK = {"action": "ask", "question": "Who is on call?", "rationale": "r", "parent_uids": []}
STOP = {"action": "stop", "rationale": "enough"}
ANSWER = "Marit Solberg is on call [E1]."


class FakeGateway:
    def __init__(self, models: list[str], key: str, *, key_header: str = "") -> None:
        self.models, self.key, self.key_header = models, key, key_header
        self.asked = 0
        self.url = ""
        self.listings = self.completions = 0  # requests answered or refused, by kind
        self.listing_status = self.completion_status = 200  # another: refuse with it

    def authorized(self, headers: Any) -> bool:
        if self.key_header:
            return headers.get(self.key_header) == self.key
        return headers.get("Authorization") == f"Bearer {self.key}"

    def reply(self, body: dict[str, Any]) -> str:
        prompt = "\n".join(str(m["content"]) for m in body["messages"])
        if "Reply with exactly this JSON" in prompt or "single word OK" in prompt:
            return json.dumps(STOP) if "JSON" in prompt else "OK"
        if "describe the cases it applies to" in prompt:  # the applicability index's writer
            n = prompt.count("<<<P") - prompt.count('"<<<P#')
            entry = {"organisation": "", "applies_when": ["on duty"], "said_as": ["my shift"]}
            return json.dumps({"passages": [{"n": i, **entry} for i in range(1, n + 1)]})
        if '"searches"' in prompt:  # the dossier's planner
            return json.dumps({"searches": [ASK["question"]]})  # the request in other words
        if '"settled"' in prompt:  # the dossier's assessor
            verdict = {"passage": "E1", "verdict": "answers", "do": "Call Marit Solberg."}
            quote = "Marit Solberg is on call for the Pelican service."
            reply = {"passages": [verdict | {"quote": quote}], "answer": ANSWER, "missing": []}
            return json.dumps(reply | {"settled": True})
        if body.get("response_format"):  # the Questioner: one question, then stop, per run
            self.asked += 1
            return json.dumps(ASK if self.asked % 2 else STOP)
        return ANSWER if "<<<E1 n=" in prompt else "Draft: the rota names Marit Solberg."


@contextmanager
def fake_gateway(models: list[str], key: str, *, key_header: str = "") -> Iterator[FakeGateway]:
    gw = FakeGateway(models, key, key_header=key_header)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: Any) -> None:
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _refused(self) -> bool:
            if gw.authorized(self.headers):
                return False
            self._send(401, {"error": {"message": "invalid key"}})
            return True

        def do_GET(self) -> None:
            gw.listings += 1
            if gw.listing_status != 200:
                self._send(gw.listing_status, {"error": {"message": "no listing"}})
            elif not self._refused():
                self._send(200, {"data": [{"id": m} for m in gw.models]})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            gw.completions += 1
            if gw.completion_status != 200:
                self._send(gw.completion_status, {"error": {"message": "no completion"}})
                return
            if self._refused():
                return
            if body["model"] not in gw.models:
                self._send(404, {"error": {"message": "no such model"}})
                return
            message = {"role": "assistant", "content": gw.reply(body)}
            self._send(
                200,
                {
                    "id": "x",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35},
                },
            )

        def log_message(self, *a: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    gw.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield gw
    finally:
        server.shutdown()
