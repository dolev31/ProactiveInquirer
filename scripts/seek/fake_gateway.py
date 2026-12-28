"""A stand-in OpenAI-compatible gateway with rule-based replies for every model role, so that the
image can be smoke-tested with no model, no key of value and no cost (`docker_smoke.sh
--fake-gateway`). Standard library only and one file: the smoke script runs it inside the image
under test with `python -c`. It shows that the plumbing works and says nothing about quality.

    FAKE_GATEWAY_KEY=... python scripts/seek/fake_gateway.py --host 0.0.0.0 --port 8000

`--delay-s` holds each chat reply back that long, for a load run (`load.py`): the service then has
as many model calls in flight as it would with a real gateway, at no cost.

`/v1/models` lists the gateway profile's models (and FAKE_GATEWAY_MODELS, comma-separated; a name with
`=<path>` is a trained adapter, and the path is its `root`, as vLLM reports it). Each chat call logs one
line with the role it was taken for, never the prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

MODELS = ("openai/aws/gpt-oss-120b", "openai/aws/claude-haiku-5-5")
# an evidence or passage fence: its label, then title and text
WRITTEN = re.compile(r"^<<<P(\d+) n=(\S+)\n(.*?)\nP\1 n=\2>>>$", re.M | re.S)
FENCE = re.compile(r"^<<<E(\d+) n=(\S+)\n(.*?)\nE\1 n=\2>>>$", re.M | re.S)
STOP = {"action": "stop", "rationale": "enough"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def _block(prompt: str, name: str) -> str:
    m = re.search(rf"<<<{name}\n(.*?)\n{name}>>>", prompt, re.S)
    return m.group(1) if m else ""


def _best(prompt: str, question: str) -> tuple[int, str]:
    """The (passage number, sentence) sharing most words with the question; (0, "") with none."""
    wanted = _words(question)
    found, score = (0, ""), 0
    for number, _, body in FENCE.findall(prompt):
        text = body.split("\n", 1)[-1]  # the first line is the title
        for sentence in re.split(r"(?<=\.)\s+|\n+", text):
            n = len(wanted & _words(sentence))
            if n > score:
                found, score = (int(number), sentence.strip()), n
    return found


def reply(body: dict[str, Any]) -> tuple[str, str]:
    """(role, content) for one chat request."""
    prompt = "\n".join(str(m.get("content")) for m in body.get("messages", []))
    if "Reply with the single word OK" in prompt:
        return "probe", "OK"
    if "Reply with exactly this JSON object" in prompt:
        return "probe", json.dumps({"action": "stop"})
    if "describe the cases it applies to" in prompt:
        entry = {"organisation": "", "applies_when": ["on duty"]}
        written = [
            {"n": int(n), **entry, "said_as": ["my shift", " ".join(text.split()[:20])]}
            for n, _, text in WRITTEN.findall(prompt)
        ]
        return "applies", json.dumps({"passages": written})
    if "You sort search results" in prompt:
        return "screener", json.dumps({"details": [], "keep": []})
    if "find what could make the request go wrong" in prompt:
        return "planner", json.dumps({"organisation": "", "details": [], "searches": []})
    if "You check a request against passages" in prompt:
        number, sentence = _best(prompt, _block(prompt, "REQUEST"))
        entries = []
        for found, _, _ in FENCE.findall(prompt):
            entry: dict[str, Any] = {"passage": f"E{found}", "verdict": "no"}
            if int(found) == number:
                entry |= {"verdict": "answers", "do": ["Use this passage."], "quote": sentence}
            entries.append(entry)
        answer = f"{sentence} [E{number}]" if number else ""
        judged = {"passages": entries, "answer": answer, "missing": [], "ask_user": []}
        return "assessor", json.dumps(judged | {"settled": bool(number)})
    if "using only the numbered evidence" in prompt:
        number, sentence = _best(prompt, _block(prompt, "TASK"))
        if not number:
            return "answerer", "The evidence does not settle it."
        return "answerer", f"{sentence} [E{number}]"
    if '{"calls"' in prompt:
        return "router", json.dumps({"calls": []})
    if body.get("response_format") or "You are the Inquirer" in prompt:
        task = re.search(r"\nTASK\n(.*?)\n\n", prompt, re.S)
        if task is None or re.search(r"^Q\d+:", prompt, re.M):
            return "questioner", json.dumps(STOP)
        ask = {"action": "ask", "question": task.group(1).strip(), "rationale": "r"}
        return "questioner", json.dumps(ask | {"parent_uids": []})
    return "drafter", "Draft: see the evidence."


class _Server(ThreadingHTTPServer):
    request_queue_size = 512  # a full pool of dossiers connects at once; the default is 5


def make_server(
    host: str, port: int, *, key: str = "", delay_s: float = 0.0
) -> ThreadingHTTPServer:
    extra = [m.partition("=") for m in os.environ.get("FAKE_GATEWAY_MODELS", "").split(",") if m]
    roots = {name: path for name, _, path in extra if path}
    # a client names a model with or without the "openai/" route prefix
    names = (*MODELS, *(name for name, _, _ in extra))
    models = sorted({n for m in names for n in (m, m.removeprefix("openai/"))})
    listing = [{"id": m, "root": roots.get(m, m)} for m in models]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, payload: Any) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _refused(self) -> bool:
            if not key or self.headers.get("Authorization") == f"Bearer {key}":
                return False
            self._send(401, {"error": {"message": "invalid key"}})
            return True

        def do_GET(self) -> None:
            if not self._refused():
                self._send(200, {"data": listing})

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self._refused():
                return
            role, content = reply(body)
            time.sleep(delay_s)
            print(f"fake gateway: {role}", flush=True)
            message = {"role": "assistant", "content": content}
            usage = {"prompt_tokens": 30, "completion_tokens": 5, "total_tokens": 35}
            choice = {"index": 0, "finish_reason": "stop", "message": message}
            out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"]}
            self._send(200, out | {"choices": [choice], "usage": usage})

        def log_message(self, *args: Any) -> None:
            pass

    return _Server((host, port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--delay-s", type=float, default=0.0)
    args = parser.parse_args()
    key = os.environ.get("FAKE_GATEWAY_KEY", "")
    server = make_server(args.host, args.port, key=key, delay_s=args.delay_s)
    print(f"fake gateway: listening on {args.host}:{server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
