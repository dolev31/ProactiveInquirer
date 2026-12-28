"""scripts/seek/fake_gateway.py: the stand-in gateway of the image smoke test
(`docker_smoke.sh --fake-gateway`). Its replies must be ones the service's own parsers accept,
or a smoke run would pass on the service's fallbacks."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator

import pytest
from scripts.seek import fake_gateway

from pinq_service import dossier, probe

PASSAGES = (
    "<<<E1 n=ab12\nharbor.md\n# Port of Velmora. The Port of Velmora was founded in 1874 by the "
    "shipwright Anselm Quillfeather.\nE1 n=ab12>>>\n"
    "<<<E2 n=ab12\nferries.txt\nThe ferry crossing takes 95 minutes.\nE2 n=ab12>>>\n"
)
REQUEST = "<<<REQUEST\nWho founded the Port of Velmora?\nREQUEST>>>\n"


@pytest.fixture
def url() -> Iterator[str]:
    server = fake_gateway.make_server("127.0.0.1", 0, key="k")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def call(url: str, path: str, body: object = None, key: str = "k") -> dict:
    req = urllib.request.Request(
        url + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.load(resp)


def ask(url: str, prompt: str, **extra: object) -> str:
    body = {"model": "m", "messages": [{"role": "user", "content": prompt}], **extra}
    reply = call(url, "/chat/completions", body)
    assert reply["usage"]["prompt_tokens"] > 0 and reply["usage"]["completion_tokens"] > 0
    return reply["choices"][0]["message"]["content"]


def test_the_models_list_holds_the_gateway_profiles_models_and_a_wrong_key_is_401(url: str) -> None:
    served = {m["id"] for m in call(url, "/models")["data"]}
    assert {"openai/aws/gpt-oss-120b", "openai/aws/claude-haiku-5-5"} <= served
    with pytest.raises(urllib.error.HTTPError) as e:
        call(url, "/models", key="wrong")
    assert e.value.code == 401


def test_the_probe_messages_get_the_replies_the_probe_sends_them_for(url: str) -> None:
    assert ask(url, probe.GATEWAY_PROBE_MESSAGE) == "OK"
    assert json.loads(ask(url, probe.GATEWAY_JSON_PROBE_MESSAGE)) == {"action": "stop"}


def test_the_dossier_roles_replies_are_ones_the_service_accepts(url: str) -> None:
    head = REQUEST + "<<<PASSAGES\n" + PASSAGES + "PASSAGES>>>\n"
    judged = dossier.parse_assessment(
        ask(url, "You check a request against passages from\n" + head), 2
    )
    assert judged is not None and judged.settled
    assert "Quillfeather" in judged.answer and "[E1]" in judged.answer
    planned = ask(url, "find what could make the request go wrong\n" + head)
    assert dossier.parse_searches(planned, limit=8, asked=()) == []
    assert dossier.parse_kept(ask(url, "You sort search results\n" + head), 2) == []


def test_the_citing_answer_cites_the_passage_that_holds_the_fact(url: str) -> None:
    prompt = (
        "using only the numbered evidence.\n<<<TASK\nHow long does the ferry crossing take?\n"
        "TASK>>>\n<<<EVIDENCE\n" + PASSAGES + "EVIDENCE>>>\n"
    )
    answer = ask(url, prompt)
    assert "95 minutes" in answer and "[E2]" in answer


def test_the_questioner_asks_the_task_once_and_then_stops(url: str) -> None:
    prompt = "You are the Inquirer.\n\nTASK\nWho founded it?\n\nQUESTIONS ALREADY ASKED\n"
    first = json.loads(ask(url, prompt, response_format={"type": "json_object"}))
    assert first["action"] == "ask" and first["question"] == "Who founded it?"
    again = json.loads(ask(url, prompt + "Q1: Who?\n", response_format={"type": "json_object"}))
    assert again["action"] == "stop"


def test_the_applicability_writer_gets_one_entry_a_passage(url: str) -> None:
    prompt = (
        "describe the cases it applies to\n<<<P1 n=x\nfirst\nP1 n=x>>>\n<<<P2 n=x\nb\nP2 n=x>>>\n"
    )
    entries = json.loads(ask(url, prompt))["passages"]
    assert [e["n"] for e in entries] == [1, 2]
    assert all(e["applies_when"] and e["said_as"] for e in entries)


def test_the_applicability_text_differs_by_passage(url: str) -> None:
    """With one text for every passage no situation finds anything, and a dossier has nothing to
    sort: a load run would not reach the step it is there to load."""
    prompt = (
        "describe the cases it applies to\n<<<P1 n=x\nWork near a monument needs a statement.\n"
        "P1 n=x>>>\n<<<P2 n=x\nA pond needs no consent.\nP2 n=x>>>\n"
    )
    said = [" ".join(e["said_as"]) for e in json.loads(ask(url, prompt))["passages"]]
    assert "monument" in said[0] and "pond" in said[1] and "monument" not in said[1]


def test_it_can_answer_as_slowly_as_a_model() -> None:
    server = fake_gateway.make_server("127.0.0.1", 0, delay_s=0.3)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        t0 = time.monotonic()
        assert ask(f"http://127.0.0.1:{server.server_port}/v1", probe.GATEWAY_PROBE_MESSAGE) == "OK"
        assert time.monotonic() - t0 >= 0.3
    finally:
        server.shutdown()
        server.server_close()


def test_a_trained_adapter_is_listed_with_its_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    """The readiness probe looks for the adapter's sha in it, as in vLLM's own list."""
    monkeypatch.setenv("FAKE_GATEWAY_MODELS", "ours=/models/adapters/ours-ab12,plain")
    server = fake_gateway.make_server("127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        data = call(f"http://127.0.0.1:{server.server_port}/v1", "/models")["data"]
    finally:
        server.shutdown()
        server.server_close()
    roots = {m["id"]: m["root"] for m in data}
    assert roots["ours"] == "/models/adapters/ours-ab12" and roots["plain"] == "plain"
