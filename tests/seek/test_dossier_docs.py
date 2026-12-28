"""docs/SEEK_DOSSIER.md, executed as a reader who has only that page would: its one command, its
questions through the Python client, MCP and HTTP, and its commands for a service that others call,
against a fake provider (wiring, not answer quality). Only the placeholders are replaced."""

from __future__ import annotations

import json
import re
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from pinq_seek_client import mcp_config
from tests.seek._fake_gateway import FakeGateway, fake_gateway
from tests.seek.test_first_use import GW_KEY, Up, agent_env, docs, free_port, up_env
from tests.seek.test_quickstart_docs import REPO, expand, snippets

from pinq_service import cli

PAGE = REPO / "docs" / "SEEK_DOSSIER.md"
VENV = ".venv-seek/bin/pinq-seek"
ANSWER = "Answer: Marit Solberg is on call [E1]."


def block(name: str) -> str:
    return snippets(PAGE)[name][1]


def filled(text: str, gw: FakeGateway, port: int) -> str:
    """`text` with the reader's own values for the page's placeholders."""
    for placeholder, value in (
        ("https://your-provider.example/v1", gw.url),
        ("a-model-it-has", "my-model"),
        ("LITELLM_API_KEY=...", f"LITELLM_API_KEY={GW_KEY}"),
    ):
        assert placeholder in text, placeholder
        text = text.replace(placeholder, value)
    return text.replace("8080", str(port))


@pytest.fixture(scope="module")
def running(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, Up]]:
    root, port = tmp_path_factory.mktemp("dossier-page"), free_port()
    docs(root, "my-docs")
    with fake_gateway(["my-model"], GW_KEY) as gw:
        lines = [shlex.split(x, comments=True) for x in filled(block("up"), gw, port).splitlines()]
        (command,) = [x for x in lines if x and x[0] == VENV]
        up = Up(root, *command[2:], "--port", str(port), LITELLM_API_KEY=GW_KEY)
        try:
            up.wait_for("Ctrl-C")
            yield root, up
        finally:
            up.stop()


def test_the_one_command_needs_nothing_that_the_page_does_not_say() -> None:
    lines = [shlex.split(x, comments=True) for x in block("up").splitlines()]
    assert ["sh", "deploy/install.sh", ".venv-seek", "."] in lines  # where pinq-seek comes from
    assert ["export", "LITELLM_API_KEY=..."] in lines
    (command,) = [x for x in lines if x and x[0] == VENV]
    args = cli.parser().parse_args(command[1:])
    assert (args.command, args.format, args.docs) == ("up", "dossier", "./my-docs")
    assert not (REPO / args.docs).exists()  # not a folder of this repository
    page = PAGE.read_text()
    for said in ("OpenAI-compatible", "3.12 or 3.13", "`--price unknown`", "`--model`", "var/seek"):
        assert said in page, said


def test_the_python_snippet(running: tuple[Path, Up]) -> None:
    root, up = running
    env = agent_env(root, up.text)
    out = subprocess.run(
        [sys.executable, "-c", block("python")], env=env, capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0 and out.stdout.startswith(ANSWER), out.stderr


def test_the_mcp_configuration_answers_a_question(running: tuple[Path, Up]) -> None:
    root, up = running
    env = agent_env(root, up.text)
    entry = json.loads(block("mcp"))["mcpServers"]["qd-seek"]
    url = "http://seek.example"  # the page has a variable there
    want = mcp_config(url, answer_format="dossier")["mcpServers"]["qd-seek"]
    assert entry == want | {"url": want["url"].replace(url, "${SEEK_URL}")}
    question = json.loads(block("http-body"))
    call = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "seek_information",
            "arguments": {k: question[k] for k in ("need", "context")},
        },
    }
    headers = {k: expand(v, env) for k, v in entry["headers"].items()}
    headers["Accept"] = "application/json, text/event-stream"
    r = httpx.post(expand(entry["url"], env), json=call, headers=headers, timeout=60)
    assert r.status_code == 200 and ANSWER in r.text and '"isError":true' not in r.text


def test_the_curl_line_and_its_body(running: tuple[Path, Up]) -> None:
    root, up = running
    (root / "question.json").write_text(block("http-body"))
    out = subprocess.run(
        ["bash", "-c", block("http")],
        cwd=root,
        env=agent_env(root, up.text),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert json.loads(out.stdout)["dossier"]["status"] == "ok", out.stderr


def test_the_commands_for_a_service_that_others_call(tmp_path: Path) -> None:
    """In their order, in one shell, from an empty directory with a folder of documents."""
    port = free_port()
    docs(tmp_path, "my-docs")
    with fake_gateway(["my-model"], GW_KEY) as gw:
        script = filled(block("service"), gw, port)
        python = shlex.quote(sys.executable)
        serve, others = f"exec {python} -m pinq_service.cli serve", f"{python} -m pinq_service.cli"
        assert script.count(f"{VENV} serve") == 1
        script = script.replace(f"{VENV} serve", serve).replace(VENV, others)
        log = (tmp_path / "log").open("w+")
        process = subprocess.Popen(
            ["bash", "-ec", script],
            cwd=tmp_path,
            env=up_env(tmp_path),
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        def said() -> str:
            return (tmp_path / "log").read_text()

        try:
            end = time.monotonic() + 90
            while True:
                assert process.poll() is None and time.monotonic() < end, said()
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/readyz").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            assert "0 failed" in said()  # doctor
            key = (tmp_path / "acme.key").read_text().strip()
            seek: dict[str, Any] = httpx.post(
                f"http://127.0.0.1:{port}/v1/seek",
                json=json.loads(block("http-body")),
                headers={"Authorization": f"Bearer {key}"},
                timeout=60,
            ).json()
            assert seek["dossier"]["status"] == "ok" and seek["evidence"]
            manifest = tmp_path / "var/seek/collections/acme/kb/manifest.json"
            assert "applies" in json.loads(manifest.read_text())
        finally:
            process.send_signal(signal.SIGTERM)
            process.wait(30)
        assert GW_KEY not in said() and key not in said()


def test_every_command_on_the_page_parses_and_names_what_it_needs() -> None:
    page = PAGE.read_text()
    commands = re.findall(r"^\s*(?:\S*/)?(pinq-seek .*?)(?:\s+#.*)?$", page, re.MULTILINE)
    assert len(commands) >= 5
    for line in commands:
        cli.parser().parse_args(shlex.split(line)[1:])
    assert "-m pip install fastembed" in page  # what `--embed fastembed` needs
