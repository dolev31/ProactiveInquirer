"""What a server and the commands write to their log: the service's own lines, not the model library's,
and a failed model call named by role, error and HTTP status, never by the provider's words."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from tests.seek._fake_gateway import FakeGateway, fake_gateway
from tests.seek.test_first_use import docs, free_port, up_env

GW_KEY = "gateway-key-" + "z" * 30
NOISE = re.compile(r"litellm|give feedback", re.IGNORECASE)


@pytest.fixture
def gw() -> Iterator[FakeGateway]:
    with fake_gateway(["my-model"], GW_KEY) as gateway:
        yield gateway


def env(root: Path, gw: FakeGateway) -> dict[str, str]:
    """Settings of a server that works; no way to the internet (loopback is not proxied)."""
    seek = {f"{r}_MODEL": "my-model" for r in ("QUESTIONER", "DRAFTER", "ANSWERER", "ROUTER")}
    seek |= {"PROFILE": "gateway", "LLM_BASE_URL": gw.url, "LLM_API_KEY_ENV": "MY_KEY"}
    seek |= {"ANSWER_NONCE_SECRET": "n" * 40, "MODEL_PRICES": json.dumps({"my-model": "free"})}
    seek |= {"PROBE_INTERVAL_S": "3600"}
    out = up_env(root, HTTPS_PROXY="http://127.0.0.1:9", NO_PROXY="127.0.0.1")
    out.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
    return out | {f"PINQ_SEEK_{k}": v for k, v in seek.items()}


def pinq_seek(root: Path, gw: FakeGateway, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pinq_service.cli", *args],
        cwd=root,
        env=env(root, gw),
        capture_output=True,
        text=True,
        timeout=120,
    )


class Server:
    def __init__(self, root: Path, gw: FakeGateway, *flags: str) -> None:
        docs(root)
        add = ("tenants", "add", "--id", "dev", "--key-file", "dev.key", "--generate-key")
        assert pinq_seek(root, gw, *add).returncode == 0
        index = ("index", "notes", "--tenant", "dev", "--default")
        assert pinq_seek(root, gw, *index).returncode == 0
        self.path, self.url = root / "log", f"http://127.0.0.1:{free_port()}"
        self.headers = {"Authorization": f"Bearer {(root / 'dev.key').read_text().strip()}"}
        command = [sys.executable, "-m", "pinq_service.cli", "serve", *flags]
        with self.path.open("w") as out:
            self.process = subprocess.Popen(
                [*command, "--port", self.url.rpartition(":")[2]],
                cwd=root,
                env=env(root, gw),
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        end = time.monotonic() + 60
        # the line about the start may be written after /readyz answers; it is not a request's line
        while not (self._ready() and "service ready" in self.path.read_text()):
            assert self.process.poll() is None and time.monotonic() < end, self.path.read_text()
            time.sleep(0.1)

    def _ready(self) -> bool:
        try:
            return httpx.get(f"{self.url}/readyz").status_code == 200
        except httpx.HTTPError:
            return False

    def ask(self, need: str) -> tuple[int, list[str]]:
        """The HTTP status, and the lines the request added to the log."""
        before = self.path.read_text()
        r = httpx.post(f"{self.url}/v1/seek", json={"need": need}, headers=self.headers, timeout=60)
        time.sleep(0.3)
        return r.status_code, self.path.read_text()[len(before) :].splitlines()

    def stop(self) -> str:
        self.process.send_signal(signal.SIGINT)
        self.process.wait(30)
        return self.path.read_text()


def test_serve_writes_one_line_for_a_run_and_names_what_failed(
    tmp_path: Path, gw: FakeGateway
) -> None:
    server = Server(tmp_path, gw)
    try:
        status, lines = server.ask("Who is on call?")
        assert status == 200 and len(lines) == 2, lines  # the run, and the HTTP request
        gw.completion_status = 401
        status, lines = server.ask("Who is on call today?")
        assert status == 503
        (failed,) = [x for x in lines if "WARNING" in x]
        assert re.search(
            r"run run_\w+ tenant=dev failed: upstream_unavailable "
            r"\(the questioner: AuthenticationError, HTTP 401\)$",
            failed,
        ), failed
    finally:
        log = server.stop()
    assert "service ready" in log and not NOISE.search(log), log
    assert GW_KEY not in log and "invalid key" not in log and "no completion" not in log


def test_the_model_librarys_lines_come_back_when_asked_for(tmp_path: Path, gw: FakeGateway) -> None:
    server = Server(tmp_path, gw, "--llm-log-level", "info")
    try:
        assert any("LiteLLM" in x for x in server.ask("Who is on call?")[1])
    finally:
        server.stop()


@pytest.mark.parametrize(
    "command", [("probe",), ("index", "notes", "--tenant", "dev", "--applies-to", "my-model")]
)
def test_a_command_whose_model_calls_fail_says_so_without_the_librarys_banner(
    tmp_path: Path, gw: FakeGateway, command: tuple[str, ...]
) -> None:
    docs(tmp_path)
    add = ("tenants", "add", "--id", "dev", "--key-file", "dev.key", "--generate-key")
    assert pinq_seek(tmp_path, gw, *add).returncode == 0
    gw.completion_status = 401
    out = pinq_seek(tmp_path, gw, *command)
    text = out.stdout + out.stderr
    assert out.returncode != 0 and "AuthenticationError" in text
    assert not NOISE.search(text), text
    assert os.linesep * 3 not in text
