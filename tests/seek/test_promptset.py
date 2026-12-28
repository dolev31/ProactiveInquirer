"""The prompt set `serve` renders: the shipped templates, verified at boot."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from tests.seek.test_api import ScriptedDriver, cfg, write_tenants
from tests.seek.test_cli import Recorder, limits, production

from pinq import promptlib
from pinq_service import cli
from pinq_service.api import create_app
from pinq_service.probe import ProbeResult
from pinq_service.promptset import PromptSetError, check_prompt_set


def overlay(tmp_path: Path) -> Path:
    d = tmp_path / "overlay"
    d.mkdir()
    (d / "inquirer_prompted.txt").write_text("a candidate {{question}} {{instructions}}")
    return d


def test_the_shipped_set_passes_and_every_hash_is_the_shipped_file_s() -> None:
    hashes = check_prompt_set({})
    assert (
        hashes["inquirer_prompted"]
        == hashlib.sha256(
            (promptlib.PROMPT_DIR / "inquirer_prompted.txt").read_text().encode()
        ).hexdigest()
    )
    assert {"seek_instructions", "seek_router", "answer_citing:citing_v2"} <= set(hashes)


def test_an_overlay_variable_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PromptSetError, match="PI_PROMPT_OVERLAY"):
        check_prompt_set({"PI_PROMPT_OVERLAY": str(overlay(tmp_path))})


def test_a_template_that_differs_from_the_shipped_one_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Even with the variable hidden from the check (a library reading os.environ itself)."""
    monkeypatch.setenv("PI_PROMPT_OVERLAY", str(overlay(tmp_path)))
    with pytest.raises(PromptSetError, match="inquirer_prompted"):
        check_prompt_set({})


def test_serve_refuses_an_overlay_before_listening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    production(monkeypatch)
    run = Recorder()
    monkeypatch.setattr(cli.uvicorn, "run", run)
    limits(monkeypatch, 1 << 20, 1 << 20)
    monkeypatch.setenv("PI_PROMPT_OVERLAY", str(overlay(tmp_path)))
    assert cli.main(["serve"]) == 2
    assert "PI_PROMPT_OVERLAY" in capsys.readouterr().err
    assert not run.calls


def test_serve_logs_the_prompt_hashes(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    production(monkeypatch)
    monkeypatch.setattr(cli.uvicorn, "run", Recorder())
    monkeypatch.setattr(cli.logging.config, "dictConfig", lambda c: None)
    limits(monkeypatch, 1 << 20, 1 << 20)
    caplog.set_level(logging.INFO, logger="pinq_service.cli")
    assert cli.main(["serve"]) == 0
    line = next(r.getMessage() for r in caplog.records if "prompt set" in r.getMessage())
    assert "inquirer_prompted=" in line


def test_the_app_refuses_to_start_with_an_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = cfg(tmp_path)
    write_tenants(s.tenants_file)
    app = create_app(s, driver=ScriptedDriver(s), probe=lambda: ProbeResult(True, ""))
    monkeypatch.setenv("PI_PROMPT_OVERLAY", str(overlay(tmp_path)))
    with pytest.raises(PromptSetError):
        with TestClient(app):
            pass


def test_the_start_up_hashes_name_the_selected_citing_template() -> None:
    """Review fix: the log names the template the server renders, with its sha."""
    from pinq_service.answerer import TEMPLATES
    from pinq_service.promptset import check_prompt_set

    for name, t in TEMPLATES.items():
        hashes = check_prompt_set({}, answer_template=name)
        citing = {k: v for k, v in hashes.items() if k.startswith("answer_citing")}
        assert citing == {f"answer_citing:{name}": t.sha}
