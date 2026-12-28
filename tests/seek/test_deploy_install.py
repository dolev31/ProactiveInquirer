"""Installability (PINQ_IT=1; needs PyPI): a clean virtualenv built from the hashed lock with
deploy/install.sh, exactly as the image is, imports the API and the CLI with pi_eval, pi_run
and pinq_train removed."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.skipif(
    os.environ.get("PINQ_IT") != "1", reason="integration: set PINQ_IT=1 (installs from PyPI)"
)


def test_a_clean_venv_from_the_lock_imports_the_api_and_cli(tmp_path: Path) -> None:
    src = tmp_path / "src-tree"
    src.mkdir()
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(REPO / name, src / name)
    shutil.copytree(
        REPO / "src", src / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info")
    )
    (src / "deploy").mkdir()
    for name in ("requirements.service.lock", "requirements.build.lock", "install.sh"):
        shutil.copy2(REPO / "deploy" / name, src / "deploy" / name)
    venv = tmp_path / "venv"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    env["PYTHON"] = sys.executable
    out = subprocess.run(
        ["sh", str(src / "deploy" / "install.sh"), str(venv), str(src)],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert out.returncode == 0, (out.stdout[-3000:], out.stderr[-3000:])
    assert "install ok" in out.stdout
    cli = subprocess.run(
        [str(venv / "bin" / "pinq-seek"), "--help"], env=env, capture_output=True, text=True
    )
    assert cli.returncode == 0 and "serve" in cli.stdout
    assert not (venv / "bin" / "pi").exists()
