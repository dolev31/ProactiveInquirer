"""`pinq-seek` installed without the service extra says what to install, not a traceback."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

MISSING_PYDANTIC = """
import sys
sys.modules["pydantic"] = None  # as in `pip install .` with no extra: not importable
from pinq_service.entry import main
sys.exit(main())
"""


def test_a_missing_service_dependency_names_the_extra() -> None:
    out = subprocess.run(
        [sys.executable, "-c", MISSING_PYDANTIC, "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 2, out.stderr
    assert "pydantic" in out.stderr and "[service]" in out.stderr
    assert "Traceback" not in out.stderr


def test_the_entry_point_runs_the_cli(capsys) -> None:  # type: ignore[no-untyped-def]
    from pinq_service import Settings, SettingsError, __version__, entry

    assert Settings and SettingsError and __version__
    try:
        entry.main(["--help"])
    except SystemExit as e:
        assert e.code == 0
    assert "doctor" in capsys.readouterr().out


def test_the_module_runs_the_cli() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "pinq_service.entry", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env={"PYTHONPATH": str(SRC), "PATH": "/usr/bin:/bin"},
    )
    assert out.returncode == 0, out.stderr
    assert "doctor" in out.stdout


def test_pyproject_points_pinq_seek_at_the_entry_shim() -> None:
    text = (SRC.parent / "pyproject.toml").read_text()
    assert 'pinq-seek = "pinq_service.entry:main"' in text
