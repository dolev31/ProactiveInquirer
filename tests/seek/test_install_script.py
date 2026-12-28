"""deploy/install.sh before it installs anything: which Python it takes, what it says when there
is none, and what it does with an environment that is already there. No network: the
interpreters are stubs that report a version and record what they are asked to run."""

from __future__ import annotations

import subprocess
from pathlib import Path

INSTALL = Path(__file__).resolve().parents[2] / "deploy" / "install.sh"


def python(directory: Path, name: str, version: str) -> Path:
    """An interpreter of `version`: `-c` runs the script's version check, `-m venv` is recorded
    and then fails, which ends the script there."""
    directory.mkdir(exist_ok=True)
    minor = version.split(".")[1]
    path = directory / name
    path.write_text(
        "#!/bin/sh\n"
        f'if [ "$1" = -c ]; then echo {version}; [ {minor} -ge 12 ] && [ {minor} -lt 14 ]; '
        "exit $?; fi\n"
        f'echo "{name} {version} $*" >> "{directory}/ran"\nexit 7\n'
    )
    path.chmod(0o755)
    return path


def install(tmp_path: Path, bin_dir: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/bin/sh", str(INSTALL), str(tmp_path / "venv"), str(tmp_path)],
        env={"PATH": str(bin_dir), "HOME": str(tmp_path), **env},
        capture_output=True,
        text=True,
        timeout=60,
    )


def ran(bin_dir: Path) -> str:
    return (bin_dir / "ran").read_text() if (bin_dir / "ran").exists() else ""


def test_an_old_python_is_refused_before_anything_is_installed(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.9.6")
    out = install(tmp_path, bin_dir)
    assert out.returncode != 0 and not ran(bin_dir) and not (tmp_path / "venv").exists()
    for words in ("3.12", "3.13", "python3 is 3.9.6", "uv python install 3.12", "PYTHON="):
        assert words in out.stderr, out.stderr


def test_a_later_python_on_the_path_is_found(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.9.6")
    python(bin_dir, "python3.12", "3.12.9")
    install(tmp_path, bin_dir)
    assert ran(bin_dir).startswith("python3.12 3.12.9 -m venv"), ran(bin_dir)


def test_a_python_that_uv_installed_is_found(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.14.0")
    theirs = python(tmp_path / "uv-pythons", "python3.12", "3.12.9")
    uv = bin_dir / "uv"
    uv.write_text(f'#!/bin/sh\n[ "$*" = "python find 3.12" ] && echo "{theirs}"\n')
    uv.chmod(0o755)
    install(tmp_path, bin_dir)
    assert ran(tmp_path / "uv-pythons").startswith("python3.12 3.12.9 -m venv")


def test_uv_without_such_a_python_changes_nothing_in_the_message(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.9.6")
    uv = bin_dir / "uv"
    uv.write_text("#!/bin/sh\nexit 2\n")
    uv.chmod(0o755)
    out = install(tmp_path, bin_dir)
    assert out.returncode == 1 and "uv python install 3.12" in out.stderr


def test_a_python_the_user_names_is_the_one_used_or_refused(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3.12", "3.12.9")
    mine = python(tmp_path / "mine", "py", "3.13.1")
    install(tmp_path, bin_dir, PYTHON=str(mine))
    assert ran(tmp_path / "mine").startswith("py 3.13.1 -m venv") and not ran(bin_dir)
    old = python(tmp_path / "old", "py", "3.11.2")
    out = install(tmp_path, bin_dir, PYTHON=str(old))
    assert out.returncode != 0 and "3.11.2" in out.stderr and not ran(bin_dir)


def test_an_environment_with_an_old_python_is_refused_and_left_as_it_is(tmp_path: Path) -> None:
    """A first run with the wrong Python left its environment behind, and a second run with the
    right one kept that environment's interpreter. It may be somebody's: it is never deleted."""
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.12.9")
    venv = tmp_path / "venv"
    venv.mkdir()
    (venv / "marker").write_text("mine")
    python(venv / "bin", "python", "3.9.6")
    (venv / "pyvenv.cfg").write_text("version = 3.9.6\n")
    out = install(tmp_path, bin_dir)
    assert out.returncode != 0 and not ran(bin_dir) and (venv / "marker").exists()
    assert "3.9.6" in out.stderr and str(venv) in out.stderr and "delete it" in out.stderr


def test_an_environment_with_a_supported_python_is_used_again(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.12.9")
    (tmp_path / "venv").mkdir()
    python(tmp_path / "venv" / "bin", "python", "3.12.9")
    (tmp_path / "venv" / "pyvenv.cfg").write_text("version = 3.12.9\n")
    install(tmp_path, bin_dir)
    assert ran(bin_dir).startswith("python3 3.12.9 -m venv")


def test_no_arguments_print_the_usage(tmp_path: Path) -> None:
    out = subprocess.run(["/bin/sh", str(INSTALL)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 2 and "install.sh VENV SOURCE_DIR" in out.stderr


def test_an_unknown_extra_is_refused_before_anything_is_installed(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    python(bin_dir, "python3", "3.12.9")
    out = install(tmp_path, bin_dir, EXTRAS="hybird")
    assert out.returncode != 0 and not ran(bin_dir) and not (tmp_path / "venv").exists()
    assert "hybird" in out.stderr and "hybrid" in out.stderr, out.stderr
