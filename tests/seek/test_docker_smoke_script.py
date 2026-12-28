"""scripts/seek/docker_smoke.sh: what can be checked without a Docker daemon.

The script builds nothing and needs a daemon, an image and a gateway key to run for real
(`docs/SEEK.md`, "Verified build"); this file checks what does not need them: it parses, its
check list is stable, it refuses to start without credentials, it passes credentials to the
container by variable NAME and never prints them, and its trap removes what it created even
when the first check fails. The last two are checked by running the script against a fake
`docker` that records every argument it is given.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "seek" / "docker_smoke.sh"

CHECKS = [
    "01_image_uid_and_no_research_packages",
    "02_cli_help",
    "03_tenant_index_collections",
    "04_doctor_offline_and_endpoints",
    "05_serve_hardened_healthy_ready",
    "06_seek_http_and_idempotency",
    "07_mcp_session",
    "07b_formats_dossier_and_citing",
    "08_wrong_key_401",
    "09_restart_persistence",
    "10_graceful_stop_clean_logs",
    "11_compose_config",
    "12_compose_documented_path",
]
CREDENTIALS = ("LITELLM_API_KEY", "PINQ_SEEK_ANSWER_NONCE_SECRET", "TENANT_KEY", "SEEK_API_KEY")
LEFTOVER_CONTAINER = "leftover-container-id"
LEFTOVER_VOLUME = "leftover-labelled-volume"
SENTINEL_KEY = "sk-sentinel-0123456789abcdefghijklmnop"  # pragma: allowlist secret # gitleaks:allow


def text() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def code_lines() -> list[str]:
    """The script's lines without comment-only lines."""
    return [ln for ln in text().splitlines() if not ln.lstrip().startswith("#")]


def fake_docker(tmp_path: Path) -> tuple[Path, Path]:
    """A `docker` on PATH that records its arguments, one call per line, and succeeds with no
    output. Returns (the bin directory, the call log)."""
    bindir = tmp_path / "bin"
    bindir.mkdir()
    log = tmp_path / "docker_calls.log"
    shim = bindir / "docker"
    shim.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$*" >> "$SHIM_LOG"\n'
        'case "$1 $2" in\n'
        '  "volume create") for a in "$@"; do last=$a; done; printf \'%s\\n\' "$last" ;;\n'
        # what a failed run could leave behind: the labelled sweep must find and remove it
        f"  \"ps -aq\") printf '%s\\n' {LEFTOVER_CONTAINER} ;;\n"
        f"  \"volume ls\") printf '%s\\n' {LEFTOVER_VOLUME} ;;\n"
        "esac\nexit 0\n"
    )
    shim.chmod(0o755)
    return bindir, log


def run_script(
    tmp_path: Path, *args: str, env_extra: dict[str, str] | None = None
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    bindir, log = fake_docker(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    env = {
        "PATH": f"{bindir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(scratch),
        "SHIM_LOG": str(log),
    }
    env.update(env_extra or {})
    done = subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    return done, log, scratch


def test_the_script_exists_and_bash_parses_it() -> None:
    assert SCRIPT.is_file(), "scripts/seek/docker_smoke.sh does not exist"
    done = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck is not installed")
def test_shellcheck_is_clean() -> None:
    done = subprocess.run(["shellcheck", "-s", "bash", str(SCRIPT)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout


def test_list_checks_prints_the_names_and_never_calls_docker(tmp_path: Path) -> None:
    done, log, _ = run_script(tmp_path, "--list-checks")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == CHECKS
    assert not log.exists(), "--list-checks called docker"


def test_a_run_without_credentials_refuses_before_any_docker_call(tmp_path: Path) -> None:
    done, log, _ = run_script(tmp_path, "pinq-seek:test")
    assert done.returncode == 2, (done.returncode, done.stdout, done.stderr)
    assert "LITELLM_API_KEY" in done.stderr
    assert not log.exists(), "docker was called before the credentials were checked"


def test_a_failing_check_stops_the_run_and_the_trap_removes_what_was_created(
    tmp_path: Path,
) -> None:
    env = {
        "LITELLM_API_KEY": SENTINEL_KEY,
        "PINQ_SEEK_LLM_BASE_URL": "https://gateway.invalid/v1",
    }
    done, log, scratch = run_script(tmp_path, "pinq-seek:test", env_extra=env)
    out = done.stdout + done.stderr
    # the fake daemon answers nothing, so the first check cannot pass: the run ends there
    assert done.returncode == 1, (done.returncode, out)
    assert re.search(r"^FAIL +01_image_uid_and_no_research_packages", done.stdout, re.M), out
    assert "02_cli_help" not in done.stdout.replace("not run", ""), "ran past the failure"
    assert "0 passed, 1 failed" in done.stdout, out
    # nothing secret on the terminal or in any docker argument
    calls = log.read_text()
    assert SENTINEL_KEY not in out and SENTINEL_KEY not in calls
    # every volume the script created is removed, every container it names is force-removed
    created = [ln.split()[-1] for ln in calls.splitlines() if ln.startswith("volume create")]
    assert created, "the script creates no labelled volumes up front"
    removed = " ".join(ln for ln in calls.splitlines() if ln.startswith("volume rm"))
    for name in created:
        assert name in removed, f"volume {name} was created and never removed"
    # whatever carries the run's label is found and removed, even if the script lost track of it
    assert f"rm -f {LEFTOVER_CONTAINER}" in calls
    assert f"volume rm -f {LEFTOVER_VOLUME}" in calls
    assert "--filter label=pinq.smoke=" in calls
    # the private temp directory is gone
    assert list(scratch.iterdir()) == [], list(scratch.iterdir())


def test_names_are_unique_per_run() -> None:
    src = text()
    m = re.search(r"^RUN_ID=(.*)$", src, re.M)
    assert m, "no RUN_ID"
    assert "$$" in m.group(1) and "RANDOM" in m.group(1), m.group(1)
    for ln in code_lines():
        if re.search(r"\bdocker (run|create)\b", ln):
            assert '--label "$LABEL"' in ln, ln
        if "docker volume create" in ln:
            assert '--label "$LABEL"' in ln, ln


def test_no_trace_mode_and_strict_flags() -> None:
    src = text()
    assert re.search(r"^set -eu\b", src, re.M)
    assert re.search(r"^umask 077\b", src, re.M)
    for ln in code_lines():
        assert not re.search(r"\bset\s+-[a-z]*x|xtrace|bash\s+-x|\benv\b\s*$|printenv", ln), ln
        assert not re.match(r"\s*(set|env)\s*$", ln), ln


def test_credentials_never_reach_output_or_a_command_line() -> None:
    """Every line that expands a credential variable is one of: a pipe or a redirect into the
    private temp directory, an assignment, a test, or an inline environment assignment. None
    prints it, and none puts it in an argument (`-e NAME=$VALUE`, `Bearer $VALUE`)."""
    expands = re.compile(r"\$\{?(" + "|".join(CREDENTIALS) + r")\b")
    for ln in code_lines():
        if not expands.search(ln):
            continue
        stripped = ln.strip()
        assert not re.search(r"Bearer \$", ln), ln
        assert not re.search(r"-e [A-Za-z_]+=\"?\$", ln), ln
        assert not re.search(r"\b(docker|curl)\b[^|>]*" + expands.pattern, ln), ln
        if re.match(r"(echo|printf)\b", stripped):
            assert re.search(r"\|\s*\S|>\s*\"\$TMP/", stripped), f"prints a credential: {ln}"
    # the container gets the gateway key, the nonce secret and the URL by NAME
    src = text()
    for name in ("LITELLM_API_KEY", "PINQ_SEEK_ANSWER_NONCE_SECRET", "PINQ_SEEK_LLM_BASE_URL"):
        assert re.search(rf"-e {name}(?![=\w])", src), name


def test_the_trap_covers_exit_and_signals_and_removes_what_the_run_creates() -> None:
    src = text()
    assert re.search(r"^trap '?cleanup'? EXIT\b", src, re.M) or "trap cleanup EXIT" in src
    for sig in ("INT", "TERM", "HUP"):
        assert re.search(rf"trap .*\b{sig}\b", src), sig
    body = src.split("cleanup() {", 1)[1].split("\n}\n", 1)[0]
    assert "docker rm -f" in body
    assert "docker volume rm" in body
    assert 'rm -rf "$TMP"' in body
    assert "label=$LABEL" in body, "no label sweep for what a failed `docker run` left behind"


def serve_statement() -> str:
    """The `docker run -d ... --name "$SERVE"` statement (its continuation lines joined). The
    flags must be on THIS statement: `--cap-drop ALL` and friends also appear on the helper that
    runs one-off containers, so a whole-file search would pass with the service unhardened."""
    lines = text().splitlines()
    start = next(
        i for i, ln in enumerate(lines) if 'docker run -d --label "$LABEL" --name "$SERVE"' in ln
    )
    end = start
    while lines[end].rstrip().endswith("\\"):
        end += 1
    return " ".join(ln.rstrip("\\").strip() for ln in lines[start : end + 1])


def test_serve_runs_with_the_documented_hardening_and_loopback_only() -> None:
    src = text()
    serve = serve_statement()
    for flag in (
        "--read-only",
        "--tmpfs /tmp",
        "--ulimit nofile=4096:4096",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "-p 127.0.0.1::8080",
        # the limits of deploy/k8s/api-deployment.yaml
        "--cpus 4",
        "--memory 4g",
    ):
        assert flag in serve, f"the service's `docker run` lacks {flag}"
    assert "--privileged" not in src
    for ln in code_lines():
        # `-p` publishes a port (`mkdir -p` does not: a publish spec has a colon or digits)
        for published in re.findall(r"\s-p\s+([\w.]*:[\w.:]*|\d+)", ln):
            assert published == "127.0.0.1::8080", ln
        assert "--publish" not in ln and "-P " not in ln, ln


def test_the_script_names_no_home_path() -> None:
    assert not re.search(r"/(Users|home)/[A-Za-z0-9_.-]+/", text())


def test_the_deployment_docs_name_the_script() -> None:
    doc = (REPO / "docs" / "SEEK.md").read_text(encoding="utf-8")
    assert "### Verified build" in doc
    section = doc.split("### Verified build", 1)[1]
    assert "scripts/seek/docker_smoke.sh" in section
    assert os.path.exists(SCRIPT)


def test_the_image_healthcheck_is_left_alone_unless_a_timeout_is_asked_for() -> None:
    """The HEALTHCHECK under test is the image's own. `SMOKE_HEALTH_TIMEOUT` (for an emulated
    architecture, where starting python takes longer than the image's 3 s) is the only way the
    script changes it, and by default the service is started with no `--health-*` flag."""
    src = text()
    assert src.count("--health-") == 1, "a --health-* flag outside the opt-in"
    assert re.search(
        r'if \[ -n "\$\{SMOKE_HEALTH_TIMEOUT:-\}" \]; then\n\s+HEALTH_ARGS=\(--health-timeout "\$SMOKE_HEALTH_TIMEOUT"\)',
        src,
    )
    assert "HEALTH_ARGS=()" in src
    # the service's `docker run` (from --name "$SERVE" to the image) takes the array
    command = src.split('--name "$SERVE"', 1)[1].split('"$IMAGE"', 1)[0]
    assert '${HEALTH_ARGS[@]+"${HEALTH_ARGS[@]}"}' in command


def test_graceful_stop_accepts_exit_0_and_143_and_never_137() -> None:
    """`docker stop` ends the service with 0 where PID 1 survives the signal uvicorn re-raises
    (arm64 on the host kernel) and with 143 where it does not (an init as PID 1, or the amd64
    image under QEMU): both are the same graceful shutdown, which the log's last lines prove.
    137 is SIGKILL after the grace period: the failure."""
    body = text().split("check_10_graceful_stop_clean_logs() {", 1)[1].split("\n}\n", 1)[0]
    assert re.search(r"case \$code in\n\s+0 \| 143\) ;;", body), "exit code 0 or 143, nothing else"
    assert "Application shutdown complete" in body


def test_the_emulation_opt_in_reaches_the_compose_healthcheck_too() -> None:
    src = text()
    body = src.split("check_12_compose_documented_path() {", 1)[1].split("\n}\n", 1)[0]
    assert "SMOKE_HEALTH_TIMEOUT" in body and "healthcheck:" in body


def test_fake_gateway_mode_needs_no_key_and_never_hands_over_the_callers(tmp_path: Path) -> None:
    """`--fake-gateway` must not require a credential, and a real one in the caller's
    environment must not reach the run (nor its gateway URL)."""
    env = {
        "LITELLM_API_KEY": SENTINEL_KEY,
        "PINQ_SEEK_LLM_BASE_URL": "https://real-gateway.invalid/v1",
    }
    done, log, scratch = run_script(tmp_path, "--fake-gateway", "pinq-seek:test", env_extra=env)
    out = done.stdout + done.stderr
    calls = log.read_text()
    assert done.returncode == 1, (done.returncode, out)  # the fake daemon answers nothing
    assert "LITELLM_API_KEY is not set" not in out
    assert SENTINEL_KEY not in out + calls and "real-gateway.invalid" not in out + calls
    assert "network inspect bridge" in calls, "the fake gateway's address was never looked up"
    assert list(scratch.iterdir()) == []


def test_the_fake_gateway_file_is_the_one_the_script_runs() -> None:
    assert "fake_gateway.py" in text()
    assert (REPO / "scripts" / "seek" / "fake_gateway.py").is_file()
