"""scripts/seek/k8s_smoke.py: what can be checked without a cluster. CI runs it on one."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from scripts.seek import k8s_smoke

SHA = "ab" * 32


def test_it_lists_its_checks_without_a_cluster(capsys: pytest.CaptureFixture[str]) -> None:
    assert k8s_smoke.main(["--list-checks"]) == 0
    names = capsys.readouterr().out.split()
    assert [n[6:8] for n in names] == [f"{i:02}" for i in range(1, 11)]
    assert all((getattr(k8s_smoke.Smoke, n).__doc__ or "").strip() for n in names)


def test_an_image_needs_its_tag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as e:
        k8s_smoke.main(["pinq-seek"])
    assert e.value.code == 2 and "tag" in capsys.readouterr().err


def test_the_client_that_runs_in_a_pod_reports_a_dead_address() -> None:
    job = {"calls": [["GET", "http://127.0.0.1:9/healthz", {}, None]]}
    cmd = [sys.executable, "-c", k8s_smoke.CLIENT]
    done = subprocess.run(cmd, input=json.dumps(job), capture_output=True, text=True, timeout=60)
    ((status, why),) = json.loads(done.stdout)
    assert status == 0 and "URLError" in why


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_the_overlay_leaves_the_base_as_it_is_but_for_what_it_names(tmp_path: Path) -> None:
    folder = tmp_path.resolve()
    base = Path(os.path.relpath(k8s_smoke.BASE, folder))
    for name, text in k8s_smoke.overlay("pinq-seek:ci", base, SHA).items():
        (folder / name).write_text(text)

    def built(where: Path) -> dict[tuple[str, str], dict]:
        cmd = ["kubectl", "kustomize", str(where)]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        found = [d for d in yaml.safe_load_all(done.stdout) if d]
        return {(d["kind"], d["metadata"]["name"]): d for d in found}

    real, tried = built(k8s_smoke.BASE), built(folder)
    changed = {key for key in real if real[key] != tried[key]}
    assert changed == {
        ("ConfigMap", "pinq-seek-config"),
        ("Deployment", "pinq-seek-api"),
        ("Deployment", "pinq-seek-vllm"),
    }
    # of the API: the image and the requests; of the settings: the gateway and the adapter
    ours, theirs = (
        d[("Deployment", "pinq-seek-api")]["spec"]["template"]["spec"]["containers"][0]
        for d in (tried, real)
    )
    assert ours.pop("image") == "pinq-seek:ci" and theirs.pop("image")
    assert ours["resources"].pop("requests") and theirs["resources"].pop("requests")
    assert tried[("Deployment", "pinq-seek-api")] == real[("Deployment", "pinq-seek-api")]
    data, given = (d[("ConfigMap", "pinq-seek-config")]["data"] for d in (tried, real))
    assert {k for k in data if data[k] != given.get(k)} == {
        "PINQ_SEEK_LLM_BASE_URL",
        "PINQ_SEEK_QUESTIONER_ADAPTER_SHA",
    }
    # the check of the adapter's bytes is the base's own
    verify, theirs = (
        d[("Deployment", "pinq-seek-vllm")]["spec"]["template"]["spec"]["initContainers"][0]
        for d in (tried, real)
    )
    assert verify | {"image": ""} == theirs | {"image": ""}
