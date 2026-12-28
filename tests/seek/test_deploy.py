"""The deployment manifests (deploy/): they parse, and they agree with the code they deploy.

`docker build` and a cluster are not available here; what can be checked without them is
checked: every YAML document parses, the kustomization lists every manifest, the ConfigMap
is a configuration the service accepts, the shutdown, probe, security and secret wiring match
the settings and the CLI, and the adapter path carries the sha the probe requires.
`kubectl kustomize` runs only when kubectl is installed.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

yaml = pytest.importorskip("yaml")

from pinq_service.settings import (  # noqa: E402
    ENV_PREFIX,
    TRAINED_ADAPTER_SHA,
    TRAINED_QUESTIONER,
    Settings,
)

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
K8S = DEPLOY / "k8s"


def docs(path: Path) -> list[dict[str, Any]]:
    return [d for d in yaml.safe_load_all(path.read_text()) if d is not None]


def resources() -> dict[tuple[str, str], dict[str, Any]]:
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(K8S.glob("*.yaml")):
        if path.name == "kustomization.yaml":
            continue
        for d in docs(path):
            out[(d["kind"], d["metadata"]["name"])] = d
    return out


def api() -> dict[str, Any]:
    return resources()[("Deployment", "pinq-seek-api")]


def api_container() -> dict[str, Any]:
    (c,) = api()["spec"]["template"]["spec"]["containers"]
    return c


def config() -> dict[str, str]:
    return resources()[("ConfigMap", "pinq-seek-config")]["data"]


def test_every_manifest_parses_and_names_itself() -> None:
    files = sorted(
        [*K8S.glob("*.yaml"), DEPLOY / "compose.yaml", DEPLOY / "compose.selfhosted.yaml"]
    )
    assert len(files) >= 13
    for path in files:
        loaded = docs(path)
        assert loaded, path.name
        for d in loaded:
            assert isinstance(d, dict), path.name
            if path.parent == K8S and path.name != "kustomization.yaml":
                assert {"apiVersion", "kind", "metadata"} <= set(d), path.name
                assert d["metadata"]["name"], path.name


def test_the_kustomization_lists_every_manifest() -> None:
    (k,) = docs(K8S / "kustomization.yaml")
    listed = set(k["resources"])
    on_disk = {p.name for p in K8S.glob("*.yaml")} - {"kustomization.yaml"}
    assert listed == on_disk
    assert k["namespace"] == "pinq-seek"


def test_the_configmap_is_a_configuration_the_service_accepts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unknown PINQ_SEEK_* variables refuse to start: every key must be a Settings field."""
    for key in [k for k in os.environ if k.startswith(ENV_PREFIX)]:
        monkeypatch.delenv(key)
    data = config()
    for key, value in data.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("PINQ_SEEK_ANSWER_NONCE_SECRET", "x" * 32)  # from the Secret
    monkeypatch.setenv("PINQ_SEEK_METRICS_TOKEN", "m" * 32)  # from the Secret
    s = Settings().require_production()
    assert s.profile == "selfhosted"  # the base deploys vLLM; the profile says so
    # the measured adapter, stated explicitly: the profile's own defaults
    assert s.questioner_model == TRAINED_QUESTIONER
    assert s.questioner_adapter_sha == TRAINED_ADAPTER_SHA
    assert s.questioner_model in s.self_hosted_models
    assert s.questioner_base_url == "http://pinq-seek-vllm:8000/v1"
    assert len(s.questioner_adapter_sha) == 64
    assert s.runstore_dir == Path("/var/lib/pinq-seek/runs").resolve()  # macOS: /private/var


def test_kubernetes_adds_no_variable_of_ours_to_the_api_pods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """For each Service of the namespace Kubernetes gives a container variables such as PINQ_SEEK_API_PORT, and
    the service refuses a PINQ_SEEK_* variable that it does not know: every pod stopped at its start."""
    services = [name for kind, name in resources() if kind == "Service"]
    assert services
    for name in services:
        with monkeypatch.context() as m:
            m.setenv(f"{name.upper().replace('-', '_')}_PORT", "tcp://10.96.0.7:80")
            with pytest.raises(ValueError, match="unknown PINQ_SEEK_"):
                Settings()
    assert api()["spec"]["template"]["spec"]["enableServiceLinks"] is False


def test_the_grace_period_covers_the_one_shutdown_budget() -> None:
    spec = api()["spec"]["template"]["spec"]
    grace = float(config()["PINQ_SEEK_SHUTDOWN_GRACE_S"])
    pre_stop = api_container()["lifecycle"]["preStop"]["exec"]["command"]
    assert pre_stop[0] == "sleep"
    assert spec["terminationGracePeriodSeconds"] >= grace + float(pre_stop[1]) + 15


def test_compose_gives_a_stop_the_time_that_the_service_takes_for_it() -> None:
    """Docker kills a container 10 seconds after it has asked it to stop, unless told otherwise."""
    (compose,) = docs(DEPLOY / "compose.yaml")
    given = compose["services"]["api"].get("stop_grace_period", "10s")
    default = Settings.model_fields["shutdown_grace_s"].default
    assert float(given.removesuffix("s")) >= default + 15


def test_the_api_runs_non_root_read_only_with_writable_mounts_where_it_writes() -> None:
    spec = api()["spec"]["template"]["spec"]
    c = api_container()
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert spec["securityContext"]["runAsUser"] != 0
    assert c["securityContext"]["readOnlyRootFilesystem"] is True
    assert c["securityContext"]["allowPrivilegeEscalation"] is False
    mounts = {m["mountPath"]: m for m in c["volumeMounts"]}
    data = config()
    for key in ("PINQ_SEEK_RUNSTORE_DIR", "PINQ_SEEK_COLLECTIONS_DIR"):
        assert data[key] in mounts and not mounts[data[key]].get("readOnly")
    assert "/tmp" in mounts
    tenants_dir = str(Path(data["PINQ_SEEK_TENANTS_FILE"]).parent)
    assert tenants_dir in mounts and "subPath" not in mounts[tenants_dir]  # Secret updates


def test_probes_secrets_and_scaling_are_wired() -> None:
    c = api_container()
    assert c["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert c["readinessProbe"]["httpGet"]["path"] == "/readyz"
    secret_env = {
        e["name"]: e["valueFrom"]["secretKeyRef"]["name"]
        for e in c["env"]
        if "secretKeyRef" in e.get("valueFrom", {})
    }
    assert set(secret_env) == {
        config()["PINQ_SEEK_LLM_API_KEY_ENV"],
        "PINQ_SEEK_ANSWER_NONCE_SECRET",
        "PINQ_SEEK_METRICS_TOKEN",
    }
    r = resources()
    assert "replicas" not in api()["spec"]  # the HPA owns the count
    assert r[("PodDisruptionBudget", "pinq-seek-api")]["spec"]["minAvailable"] == 2
    hpa = r[("HorizontalPodAutoscaler", "pinq-seek-api")]["spec"]
    (cpu,) = hpa["metrics"]
    assert cpu["resource"]["target"]["averageUtilization"] == 70
    assert hpa["minReplicas"] == 3
    pvc = r[("PersistentVolumeClaim", "pinq-seek-store")]["spec"]
    assert pvc["accessModes"] == ["ReadWriteMany"]  # shared by every replica


def test_the_questioner_is_served_under_the_name_and_sha_the_probe_checks() -> None:
    vllm = resources()[("Deployment", "pinq-seek-vllm")]
    pod = vllm["spec"]["template"]["spec"]
    (c,) = pod["containers"]
    args = c["args"]
    assert "@sha256:" in c["image"]
    assert "--enable-lora" in args and args[args.index("--max-model-len") + 1] == "32768"
    data = config()

    def expand(text: str, container: dict[str, Any]) -> str:
        """kubelet's $(VAR) expansion over the container's ConfigMap-sourced env."""
        for e in container["env"]:
            ref = e.get("valueFrom", {}).get("configMapKeyRef")
            if ref is not None:
                text = text.replace(f"$({e['name']})", data[ref["key"]])
        return text

    name, path = expand(args[args.index("--lora-modules") + 1], c).split("=", 1)
    assert name == data["PINQ_SEEK_QUESTIONER_MODEL"]
    assert path.endswith(f"{name}-{data['PINQ_SEEK_QUESTIONER_ADAPTER_SHA']}")
    # the bytes are verified before vLLM starts: sha256(adapter_model.safetensors) == the sha
    (init,) = pod["initContainers"]
    script = init["command"][-1]
    assert "sha256sum -c" in script and "adapter_model.safetensors" in script
    env = {e["name"]: e["valueFrom"]["configMapKeyRef"]["key"] for e in init["env"]}
    assert env == {
        "ADAPTER_NAME": "PINQ_SEEK_QUESTIONER_MODEL",
        "ADAPTER_SHA": "PINQ_SEEK_QUESTIONER_ADAPTER_SHA",
    }
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert c["securityContext"]["allowPrivilegeEscalation"] is False
    assert c["readinessProbe"]["httpGet"]["path"] == "/v1/models"
    assert c["resources"]["requests"]["nvidia.com/gpu"] == 1


def test_only_the_api_reaches_the_questioner_and_metrics_is_not_open() -> None:
    r = resources()
    vpol = r[("NetworkPolicy", "pinq-seek-vllm")]["spec"]
    (rule,) = vpol["ingress"]
    (peer,) = rule["from"]
    assert peer["podSelector"]["matchLabels"]["app.kubernetes.io/name"] == "pinq-seek-api"
    apol = r[("NetworkPolicy", "pinq-seek-api")]["spec"]
    (inbound,) = apol["ingress"]
    namespaces = {
        p["namespaceSelector"]["matchLabels"]["kubernetes.io/metadata.name"]
        for p in inbound["from"]
    }
    assert namespaces == {"ingress-nginx", "monitoring"}
    blocked = [
        set(p["ipBlock"]["except"])
        for pol in (apol, vpol)
        for e in pol["egress"]
        for p in e["to"]
        if "ipBlock" in p
    ]
    assert len(blocked) == 2
    assert all({"169.254.0.0/16", "10.0.0.0/8", "100.64.0.0/10"} <= b for b in blocked)


def test_the_api_image_is_deployed_by_digest() -> None:
    (k,) = docs(K8S / "kustomization.yaml")
    (image,) = k["images"]
    assert image["digest"].startswith("sha256:") and "newTag" not in image


def test_the_image_and_compose_match_the_service() -> None:
    dockerfile = (DEPLOY / "Dockerfile").read_text()
    assert "FROM python:3.12-slim" in dockerfile
    # hashed, resolver-free installs from the lock, through the same script the test runs
    assert "python:3.12-slim@sha256:" in dockerfile and "deploy/install.sh" in dockerfile
    install = (DEPLOY / "install.sh").read_text()
    assert "--require-hashes --no-deps -r" in install and "requirements.service.lock" in install
    assert '"$SITE/pi_eval" "$SITE/pi_run" "$SITE/pinq_train"' in install
    lock = (DEPLOY / "requirements.service.lock").read_text()
    for dist in ("tenacity", "pydantic", "fastapi", "mcp", "litellm", "uvicorn"):
        assert f"\n{dist}==" in lock, dist
    assert lock.count("--hash=sha256:") >= lock.count("==")
    assert "USER 10001:10001" in dockerfile and "/healthz" in dockerfile
    assert '"serve", "--host", "0.0.0.0"' in dockerfile
    (compose,) = docs(DEPLOY / "compose.yaml")
    api_svc = compose["services"]["api"]
    assert api_svc["ulimits"]["nofile"]["hard"] >= 3488
    assert api_svc["read_only"] is True
    assert api_svc["cap_drop"] == ["ALL"]  # as in k8s: it needs no capability, and gains none
    assert api_svc["security_opt"] == ["no-new-privileges:true"]
    # the default is the gateway profile: the API alone, a gateway key is all it needs
    assert set(compose["services"]) == {"api"}
    # every volume the api mounts exists in the image, created and chowned for uid 10001
    for mount in api_svc["volumes"]:
        target = mount.split(":")[1]
        assert target.startswith("/var/lib/pinq-seek/") and target in dockerfile, target
    assert "chown -R seek:seek /var/lib/pinq-seek" in dockerfile
    assert api_svc["environment"]["PINQ_SEEK_PROFILE"] == "gateway"
    (hosted,) = docs(DEPLOY / "compose.selfhosted.yaml")
    assert hosted["services"]["api"]["environment"]["PINQ_SEEK_PROFILE"] == "selfhosted"
    assert "vllm" in hosted["services"] and "vllm" in hosted["services"]["api"]["depends_on"]


def compose_env(*files: str, extra: dict[str, str]) -> dict[str, str]:
    """The api service's environment as `docker compose -f ...` merges it (maps: later wins),
    with ${VAR:?...} / ${VAR:-default} interpolated from `extra`."""
    import re

    env: dict[str, str] = {}
    for f in files:
        (doc,) = docs(DEPLOY / f)
        env.update({k: str(v) for k, v in doc["services"]["api"]["environment"].items()})

    def interpolate(v: str) -> str:
        return re.sub(r"\$\{(\w+)(?::[?-][^}]*)?\}", lambda m: extra.get(m.group(1), ""), v)

    return {k: interpolate(v) for k, v in env.items()}


@pytest.mark.parametrize(
    "files,profile",
    [(("compose.yaml",), "gateway"), (("compose.yaml", "compose.selfhosted.yaml"), "selfhosted")],
)
def test_each_compose_setup_is_a_configuration_the_service_accepts(
    monkeypatch: pytest.MonkeyPatch, files: tuple[str, ...], profile: str
) -> None:
    """compose.yaml + seek.env.example's three required lines (gateway profile) serve; the
    selfhosted override serves the trained adapter on the vllm service."""
    for key in [k for k in os.environ if k.startswith(ENV_PREFIX)]:
        monkeypatch.delenv(key)
    for key, value in compose_env(*files, extra={"QUESTIONER_ADAPTER_SHA": "a" * 64}).items():
        monkeypatch.setenv(key, value)
    example = (DEPLOY / "seek.env.example").read_text()
    block = example.split("# Required:", 1)[1].split("\n#\n", 1)[0]
    required = [line[2:].split("=", 1)[0] for line in block.splitlines() if "=<" in line]
    assert required == [
        "PINQ_SEEK_LLM_BASE_URL",
        "LITELLM_API_KEY",
        "PINQ_SEEK_ANSWER_NONCE_SECRET",
    ]
    monkeypatch.setenv("PINQ_SEEK_LLM_BASE_URL", "https://gw.example/v1")
    monkeypatch.setenv("PINQ_SEEK_ANSWER_NONCE_SECRET", "x" * 32)
    s = Settings().require_production()
    assert s.profile == profile
    if profile == "selfhosted":  # the measured adapter, served under its own name
        assert s.questioner_model == TRAINED_QUESTIONER
        (hosted,) = docs(DEPLOY / "compose.selfhosted.yaml")
        lora = hosted["services"]["vllm"]["command"]
        name, path = lora[lora.index("--lora-modules") + 1].split("=", 1)
        assert name == TRAINED_QUESTIONER and path.startswith(f"/adapters/{name}-")
    assert s.questioner_on_gateway is (profile == "gateway")
    assert s.tenants_file.name == "tenants.json"


@pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")
def test_kubectl_kustomize_builds_the_base() -> None:  # pragma: no cover - needs kubectl
    out = subprocess.run(
        ["kubectl", "kustomize", str(K8S)], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    built = [d for d in yaml.safe_load_all(out.stdout) if d]
    # Exactly the resources the manifest files declare (12: the kustomization file itself is
    # not a resource), each in the base's namespace, and the API image rewritten to a digest.
    assert sorted((d["kind"], d["metadata"]["name"]) for d in built) == sorted(resources())
    for d in built:
        if d["kind"] != "Namespace":
            assert d["metadata"]["namespace"] == "pinq-seek", d["kind"]
    (api_built,) = [
        d for d in built if (d["kind"], d["metadata"]["name"]) == ("Deployment", "pinq-seek-api")
    ]
    images = {c["image"] for c in api_built["spec"]["template"]["spec"]["containers"]}
    assert all("@sha256:" in i and i.startswith("registry.example/pinq-seek") for i in images)


# ------------------------------------------------------------- the opt-in hybrid image

_PIN = r"(?m)^([A-Za-z0-9_.-]+)==([^\s;\\]+)"


def _pins(name: str) -> dict[str, str]:
    return {p.lower(): v for p, v in re.findall(_PIN, (DEPLOY / name).read_text())}


def test_the_hybrid_lock_adds_the_extra_and_moves_no_service_pin() -> None:
    """Installed after the service lock with --no-deps, so it must hold only what that lock
    lacks: a shared name would silently change a version the service was tested with."""
    hybrid, service = _pins("requirements.hybrid.lock"), _pins("requirements.service.lock")
    assert {"fastembed", "onnxruntime"} <= set(hybrid)
    assert not set(hybrid) & set(service)
    text = (DEPLOY / "requirements.hybrid.lock").read_text()
    assert text.count("--hash=sha256:") >= len(hybrid)


def test_the_image_takes_hybrid_only_when_asked() -> None:
    dockerfile = (DEPLOY / "Dockerfile").read_text()
    assert re.search(r'(?m)^ARG EXTRAS=""$', dockerfile)
    assert re.search(r'(?m)^ARG EMBED_MODEL=""$', dockerfile)
    assert "requirements.hybrid.lock" in dockerfile
    allowed = (DEPLOY / "Dockerfile.dockerignore").read_text().split()
    assert "!deploy/requirements.hybrid.lock" in allowed


def test_the_model_directory_is_writable_in_the_image_and_a_volume_in_compose() -> None:
    """A read-only root leaves fastembed nowhere to put a model unless the directory the image
    names is a volume (or was filled at build time)."""
    where = "/var/lib/pinq-seek/models"
    dockerfile = (DEPLOY / "Dockerfile").read_text()
    assert f"PINQ_SEEK_EMBED_CACHE_DIR={where}" in dockerfile
    (compose,) = docs(DEPLOY / "compose.yaml")
    assert f"models:{where}" in compose["services"]["api"]["volumes"]
    assert "models" in compose["volumes"]
    assert compose["services"]["api"]["build"]["args"] == {
        "EXTRAS": "${SEEK_IMAGE_EXTRAS:-}",
        "EMBED_MODEL": "${SEEK_IMAGE_EMBED_MODEL:-}",
    }


def test_the_model_download_writes_nothing_outside_a_writable_directory() -> None:
    """The service's user has no home, and compose runs `index` with a read-only root:
    huggingface_hub logs under $HF_HOME (default: ~/.cache), and the download into the model
    volume failed with "Read-only file system" until HF_HOME was under the /tmp mount."""
    dockerfile = (DEPLOY / "Dockerfile").read_text()
    assert re.search(r"(?m)^\s+HF_HOME=/tmp/huggingface\b", dockerfile)
    (compose,) = docs(DEPLOY / "compose.yaml")
    assert "/tmp" in compose["services"]["api"]["tmpfs"]
