"""Smoke test of the Kubernetes base (`deploy/k8s`) on a real cluster, with no GPU, no key and no cost.

    docker build -f deploy/Dockerfile -t pinq-seek:ci .
    python scripts/seek/k8s_smoke.py pinq-seek:ci          # needs docker, kind and kubectl

It makes a `kind` cluster of one node, follows docs/SEEK.md ("Deploying on Kubernetes") and removes
the cluster at the end (`--keep` leaves it). Your own kubectl context is not touched. It applies the
base through an overlay, and only these things differ from a real deployment:

  - the model server and the gateway are scripts/seek/fake_gateway.py, so this shows that the parts
    work together and says nothing about answers. vLLM itself does not run; its check of the
    adapter's bytes, its volume, its Service and its NetworkPolicy do;
  - the shared volume is a directory of the one node. Whether YOUR storage carries record locks from
    one node to another is not tested here (docs/SEEK.md says how to try it);
  - the API pods request less CPU and memory, so that three of them fit on a small machine.

Standard library only. One named check after another; the first that fails ends the run with status 1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "deploy" / "k8s"
NS = "pinq-seek"
API = "app.kubernetes.io/name=pinq-seek-api"
STORE = "/srv/pinq-seek-store"  # on the node
ADAPTER = b"a stand-in for adapter_model.safetensors\n"
DOCUMENT = {
    "id": "leave",
    "title": "Parental leave",
    "text": "Parental leave is 20 weeks. Tell the HR desk ten weeks before it starts.",
}
QUESTION = "How long before parental leave do I tell the HR desk?"

# Runs inside a pod. stdin: {"calls": [[method, url, headers, body], ...]} are sent at once, or
# {"until": path, "call": [...]} is repeated by four threads until the file exists.
CLIENT = r"""
import concurrent.futures as cf, json, os, sys, time, urllib.error, urllib.request

def call(method, url, headers, body):
    data = None if body is None else json.dumps(body).encode()
    head = {"Content-Type": "application/json", **headers}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data, head, method=method), timeout=20) as r:
            return [r.status, r.read().decode()]
    except urllib.error.HTTPError as e:
        return [e.code, e.read().decode()]
    except Exception as e:
        return [0, type(e).__name__ + ": " + str(e)]

job = json.load(sys.stdin)
if "calls" in job:
    with cf.ThreadPoolExecutor(32) as pool:
        print(json.dumps(list(pool.map(lambda c: call(*c), job["calls"]))))
else:
    def loop(_):
        seen = []
        while not os.path.exists(job["until"]):
            status, text = call(*job["call"])
            seen.append([status, "" if status == 200 else text[:200]])
            time.sleep(0.2)
        return seen
    with cf.ThreadPoolExecutor(4) as pool:
        print(json.dumps([x for part in pool.map(loop, range(4)) for x in part]))
"""


class Failed(Exception):
    pass


def need(ok: object, why: str) -> None:
    if not ok:
        raise Failed(why)


def run(*cmd: str, stdin: str | None = None, timeout: float = 300, ok: bool = True) -> str:
    done = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout)
    if ok and done.returncode:
        raise Failed(
            f"`{' '.join(cmd[:6])} ...` ended with {done.returncode}: {done.stderr[-600:]}"
        )
    return done.stdout


def overlay(image: str, base: Path, sha: str) -> dict[str, str]:
    """The files of the overlay (JSON is YAML). Everything that is not named here is the base's."""
    source = {"name": "source", "configMap": {"name": "fake-gateway"}}
    python = ["python", "/source/fake_gateway.py", "--host", "0.0.0.0", "--port", "8000"]

    def server(env: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "name": "fake",
            "image": image,
            "command": python,
            "env": env,
            "ports": [{"name": "http", "containerPort": 8000}],
            "readinessProbe": {"tcpSocket": {"port": "http"}, "periodSeconds": 2},
            "securityContext": {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True},
            "volumeMounts": [{"name": "source", "mountPath": "/source"}],
        }

    def from_config(name: str, key: str) -> dict[str, Any]:
        return {
            "name": name,
            "valueFrom": {"configMapKeyRef": {"name": "pinq-seek-config", "key": key}},
        }

    # what vLLM reports: the adapter's served name, with its directory as the root
    adapter = [
        from_config("NAME", "PINQ_SEEK_QUESTIONER_MODEL"),
        from_config("SHA", "PINQ_SEEK_QUESTIONER_ADAPTER_SHA"),
        {"name": "FAKE_GATEWAY_MODELS", "value": "$(NAME)=/models/adapters/$(NAME)-$(SHA)"},
    ]
    key = {"name": "pinq-seek-secrets", "key": "gateway-api-key"}
    template = "/spec/template/spec"
    vllm = [
        {"op": "replace", "path": f"{template}/containers", "value": [server(adapter)]},
        {"op": "replace", "path": f"{template}/initContainers/0/image", "value": image},
        {"op": "add", "path": f"{template}/volumes/-", "value": source},
    ]
    small = {"requests": {"cpu": "100m", "memory": "512Mi"}}
    api = [
        {
            "op": "replace",
            "path": f"{template}/containers/0/resources/requests",
            "value": small["requests"],
        }
    ]
    label = {"app.kubernetes.io/name": "fake-gateway"}
    port = {"port": 8000, "protocol": "TCP"}
    extra: list[dict[str, Any]] = [
        {
            "apiVersion": "v1",
            "kind": "PersistentVolume",
            "metadata": {"name": "pinq-seek-store"},
            "spec": {
                "capacity": {"storage": "50Gi"},
                "accessModes": ["ReadWriteMany"],
                "storageClassName": "standard",
                "persistentVolumeReclaimPolicy": "Delete",
                "claimRef": {"namespace": NS, "name": "pinq-seek-store"},
                "hostPath": {"path": STORE, "type": "Directory"},
            },
        },
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {"name": "fake-gateway"},
            "spec": {
                "selector": {"matchLabels": label},
                "template": {
                    "metadata": {"labels": label},
                    "spec": {
                        "containers": [
                            server(
                                [{"name": "FAKE_GATEWAY_KEY", "valueFrom": {"secretKeyRef": key}}]
                            )
                        ],
                        "volumes": [source],
                    },
                },
            },
        },
        {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {"name": "fake-gateway"},
            "spec": {"selector": label, "ports": [{"port": 8000, "targetPort": "http"}]},
        },
        {  # docs/SEEK.md, "Network policy": a gateway on a private address needs its own rule
            "apiVersion": "networking.k8s.io/v1",
            "kind": "NetworkPolicy",
            "metadata": {"name": "pinq-seek-api-to-gateway"},
            "spec": {
                "podSelector": {"matchLabels": {"app.kubernetes.io/name": "pinq-seek-api"}},
                "policyTypes": ["Egress"],
                "egress": [{"to": [{"podSelector": {"matchLabels": label}}], "ports": [port]}],
            },
        },
    ]
    settings = {
        "PINQ_SEEK_LLM_BASE_URL": "http://fake-gateway:8000/v1",
        "PINQ_SEEK_QUESTIONER_ADAPTER_SHA": sha,
    }
    name, _, tag = image.partition(":")
    kustomization = {
        "apiVersion": "kustomize.config.k8s.io/v1beta1",
        "kind": "Kustomization",
        "namespace": NS,
        "resources": [str(base), "extra.yaml"],
        "images": [
            {"name": "registry.example/pinq-seek", "newName": name, "newTag": tag, "digest": ""}
        ],
        "configMapGenerator": [{"name": "fake-gateway", "files": ["fake_gateway.py"]}],
        "generatorOptions": {"disableNameSuffixHash": True},
        "patches": [
            {"path": "settings.yaml"},
            {"path": "vllm.yaml", "target": {"kind": "Deployment", "name": "pinq-seek-vllm"}},
            {"path": "api.yaml", "target": {"kind": "Deployment", "name": "pinq-seek-api"}},
        ],
    }
    config = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": {"name": "pinq-seek-config"},
        "data": settings,
    }
    return {
        "kustomization.yaml": json.dumps(kustomization, indent=1),
        "extra.yaml": "\n---\n".join(json.dumps(d) for d in extra),
        "settings.yaml": json.dumps(config),
        "vllm.yaml": json.dumps(vllm),
        "api.yaml": json.dumps(api),
        "fake_gateway.py": (REPO / "scripts" / "seek" / "fake_gateway.py").read_text(),
    }


class Smoke:
    def __init__(self, image: str, cluster: str, tmp: Path) -> None:
        self.image, self.cluster, self.tmp = image, cluster, tmp
        self.key, self.metrics = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.revoked = secrets.token_urlsafe(32)  # of a second tenant, removed in check 05
        self.sha = hashlib.sha256(ADAPTER).hexdigest()

    # ------------------------------------------------------------------------------- helpers

    def kubectl(self, *args: str, **kw: Any) -> str:
        return run("kubectl", "--kubeconfig", str(self.tmp / "kubeconfig"), *args, **kw)

    def get(self, *args: str) -> Any:
        return json.loads(self.kubectl("-n", NS, "get", *args, "-o", "json"))

    def pods(self) -> list[dict[str, Any]]:
        """The API pods that are ready and not on their way out."""
        return [
            p
            for p in self.get("pods", "-l", API)["items"]
            if not p["metadata"].get("deletionTimestamp")
            and any(
                c["type"] == "Ready" and c["status"] == "True"
                for c in p["status"].get("conditions", [])
            )
        ]

    def wait(self, what: str, seconds: float, probe: Callable[[], object]) -> float:
        start = time.monotonic()
        while not probe():
            need(time.monotonic() - start < seconds, f"{what}: not within {seconds:.0f} s")
            time.sleep(2)
        return time.monotonic() - start

    def client(self, namespace: str, job: dict[str, Any], timeout: float = 120) -> Any:
        """Run the client in `namespace` and return its replies."""
        args = ("-n", namespace, "exec", "-i", "client", "--", "python", "-c", CLIENT)
        return json.loads(self.kubectl(*args, stdin=json.dumps(job), timeout=timeout))

    def seek(self, at: str, key: str | None = None, name: str | None = None) -> list[Any]:
        body: dict[str, Any] = {
            "need": QUESTION,
            "sources": [{"type": "hosted", "collection": "handbook"}],
        }
        if name:
            body["idempotency_key"] = name
        return [
            "POST",
            f"http://{at}/v1/seek",
            {"Authorization": f"Bearer {key or self.key}"},
            body,
        ]

    def publish_tenants(self) -> None:
        made = self.kubectl(
            *("-n", NS, "create", "secret", "generic", "pinq-seek-tenants"),
            *(f"--from-file={self.tmp / 'tenants.json'}", "--dry-run=client", "-o", "yaml"),
        )
        self.kubectl("apply", "-f", "-", stdin=made)

    def pod(self, namespace: str, name: str, spec: dict[str, Any]) -> None:
        body = {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": name, "namespace": namespace},
            "spec": spec,
        }
        self.kubectl("apply", "-f", "-", stdin=json.dumps(body))

    # -------------------------------------------------------------------------------- checks

    def check_01_cluster(self) -> str:
        """A cluster with the image, and a directory of its node as the shared volume."""
        kubeconfig = str(self.tmp / "kubeconfig")
        run(
            "kind",
            "create",
            "cluster",
            "--name",
            self.cluster,
            "--kubeconfig",
            kubeconfig,
            "--wait",
            "120s",
            timeout=600,
        )
        run("kind", "load", "docker-image", self.image, "--name", self.cluster)
        node = f"{self.cluster}-control-plane"
        run("docker", "exec", node, "mkdir", "-p", f"{STORE}/runs", f"{STORE}/collections")
        run("docker", "exec", node, "chown", "-R", "10001:10001", STORE)
        version = json.loads(self.kubectl("version", "-o", "json"))["serverVersion"]["gitVersion"]
        return f"Kubernetes {version}, one node"

    def check_02_secrets_and_adapter(self) -> str:
        """The namespace, the two Secrets and the adapter on its volume, as docs/SEEK.md has them."""
        for name, value in {
            "gateway.key": secrets.token_urlsafe(32),
            "nonce.secret": secrets.token_urlsafe(48),
            "metrics.token": self.metrics,
        }.items():
            (self.tmp / name).write_text(value)
        for tenant, key in {"acme": self.key, "guest": self.revoked}.items():
            run(
                *("docker", "run", "--rm", "-i", "--user", f"{os.getuid()}:{os.getgid()}"),
                *("-v", f"{self.tmp}:/work", "-e", "PINQ_SEEK_TENANTS_FILE=/work/tenants.json"),
                *(self.image, "tenants", "add", "--id", tenant, "--key-file", "/dev/stdin"),
                *("--rpm", "6000"),
                stdin=key,
            )
        self.kubectl("create", "namespace", NS)
        self.kubectl(
            *("-n", NS, "create", "secret", "generic", "pinq-seek-secrets"),
            f"--from-file=gateway-api-key={self.tmp / 'gateway.key'}",
            f"--from-file=answer-nonce-secret={self.tmp / 'nonce.secret'}",
            f"--from-file=metrics-token={self.tmp / 'metrics.token'}",
        )
        self.publish_tenants()
        self.kubectl("-n", NS, "apply", "-f", str(BASE / "vllm-pvc.yaml"))
        model = self.config()["PINQ_SEEK_QUESTIONER_MODEL"]
        folder = f"/models/adapters/{model}-{self.sha}"
        write = (
            "import pathlib, sys; d = pathlib.Path(sys.argv[1]); d.mkdir(parents=True, exist_ok=True); "
            "(d / 'adapter_model.safetensors').write_text(sys.argv[2])"
        )
        container = {
            "name": "stage",
            "image": self.image,
            "command": ["python", "-c", write, folder, ADAPTER.decode()],
            "volumeMounts": [{"name": "models", "mountPath": "/models"}],
        }
        volume = {"name": "models", "persistentVolumeClaim": {"claimName": "pinq-seek-models"}}
        spec = {"restartPolicy": "Never", "containers": [container], "volumes": [volume]}
        self.pod(
            NS, "stage-adapter", spec | {"securityContext": {"runAsUser": 1000, "fsGroup": 1000}}
        )
        done = "jsonpath={.status.phase}=Succeeded"
        self.kubectl("-n", NS, "wait", "--for", done, "pod/stage-adapter", "--timeout=120s")
        return "two Secrets, and the adapter's file on the models volume"

    def config(self) -> dict[str, str]:
        rendered = self.kubectl(
            "create", "--dry-run=client", "-o", "json", "-f", str(BASE / "configmap.yaml")
        )
        return json.loads(rendered)["data"]

    def check_03_apply(self) -> str:
        """`kubectl apply -k`: every resource is accepted and the autoscaler brings three replicas."""
        folder = self.tmp / "overlay"
        folder.mkdir()
        base = Path(os.path.relpath(BASE, folder))
        for name, text in overlay(self.image, base, self.sha).items():
            (folder / name).write_text(text)
        applied = self.kubectl("apply", "-k", str(folder)).strip().splitlines()
        self.kubectl("-n", NS, "rollout", "status", "deployment/pinq-seek-vllm", "--timeout=180s")

        def ready() -> bool:
            pods = self.get("pods", "-l", API)["items"]
            started = [c for p in pods for c in p["status"].get("containerStatuses", [])]
            need(not any(c["restartCount"] for c in started), "an API container was restarted")
            return len(self.pods()) == 3

        took = self.wait("three ready API pods", 240, ready)
        return f"{len(applied)} resources; the adapter's bytes were checked; 3 API pods ready after {took:.0f} s"

    def check_04_container(self) -> str:
        """What the security context says is so inside the pod."""
        look = (
            "id -u; (: > /probe) 2>/dev/null && echo writable || echo read-only; (: > /tmp/probe) && echo tmp; "
            "ls /var/run/secrets/kubernetes.io 2>/dev/null || echo no-token; ulimit -Hn"
        )
        name = self.pods()[0]["metadata"]["name"]
        *seen, files = self.kubectl("-n", NS, "exec", name, "--", "sh", "-c", look).split()
        need(seen == ["10001", "read-only", "tmp", "no-token"], f"inside the pod: {seen}")
        need(files == "unlimited" or int(files) >= 3488, f"file descriptors: {files}")
        return "uid 10001, read-only root, /tmp writable, no service account token"

    def check_05_collection(self) -> str:
        """When the tenants Secret is replaced every replica knows a new collection, and refuses a removed key."""
        (self.tmp / "handbook.jsonl").write_text(json.dumps(DOCUMENT) + "\n")
        pod = self.pods()[0]["metadata"]["name"]
        self.kubectl("-n", NS, "cp", str(self.tmp / "handbook.jsonl"), f"{pod}:/tmp/handbook.jsonl")
        register = (
            "cp /etc/pinq-seek/tenants/tenants.json /tmp/t.json && PINQ_SEEK_TENANTS_FILE=/tmp/t.json "
            "pinq-seek collections register --tenant acme --name handbook --file /tmp/handbook.jsonl"
        )
        self.kubectl("-n", NS, "exec", pod, "--", "sh", "-c", register)
        self.kubectl("-n", NS, "cp", f"{pod}:/tmp/t.json", str(self.tmp / "tenants.json"))
        acme, _ = json.loads((self.tmp / "tenants.json").read_text())["tenants"]
        need(acme["collections"] == ["handbook"], f"the copy lists {acme['collections']}")
        (self.tmp / "tenants.json").write_text(json.dumps({"tenants": [acme]}))
        self.publish_tenants()
        for namespace in ("ingress-nginx", "outside"):
            self.kubectl("create", "namespace", namespace)
            idle = {"name": "client", "image": self.image, "command": ["sleep", "3600"]}
            grace = {"terminationGracePeriodSeconds": 0}
            self.pod(namespace, "client", {"containers": [idle], **grace})
            self.kubectl(
                "-n", namespace, "wait", "--for=condition=Ready", "pod/client", "--timeout=60s"
            )
        calls = [self.seek(f"{p['status']['podIP']}:8080") for p in self.pods()]

        replies: list[Any] = []

        def everywhere() -> bool:
            replies[:] = self.client("ingress-nginx", {"calls": calls})
            return all(s == 200 for s, _ in replies)

        try:
            took = self.wait("the collection in every replica", 180, everywhere)
        except Failed as e:
            show = "import json; print([t['collections'] for t in json.load(open('/etc/pinq-seek/tenants/tenants.json'))['tenants']])"
            mounted = self.kubectl("-n", NS, "exec", pod, "--", "python", "-c", show, ok=False)
            raise Failed(f"{e}; mounted: {mounted.strip()}; replies: {replies}") from None
        guest = [self.seek(f"{p['status']['podIP']}:8080", self.revoked) for p in self.pods()]
        refused = [s for s, _ in self.client("ingress-nginx", {"calls": guest})]
        need(refused == [401, 401, 401], f"the removed tenant's key is {refused}, expected 401")
        return f"three replicas read the new Secret within {took:.0f} s, without a restart; the removed key: 401"

    def check_06_answer(self) -> str:
        """Through the Service: an answer with its citation; a wrong key is refused."""
        calls = [
            self.seek("pinq-seek-api.pinq-seek"),
            self.seek("pinq-seek-api.pinq-seek", "x" * 43),
        ]
        (status, text), (refused, _) = self.client("ingress-nginx", {"calls": calls})
        need(status == 200, f"/v1/seek is {status}: {text[:300]}")
        answer = json.loads(text)["answer"]
        need("ten weeks" in answer["text"] and answer["citations"], f"the answer is {answer}")
        need(refused == 401, f"a wrong key is {refused}, expected 401")
        return f"{answer['text']!r}; a wrong key: 401"

    def check_07_one_run_across_replicas(self) -> str:
        """One idempotency key, twelve requests at once to three replicas: one run, seen by all."""
        at = [f"{p['status']['podIP']}:8080" for p in self.pods()]
        replies = self.client(
            "ingress-nginx", {"calls": [self.seek(a, name="same") for a in at * 4]}
        )
        need(all(s == 200 for s, _ in replies), f"statuses {[s for s, _ in replies]}")
        runs = {json.loads(t)["run_id"] for _, t in replies}
        need(len(runs) == 1, f"{len(runs)} runs for one key")
        auth = {"Authorization": f"Bearer {self.key}"}
        stored = [["GET", f"http://{a}/v1/runs/{next(iter(runs))}", auth, None] for a in at]
        found = [s for s, _ in self.client("ingress-nginx", {"calls": stored})]
        need(found == [200, 200, 200], f"GET /v1/runs is {found}")
        return "12 requests, 1 run; each of the three replicas returns it"

    def check_08_network_policy(self) -> str:
        """Who may reach what, tried from inside the pods."""
        health = ["GET", "http://pinq-seek-api.pinq-seek/healthz", {}, None]
        models = ["GET", "http://pinq-seek-vllm.pinq-seek:8000/v1/models", {}, None]
        inside = self.client("ingress-nginx", {"calls": [health, models]})
        need(inside[0][0] == 200, f"the ingress namespace cannot reach the API: {inside[0]}")
        need(inside[1][0] == 0, "the ingress namespace reaches the model server")
        outside = self.client("outside", {"calls": [health, models]})
        need([s for s, _ in outside] == [0, 0], f"another namespace reaches {outside}")
        # the API pod itself: the model server yes, a private address (the cluster's own API) no
        job = {"calls": [models, ["GET", "https://kubernetes.default.svc/version", {}, None]]}
        pod = self.pods()[0]["metadata"]["name"]
        args = ("-n", NS, "exec", "-i", pod, "--", "python", "-c", CLIENT)
        ours, private = json.loads(self.kubectl(*args, stdin=json.dumps(job)))
        need(ours[0] == 200, f"the API cannot reach the model server: {ours}")
        need(
            private[0] == 0 and "timed out" in private[1],
            f"the API reaches a private address: {private}",
        )
        return "the API from the ingress's namespace only; the model server from the API only; no private address"

    def check_09_metrics(self) -> str:
        """/metrics needs its token."""
        url = "http://pinq-seek-api.pinq-seek/metrics"
        token = {"Authorization": f"Bearer {self.metrics}"}
        without, given = self.client(
            "ingress-nginx", {"calls": [["GET", url, {}, None], ["GET", url, token, None]]}
        )
        need(without[0] == 401, f"/metrics without the token is {without[0]}")
        need(
            given[0] == 200 and "seek_inflight" in given[1],
            f"/metrics with the token is {given[0]}",
        )
        return "401 without the token, 200 with it"

    def check_10_rolling_restart(self) -> str:
        """Every pod is replaced while questions keep coming, and none of them fails."""
        before = {p["metadata"]["name"] for p in self.pods()}

        def gone() -> bool:
            return not before & {
                p["metadata"]["name"] for p in self.get("pods", "-l", API)["items"]
            }

        job = json.dumps({"until": "/tmp/stop", "call": self.seek("pinq-seek-api.pinq-seek")})
        args = ("kubectl", "--kubeconfig", str(self.tmp / "kubeconfig"), "-n", "ingress-nginx")
        cmd = [*args, "exec", "-i", "client", "--", "python", "-c", CLIENT]
        load = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert load.stdin and load.stdout
        load.stdin.write(job)
        load.stdin.close()
        try:
            self.kubectl("-n", NS, "rollout", "restart", "deployment/pinq-seek-api")
            self.kubectl(
                "-n", NS, "rollout", "status", "deployment/pinq-seek-api", "--timeout=280s"
            )
            self.wait("the old pods are gone", 120, gone)
            self.kubectl("-n", "ingress-nginx", "exec", "client", "--", "touch", "/tmp/stop")
            replies = json.loads(load.stdout.read())
        finally:
            load.kill()
        bad = [r for r in replies if r[0] != 200]
        need(len(replies) >= 20, f"only {len(replies)} requests were sent")
        need(not bad, f"{len(bad)} of {len(replies)} requests failed: {bad[:3]}")
        return f"three pods replaced; {len(replies)} of {len(replies)} requests answered"

    # ------------------------------------------------------------------------------------ run

    def explain(self) -> None:
        """What the cluster shows after a failure. No Secret is printed."""
        for args in (
            ["get", "pods,pvc,hpa", "-o", "wide"],
            ["get", "events", "--sort-by=.lastTimestamp"],
        ):
            print(self.kubectl("-n", NS, *args, ok=False)[-5000:])
        print(self.kubectl("-n", NS, "logs", "-l", API, "--tail=25", ok=False)[-5000:])


CHECKS = [name for name in vars(Smoke) if name.startswith("check_")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("image", nargs="?", help="a local image with a tag, such as pinq-seek:ci")
    parser.add_argument("--keep", action="store_true", help="leave the cluster running")
    parser.add_argument(
        "--list-checks", action="store_true", help="print the names; needs no cluster"
    )
    args = parser.parse_args(argv)
    if args.list_checks:
        print(*CHECKS, sep="\n")
        return 0
    if not args.image or ":" not in args.image:
        parser.error("name a local image with its tag, such as pinq-seek:ci")
    for tool in ("docker", "kind", "kubectl"):
        if shutil.which(tool) is None:
            parser.error(f"{tool} is not installed")
    cluster = f"pinq-smoke-{secrets.token_hex(3)}"
    with tempfile.TemporaryDirectory(prefix="pinq-k8s-") as folder:
        smoke = Smoke(args.image, cluster, Path(folder).resolve())
        try:
            for name in CHECKS:
                start = time.monotonic()
                try:
                    note = getattr(smoke, name)()
                except (Failed, subprocess.TimeoutExpired) as e:
                    print(f"FAIL {name[6:]}: {e}", flush=True)
                    if name != CHECKS[0]:
                        smoke.explain()
                    return 1
                print(f"PASS {name[6:]} ({time.monotonic() - start:.0f} s): {note}", flush=True)
            print(f"{len(CHECKS)} checks passed", flush=True)
            return 0
        finally:
            if args.keep:
                kubeconfig = Path.cwd() / f"{cluster}.kubeconfig"
                shutil.copy(smoke.tmp / "kubeconfig", kubeconfig)
                print(f"kept: kind cluster {cluster}, kubeconfig {kubeconfig}")
            else:
                run("kind", "delete", "cluster", "--name", cluster, ok=False)


if __name__ == "__main__":
    sys.exit(main())
