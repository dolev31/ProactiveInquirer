#!/usr/bin/env bash
# Smoke test of the Q&D Seek image against a real Docker daemon and the real gateway.
#
#   set -a; . ./.env; set +a      # LITELLM_API_KEY and the gateway URL, loaded, never echoed
#   SMOKE_MCP_PYTHON=/path/to/python-with-mcp scripts/seek/docker_smoke.sh pinq-seek:<sha>
#   scripts/seek/docker_smoke.sh --fake-gateway pinq-seek:<sha>   # no key, no model, no cost
#   scripts/seek/docker_smoke.sh --list-checks      # the check names; needs no Docker
#
# --fake-gateway: every model role is answered by scripts/seek/fake_gateway.py in a second
# container of the image under test (reached on the default bridge; checked on Colima and not
# on Docker Desktop), with keys made for the run. The caller's LITELLM_API_KEY and gateway URL
# are not used. It shows that the plumbing works, not that the answers are good.
#
# It runs the documented path (docs/SEEK_QUICKSTART.md, section 1) against IMAGE, one named
# check after another, and stops at the first check that fails:
#   01 the image runs as uid 10001; pi_eval, pi_run, pinq_train are not importable or on disk
#   02 `pinq-seek --help`
#   03 `tenants add` (key on stdin), `index` of a read-only fixture (.md and .txt), the tenant's collection
#   04 `doctor --offline`, then `doctor` (the gateway's /models: free)
#   05 `serve` with --read-only, --tmpfs /tmp, nofile 4096, --cap-drop ALL, no-new-privileges, the
#      k8s base's limits (4 CPUs, 4 GiB), port published on 127.0.0.1 only; /healthz, the image HEALTHCHECK, /readyz
#   06 a real POST /v1/seek, then the same idempotency key again
#   07 a real MCP session: tools/list, tools/call
#   07b `dossier` and `citing` from the tenant's default collection, over HTTP and over MCP
#   08 a wrong key and no key: 401 in the documented envelope
#   09 `docker restart`: the run, the idempotency key and the collection survive
#   10 `docker stop`: ends within 10 s with exit code 0 or 143 (not 137); no traceback and no secret in the logs
#   11 `docker compose config` of deploy/compose.yaml (and layered with compose.selfhosted.yaml)
#   12 the compose path itself: `compose run` tenants add, index, doctor, `compose up -d`, a real seek,
#      `compose down -v`, on a byte-identical copy of deploy/compose.yaml with a private seek.env
#
# Inputs (environment): LITELLM_API_KEY, and PINQ_SEEK_LLM_BASE_URL or LITELLM_BASE_URL (the
# gateway's /v1 URL). SMOKE_MCP_PYTHON: an interpreter with the `mcp` package (default python3).
# SMOKE_BUDGET_USD (default 0.50), SMOKE_WAIT_S (default 90). SMOKE_HEALTH_TIMEOUT (unset: the image's own
# HEALTHCHECK, untouched): a docker duration such as 30s, for an image running under emulation, where
# starting python takes longer than the image's 3 s timeout.
#
# Credentials reach containers by variable NAME (`-e NAME`), never as a value on a command
# line (check 12's compose env_file is the one exception: a mode-600 file in the temp directory); the tenant key travels on stdin and in a mode-600 header file inside the mode-700 temp
# directory, which the exit trap deletes with every container and volume the run created
# (all carry one label). Nothing is written inside the repository. The real model calls are
# the readiness probe (a few tokens per role) and four seeks, a few thousandths of a dollar
# each; the script sums `usage.cost_usd` and fails past SMOKE_BUDGET_USD.
set -eu
set -o pipefail
umask 077

CHECKS="01_image_uid_and_no_research_packages 02_cli_help 03_tenant_index_collections 04_doctor_offline_and_endpoints 05_serve_hardened_healthy_ready 06_seek_http_and_idempotency 07_mcp_session 07b_formats_dossier_and_citing 08_wrong_key_401 09_restart_persistence 10_graceful_stop_clean_logs 11_compose_config 12_compose_documented_path"

usage() {
  sed -n '2,/^set -eu/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
}

IMAGE=
LIST=0
FAKE=0
for arg in "$@"; do
  case $arg in
    --list-checks) LIST=1 ;;
    --fake-gateway) FAKE=1 ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*)
      echo "docker_smoke.sh: unknown option $arg" >&2
      exit 2
      ;;
    *) IMAGE=$arg ;;
  esac
done

if [ "$LIST" = 1 ]; then
  for c in $CHECKS; do
    echo "$c"
  done
  exit 0
fi

refuse() {
  echo "docker_smoke.sh: $*" >&2
  exit 2
}

[ -n "$IMAGE" ] || refuse "usage: docker_smoke.sh [--list-checks] IMAGE"
command -v python3 >/dev/null 2>&1 || refuse "python3 is required (it parses the JSON responses)"
if [ "$FAKE" = 1 ]; then
  LITELLM_API_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
  GATEWAY_URL= # set when the fake gateway is up
else
  [ -n "${LITELLM_API_KEY:-}" ] || refuse "LITELLM_API_KEY is not set (the gateway key; load it from .env, do not echo it)"
  GATEWAY_URL=${PINQ_SEEK_LLM_BASE_URL:-${LITELLM_BASE_URL:-}}
  [ -n "$GATEWAY_URL" ] || refuse "PINQ_SEEK_LLM_BASE_URL (or LITELLM_BASE_URL) is not set: the gateway's /v1 URL"
fi
export PINQ_SEEK_LLM_BASE_URL=$GATEWAY_URL
export LITELLM_API_KEY
MCP_PY=${SMOKE_MCP_PYTHON:-python3}
BUDGET=${SMOKE_BUDGET_USD:-0.50}
WAIT_S=${SMOKE_WAIT_S:-90}
HEALTH_ARGS=()
if [ -n "${SMOKE_HEALTH_TIMEOUT:-}" ]; then
  HEALTH_ARGS=(--health-timeout "$SMOKE_HEALTH_TIMEOUT")
fi
command -v curl >/dev/null 2>&1 || refuse "curl is required"
command -v docker >/dev/null 2>&1 || refuse "docker is not installed"
docker info >/dev/null 2>&1 || refuse "no Docker daemon is reachable (colima start <profile>, or start Docker)"
docker image inspect "$IMAGE" >/dev/null 2>&1 || refuse "image $IMAGE is not present locally (docker build -f deploy/Dockerfile -t $IMAGE .)"

REPO=$(cd "$(dirname "$0")/../.." && pwd)
RUN_ID=$$-$(date +%s)-$RANDOM
LABEL=pinq.smoke=$RUN_ID
NAME=pinq-smoke-$RUN_ID
SERVE=$NAME-serve
V_RUNS=$NAME-runs
V_COLL=$NAME-collections
V_TEN=$NAME-tenants
V_DOCS=$NAME-docs
TMP=$(mktemp -d "${TMPDIR:-/tmp}/pinq-smoke.XXXXXX")
chmod 700 "$TMP"

# Fresh secrets for this run; the gateway key and the nonce secret reach containers by NAME.
TENANT_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
WRONG_KEY=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')
PINQ_SEEK_ANSWER_NONCE_SECRET=$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')
export TENANT_KEY WRONG_KEY PINQ_SEEK_ANSWER_NONCE_SECRET

CONTAINERS=
VOLUMES=
PROJECT=$NAME-compose
COMPOSE_USED=0
CURRENT=
STEP=
NOTE=
HARDENED_NOTE=
PASSED=0
FAILED=0
SPEND=0
CALLS=0
STARTED=$(date +%s)

cleanup() {
  status=$?
  trap - EXIT
  set +e
  if [ "$status" -ne 0 ] && [ "$FAILED" = 0 ] && [ -n "$CURRENT" ]; then
    FAILED=1
    printf 'FAIL %s: aborted after "%s" (exit %s)\n' "$CURRENT" "$STEP" "$status"
  fi
  case $CURRENT in
    05_* | 06_* | 07_* | 08_* | 09_* | 10_*)
      if [ "$status" -ne 0 ] && docker inspect "$SERVE" >/dev/null 2>&1; then
        echo "--- the service's last log lines (secrets scrubbed) ---"
        docker logs --tail 25 "$SERVE" 2>&1 | scrub
      fi
      ;;
  esac
  if [ "$COMPOSE_USED" = 1 ]; then
    docker compose -p "$PROJECT" down -v --remove-orphans >/dev/null 2>&1
  fi
  for c in $CONTAINERS; do
    docker rm -f "$c" >/dev/null 2>&1
  done
  for c in $(docker ps -aq --filter "label=$LABEL" 2>/dev/null); do
    docker rm -f "$c" >/dev/null 2>&1
  done
  for v in $VOLUMES; do
    docker volume rm -f "$v" >/dev/null 2>&1
  done
  for v in $(docker volume ls -q --filter "label=$LABEL" 2>/dev/null); do
    docker volume rm -f "$v" >/dev/null 2>&1
  done
  rm -rf "$TMP"
  left=$(docker ps -aq --filter "label=$LABEL" 2>/dev/null | wc -l | tr -d ' ')
  leftv=$(docker volume ls -q --filter "label=$LABEL" 2>/dev/null | wc -l | tr -d ' ')
  echo "cleanup: containers left $left, volumes left $leftv, temp directory removed"
  echo "spend (usage.cost_usd of $CALLS real seek calls; the readiness probe's few tokens are not in it): \$$SPEND of \$$BUDGET"
  echo "summary: $PASSED passed, $FAILED failed, $(($(date +%s) - STARTED)) s, image $IMAGE"
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# Replace every secret this run holds by <redacted> (stdin to stdout).
scrub() {
  python3 -c '
import os, sys
text = sys.stdin.read()
for name in ("LITELLM_API_KEY", "PINQ_SEEK_ANSWER_NONCE_SECRET", "TENANT_KEY", "WRONG_KEY"):
    value = os.environ.get(name, "")
    if value:
        text = text.replace(value, "<redacted>")
sys.stdout.write(text)
'
}

die() {
  FAILED=1
  printf 'FAIL %s: %s\n' "$CURRENT" "$*"
  exit 1
}

step() {
  STEP=$*
}

run_check() {
  CURRENT=$1
  NOTE=
  STEP=start
  "check_$1"
  PASSED=$((PASSED + 1))
  printf 'PASS %s: %s\n' "$1" "$NOTE"
  CURRENT=
}

# One-off container: removed on exit, labelled, hardened like the service. Pass -i, -v, -e, -u.
dk_run() {
  docker run --rm --label "$LABEL" --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges "$@"
}

SVC_ENV=(-e PINQ_SEEK_PROFILE=gateway -e PINQ_SEEK_LLM_BASE_URL -e LITELLM_API_KEY -e PINQ_SEEK_ANSWER_NONCE_SECRET
  -e PINQ_SEEK_TENANTS_FILE=/var/lib/pinq-seek/tenants/tenants.json -e PINQ_SEEK_POOL_SIZE=8)
VOL_ARGS=(-v "$V_RUNS:/var/lib/pinq-seek/runs" -v "$V_COLL:/var/lib/pinq-seek/collections" -v "$V_TEN:/var/lib/pinq-seek/tenants")

for v in "$V_RUNS" "$V_COLL" "$V_TEN" "$V_DOCS"; do
  VOLUMES="$VOLUMES $v"
  docker volume create --label "$LABEL" "$v" >/dev/null
done
printf 'Authorization: Bearer %s\n' "$TENANT_KEY" >"$TMP/auth.hdr"
printf 'Authorization: Bearer %s\n' "$WRONG_KEY" >"$TMP/wrong.hdr"
if [ "$FAKE" = 1 ]; then
  CURRENT=fake_gateway
  step "the default bridge's address"
  BRIDGE=$(docker network inspect bridge --format '{{(index .IPAM.Config 0).Gateway}}')
  [ -n "$BRIDGE" ] || die "the default bridge has no gateway address"
  step "start the fake gateway"
  FAKE_NAME=$NAME-gateway
  CONTAINERS="$CONTAINERS $FAKE_NAME"
  FAKE_GATEWAY_KEY=$LITELLM_API_KEY docker run -d --label "$LABEL" --name "$FAKE_NAME" --read-only --cap-drop ALL \
    --security-opt no-new-privileges -p "$BRIDGE::8000" -e FAKE_GATEWAY_KEY --no-healthcheck --entrypoint python \
    "$IMAGE" -c "$(cat "$REPO/scripts/seek/fake_gateway.py")" --host 0.0.0.0 --port 8000 >/dev/null || die "docker could not start the fake gateway"
  fake_port=$(docker port "$FAKE_NAME" 8000/tcp | head -n 1 | sed 's/.*://')
  [ -n "$fake_port" ] || die "no port for the fake gateway"
  GATEWAY_URL=http://$BRIDGE:$fake_port/v1
  export PINQ_SEEK_LLM_BASE_URL=$GATEWAY_URL
  CURRENT=
  sleep 2
fi
echo "docker_smoke: image $IMAGE ($(docker image inspect --format '{{.Id}} {{.Architecture}}/{{.Os}}' "$IMAGE")), daemon $(docker version --format '{{.Server.Version}}' 2>/dev/null), run $RUN_ID"

# ---------------------------------------------------------------------------- helpers

now() {
  python3 -c 'import time; print(time.time())'
}

elapsed_since() {
  python3 -c "import time; print(round(time.time() - $1, 1))"
}

lt() { # lt A B: A < B as numbers
  python3 -c "import sys; sys.exit(0 if float('$1') < float('$2') else 1)"
}

host_port() {
  docker port "$SERVE" 8080/tcp | head -n 1 | sed 's/.*://'
}

# http METHOD PATH OUTFILE [curl args...]: prints the status code (000 when nothing answered)
http() {
  method=$1
  path=$2
  out=$3
  shift 3
  curl -sS --noproxy '*' -m 150 -X "$method" -o "$out" -w '%{http_code}' "$@" "http://127.0.0.1:$PORT$path" 2>/dev/null || true
}

wait_healthy() { # wait_healthy CONTAINER
  step "wait for the image HEALTHCHECK to report healthy"
  t0=$(now)
  while :; do
    h=$(docker inspect --format '{{.State.Health.Status}}' "$1")
    [ "$h" = healthy ] && break
    [ "$h" = unhealthy ] && die "the HEALTHCHECK reports unhealthy"
    lt "$(elapsed_since "$t0")" "$WAIT_S" || die "not healthy after $WAIT_S s (status $h)"
    sleep 1
  done
  HEALTHY_S=$(elapsed_since "$SERVE_T0")
}

wait_ready() {
  step "wait for /readyz = 200"
  t0=$(now)
  while :; do
    code=$(http GET /readyz "$TMP/readyz.json")
    [ "$code" = 200 ] && break
    lt "$(elapsed_since "$t0")" "$WAIT_S" || die "/readyz is $code after $WAIT_S s: $(head -c 300 "$TMP/readyz.json" 2>/dev/null)"
    sleep 1
  done
  READY_S=$(elapsed_since "$SERVE_T0")
  python3 - "$TMP/readyz.json" <<'PY' || die "/readyz body is not {ready: true, profile: gateway}"
import json, sys
d = json.load(open(sys.argv[1]))
assert d["ready"] is True and d["profile"] == "gateway", d
PY
}

# verify_seek FILE DOC WORD: a SeekResponse that cites a fixture document and carries real cost
verify_seek() {
  python3 - "$1" "$2" "$3" <<'PY'
import json
import sys

path, doc, word = sys.argv[1:4]
d = json.load(open(path))
text = (d["answer"].get("text") or "").strip()
assert text, "empty answer"
cites = d["answer"].get("citations") or []
assert cites, "no citations"
evidence = {e["id"]: e for e in d["evidence"]}
docs = []
for c in cites:
    assert c in evidence, "a citation does not resolve to an evidence item"
    docs.append(evidence[c]["doc_id"])
fixture = ("harbor.md", "ferries.txt", "notes/orchard.md")
assert all(x.split("#")[0] in fixture for x in docs), docs
assert any(x.split("#")[0] == doc for x in docs), (doc, docs)
assert word.lower() in text.lower(), "the answer lacks the fixture's fact"
cost = d["usage"]["cost_usd"]
assert cost > 0, cost
print(f"run_id={d['run_id']} cost_usd={cost} cited={','.join(docs)} stop_reason={d['stop_reason']}")
PY
}

field() { # field NAME "k=v k=v ...": the value of NAME in a line of key=value words
  python3 -c "
import sys
for w in sys.argv[2].split():
    if w.startswith(sys.argv[1] + '='):
        print(w.split('=', 1)[1])" "$1" "$2"
}

add_spend() {
  CALLS=$((CALLS + 1))
  SPEND=$(python3 -c "print(round($SPEND + $1, 6))")
  lt "$SPEND" "$BUDGET" || die "spend \$$SPEND reached the budget \$$BUDGET"
}

# ---------------------------------------------------------------------------- checks

# assert_hardened CONTAINER full|compose: the configuration docker holds for it, read back with
# --format. `compose` skips the two settings deploy/compose.yaml does not declare (cap_drop and
# no-new-privileges; the k8s base drops capabilities) and returns what it found in HARDENED_NOTE.
assert_hardened() {
  step "the container's own configuration"
  cfg=$(docker inspect --format 'ro={{.HostConfig.ReadonlyRootfs}} caps={{json .HostConfig.CapDrop}} sec={{json .HostConfig.SecurityOpt}} ulimits={{json .HostConfig.Ulimits}} ports={{json .HostConfig.PortBindings}} priv={{.HostConfig.Privileged}}' "$1")
  case $cfg in *"ro=true"*) ;; *) die "root filesystem is not read-only: $cfg" ;; esac
  if [ "$2" = full ]; then
    case $cfg in *'"ALL"'*) ;; *) die "capabilities are not all dropped: $cfg" ;; esac
    case $cfg in *no-new-privileges*) ;; *) die "no-new-privileges is not set: $cfg" ;; esac
  else
    case $cfg in *'caps=["ALL"]'*) HARDENED_NOTE="cap_drop ALL" ;; *) HARDENED_NOTE="compose.yaml declares no cap_drop and no no-new-privileges; check 05's flags do" ;; esac
  fi
  case $cfg in *'"Hard":4096'*'"Soft":4096'* | *'"Soft":4096'*'"Hard":4096'*) ;; *) die "nofile is not 4096:4096: $cfg" ;; esac
  case $cfg in *"priv=false"*) ;; *) die "the container is privileged" ;; esac
  case $cfg in *'"HostIp":"127.0.0.1"'*) ;; *) die "the port is not published on 127.0.0.1: $cfg" ;; esac
  case $cfg in *'"HostIp":""'* | *'"HostIp":"0.0.0.0"'*) die "a port is published beyond 127.0.0.1: $cfg" ;; esac
}

check_01_image_uid_and_no_research_packages() {
  step "image config user"
  user=$(docker image inspect --format '{{.Config.User}}' "$IMAGE")
  [ "$user" = "10001:10001" ] || die "the image's USER is '$user', expected 10001:10001"
  step "healthcheck declared"
  hc=$(docker image inspect --format '{{if .Config.Healthcheck}}{{index .Config.Healthcheck.Test 0}}{{end}}' "$IMAGE")
  [ "$hc" = CMD ] || die "the image declares no HEALTHCHECK"
  step "uid and gid of the process"
  ids=$(dk_run --entrypoint python "$IMAGE" -c 'import os; print(os.getuid(), os.getgid())')
  [ "$ids" = "10001 10001" ] || die "the container runs as '$ids', expected 10001 10001"
  step "research packages absent"
  proof=$(dk_run --entrypoint python "$IMAGE" -c '
import importlib.util
import os
import sys

import pinq_service.api  # noqa: F401
import pinq_service.cli  # noqa: F401

names = ("pi_eval", "pi_run", "pinq_train")
found = [m for m in names if importlib.util.find_spec(m)]
loaded = sorted({m.split(".")[0] for m in sys.modules} & set(names))
on_disk = [p for p in ("/opt/venv/bin/pi",) if os.path.exists(p)]
for root, dirs, files in os.walk("/opt/venv"):
    on_disk += [os.path.join(root, n) for n in dirs + files if n.startswith(names)]
for name in names:
    try:
        __import__(name)
    except ImportError:
        continue
    found.append(name + " (imported)")
print("absent" if not (found or loaded or on_disk) else f"PRESENT {found} {loaded} {on_disk[:5]}")
') || die "the service does not import in the image"
  [ "$proof" = absent ] || die "$proof"
  NOTE="USER 10001:10001, HEALTHCHECK declared, uid/gid 10001/10001, pi_eval/pi_run/pinq_train not importable and no such file under /opt/venv"
}

check_02_cli_help() {
  step "pinq-seek --help"
  help=$(dk_run "$IMAGE" --help) || die "pinq-seek --help exits non-zero"
  for word in serve doctor index tenants; do
    case $help in *"$word"*) ;; *) die "--help does not list '$word'" ;; esac
  done
  NOTE="--help exits 0 and lists serve, doctor, index, tenants"
}

check_03_tenant_index_collections() {
  step "tenants add, the key on stdin"
  added=$(printf '%s' "$TENANT_KEY" | dk_run -i "${SVC_ENV[@]}" "${VOL_ARGS[@]}" "$IMAGE" tenants add --id smoke --key-file /dev/stdin) ||
    die "tenants add failed"
  case $added in *"added tenant smoke"*) ;; *) die "unexpected tenants add output: $added" ;; esac
  step "write the fixture into a volume"
  dk_run -i -u 0 --entrypoint python -v "$V_DOCS:/docs" "$IMAGE" - <<'PY' || die "could not write the fixture"
import pathlib

d = pathlib.Path("/docs")
(d / "notes").mkdir(exist_ok=True)
(d / "harbor.md").write_text(
    "# Port of Velmora\n\n## Founding\nThe Port of Velmora was founded in 1874 by the shipwright "
    "Anselm Quillfeather.\n\n## Lighthouse\nThe Kestrel Point lighthouse was built in 1891 and "
    "is 42 metres tall.\n"
)
(d / "ferries.txt").write_text(
    "The Velmora-Dunmere ferry runs twice a day and the crossing takes 95 minutes. "
    "The ferry operator is Saltmarsh Lines.\n"
)
(d / "notes" / "orchard.md").write_text(
    "# Brindlewood orchard\n\nThe orchard grows Harrowgate Russet apples.\n"
)
PY
  step "index the fixture, mounted read-only"
  idx1=$(dk_run "${SVC_ENV[@]}" "${VOL_ARGS[@]}" -v "$V_DOCS:/docs:ro" "$IMAGE" index /docs --tenant smoke --name smoke-docs --default) ||
    die "index failed"
  case $idx1 in *"indexed smoke/smoke-docs: 4 docs from 3 files"*) ;; *) die "unexpected index output: $idx1" ;; esac
  sha1=$(printf '%s\n' "$idx1" | sed -n 's/.*sha256 \([0-9a-f]\{64\}\).*/\1/p' | head -n 1)
  [ -n "$sha1" ] || die "index printed no sha256"
  step "index again: the same files give the same sha256"
  idx2=$(dk_run "${SVC_ENV[@]}" "${VOL_ARGS[@]}" -v "$V_DOCS:/docs:ro" "$IMAGE" index /docs --tenant smoke --name smoke-docs --default)
  sha2=$(printf '%s\n' "$idx2" | sed -n 's/.*sha256 \([0-9a-f]\{64\}\).*/\1/p' | head -n 1)
  [ "$sha1" = "$sha2" ] || die "re-indexing changed the collection's sha256"
  step "the tenant sees the collection"
  seen=$(dk_run -i --entrypoint python "${VOL_ARGS[@]}" "$IMAGE" - <<'PY'
import json

tenants = json.load(open("/var/lib/pinq-seek/tenants/tenants.json"))["tenants"]
print(" ".join(t["id"] + ":" + ",".join(t["collections"]) for t in tenants))
PY
  )
  [ "$seen" = "smoke:smoke-docs" ] || die "the tenants file lists '$seen', expected smoke:smoke-docs"
  NOTE="tenants add from stdin; 4 docs from 3 files indexed from a read-only mount, sha256 ${sha1%????????????????????????????????????????????????????????}... stable on re-index; tenant smoke sees collection smoke-docs"
}

check_04_doctor_offline_and_endpoints() {
  step "doctor --offline"
  off=$(dk_run "${SVC_ENV[@]}" "${VOL_ARGS[@]}" "$IMAGE" doctor --offline) || die "doctor --offline failed: $(printf '%s\n' "$off" | grep -E '^(FAIL|ERROR|  *fix)' | head -n 6 | scrub)"
  case $off in *"0 failed"*) ;; *) die "doctor --offline did not report 0 failed" ;; esac
  step "doctor (the gateway's /models; free)"
  on=$(dk_run "${SVC_ENV[@]}" "${VOL_ARGS[@]}" "$IMAGE" doctor) ||
    die "doctor failed: $(printf '%s\n' "$on" | grep -E '^(FAIL|  *fix)' | head -n 6 | scrub) (a ConnectError inside the container is its DNS: docs/SEEK.md, Verified build)"
  case $on in *"0 failed"*) ;; *) die "doctor did not report 0 failed" ;; esac
  models=$(printf '%s\n' "$on" | sed -n 's/.*gateway endpoint *reachable; key accepted; \([0-9]*\) model.*/\1/p')
  [ -n "$models" ] || die "doctor did not confirm the gateway endpoint"
  NOTE="doctor --offline: 0 failed; doctor: gateway reachable, key accepted, $models models listed, role models listed"
}

check_05_serve_hardened_healthy_ready() {
  step "start the service"
  CONTAINERS="$CONTAINERS $SERVE"
  SERVE_T0=$(now)
  docker run -d --label "$LABEL" --name "$SERVE" \
    --read-only --tmpfs /tmp --ulimit nofile=4096:4096 --cap-drop ALL --security-opt no-new-privileges \
    --cpus 4 --memory 4g \
    -p 127.0.0.1::8080 ${HEALTH_ARGS[@]+"${HEALTH_ARGS[@]}"} "${SVC_ENV[@]}" "${VOL_ARGS[@]}" "$IMAGE" >/dev/null || die "docker could not start the service"
  assert_hardened "$SERVE" full
  PORT=$(host_port)
  [ -n "$PORT" ] || die "no host port for 8080"
  wait_healthy "$SERVE"
  step "/healthz"
  [ "$(http GET /healthz "$TMP/healthz.json")" = 200 ] || die "/healthz is not 200"
  wait_ready
  step "enforcement inside the running container"
  inside=$(docker exec "$SERVE" sh -c 'id -u; ulimit -Hn; (: > /rootfs-write-probe) 2>/dev/null && echo rootfs-writable || echo rootfs-readonly; (: > /tmp/tmp-write-probe) && echo tmp-writable')
  [ "$inside" = "10001
4096
rootfs-readonly
tmp-writable" ] || die "inside the container: $(printf '%s' "$inside" | tr '\n' ' ')"
  NOTE="4 CPUs and 4 GiB, read-only rootfs enforced (write refused, /tmp writable), uid 10001, nofile 4096, all caps dropped, no-new-privileges, 127.0.0.1:$PORT only; HEALTHCHECK healthy ${HEALTHY_S}s after start, /healthz 200, /readyz 200 ${READY_S}s after start"
}

SEEK_BODY='{"need": "Who founded the Port of Velmora, and in what year?", "sources": [{"type": "hosted", "collection": "smoke-docs"}], "limits": {"deadline_ms": 60000}, "idempotency_key": "smoke-1"}'

check_06_seek_http_and_idempotency() {
  step "POST /v1/seek"
  printf '%s' "$SEEK_BODY" >"$TMP/req1.json"
  code=$(http POST /v1/seek "$TMP/seek1.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' -d "@$TMP/req1.json")
  [ "$code" = 200 ] || die "POST /v1/seek is $code: $(head -c 300 "$TMP/seek1.json" 2>/dev/null | scrub)"
  got=$(verify_seek "$TMP/seek1.json" harbor.md quillfeather) || die "the answer is not a grounded response"
  RUN1=$(field run_id "$got")
  add_spend "$(field cost_usd "$got")"
  step "the same idempotency key again"
  code=$(http POST /v1/seek "$TMP/seek1b.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' -d "@$TMP/req1.json")
  [ "$code" = 200 ] || die "the replay is $code"
  [ "$(python3 -c "import json; print(json.load(open('$TMP/seek1b.json'))['run_id'])")" = "$RUN1" ] || die "the replay returned another run_id"
  step "a collection the tenant does not have"
  code=$(http POST /v1/seek "$TMP/forbidden.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' \
    -d '{"need": "x", "sources": [{"type": "hosted", "collection": "not-enabled"}]}')
  [ "$code" = 403 ] || die "an unlisted collection is $code, expected 403"
  NOTE="200 with a cited fixture document (harbor.md) and the fact in the answer; $got; same key again: same run_id; unlisted collection: 403"
}

MCP_CLIENT='
import asyncio
import json
import os
import sys

from mcp import ClientSession

try:
    from mcp.client.streamable_http import streamablehttp_client as connect
except ImportError:  # a newer mcp renamed it
    from mcp.client.streamable_http import streamable_http_client as connect

url, out_path, need, collection = sys.argv[1:5]  # collection "-": name no source


async def main() -> None:
    headers = {"Authorization": "Bearer " + os.environ["SEEK_API_KEY"]}
    async with connect(url, headers=headers) as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            tools = [t.name for t in (await session.list_tools()).tools]
            args = {"need": need}
            if collection != "-":
                args["sources"] = [{"type": "hosted", "collection": collection}]
            result = await session.call_tool("seek_information", args)
            with open(out_path, "w") as f:
                json.dump(result.structuredContent, f)
            with open(out_path + ".txt", "w") as f:
                f.write("\n".join(getattr(c, "text", "") for c in result.content))
            print(json.dumps({"tools": tools, "is_error": bool(result.isError)}))


asyncio.run(asyncio.wait_for(main(), 150))
'

check_07_mcp_session() {
  step "the MCP client can be imported"
  "$MCP_PY" -c 'import mcp' 2>/dev/null || die "$MCP_PY has no mcp package: set SMOKE_MCP_PYTHON to an interpreter that has it"
  printf '%s' "$MCP_CLIENT" >"$TMP/mcp_client.py"
  step "initialize, tools/list, tools/call"
  listing=$(SEEK_API_KEY=$TENANT_KEY "$MCP_PY" "$TMP/mcp_client.py" "http://127.0.0.1:$PORT/mcp" "$TMP/mcp1.json" \
    "How tall is the Kestrel Point lighthouse?" smoke-docs 2>"$TMP/mcp.err") || die "the MCP session failed: $(tail -n 3 "$TMP/mcp.err" | scrub)"
  [ "$listing" = '{"tools": ["seek_information"], "is_error": false}' ] || die "unexpected tools/list or tools/call result: $listing"
  got=$(verify_seek "$TMP/mcp1.json" harbor.md 42) || die "the MCP result is not a grounded response"
  add_spend "$(field cost_usd "$got")"
  NOTE="tools/list is exactly [seek_information]; tools/call returned a SeekResponse that cites harbor.md and answers 42 m; $got"
}

check_07b_formats_dossier_and_citing() {
  need="Who founded the Port of Velmora, and in what year?"
  seen=
  for fmt in dossier citing; do
    step "HTTP, $fmt, no sources named"
    printf '{"need": "%s", "context": "I am writing about the port.", "want": {"format": "%s"}}' "$need" "$fmt" >"$TMP/req-$fmt.json"
    code=$(http POST /v1/seek "$TMP/seek-$fmt.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' -d "@$TMP/req-$fmt.json")
    [ "$code" = 200 ] || die "POST /v1/seek ($fmt) is $code: $(head -c 300 "$TMP/seek-$fmt.json" 2>/dev/null | scrub)"
    got=$(verify_seek "$TMP/seek-$fmt.json" harbor.md quillfeather) || die "the $fmt answer is not grounded"
    add_spend "$(field cost_usd "$got")"
    status=$(python3 -c "import json; print((json.load(open('$TMP/seek-$fmt.json')).get('dossier') or {}).get('status', 'absent'))")
    case $fmt-$status in
      dossier-ok | citing-absent) ;;
      *) die "the $fmt response's dossier block is '$status'" ;;
    esac
    step "MCP, $fmt, no sources named"
    SEEK_API_KEY=$TENANT_KEY "$MCP_PY" "$TMP/mcp_client.py" "http://127.0.0.1:$PORT/mcp?format=$fmt" "$TMP/mcp-$fmt.json" \
      "$need" - >"$TMP/mcp-$fmt.listing" 2>"$TMP/mcp.err" || die "the MCP session ($fmt) failed: $(tail -n 3 "$TMP/mcp.err" | scrub)"
    grep -F -q '"is_error": false' "$TMP/mcp-$fmt.listing" || die "the MCP call ($fmt) is an error: $(head -c 300 "$TMP/mcp-$fmt.json.txt" | scrub)"
    grep -F -q Quillfeather "$TMP/mcp-$fmt.json.txt" || die "the MCP text ($fmt) lacks the fixture's fact"
    grep -E -q '\[E[0-9]+\]' "$TMP/mcp-$fmt.json.txt" || die "the MCP text ($fmt) cites nothing"
    seen="$seen $fmt:HTTP,MCP"
  done
  NOTE="from the tenant's default collection, grounded and cited:$seen"
}

check_08_wrong_key_401() {
  for hdr in wrong.hdr none; do
    step "a request with $hdr"
    if [ "$hdr" = none ]; then
      code=$(http POST /v1/seek "$TMP/401.json" -H 'Content-Type: application/json' -d "@$TMP/req1.json")
    else
      code=$(http POST /v1/seek "$TMP/401.json" -H "@$TMP/$hdr" -H 'Content-Type: application/json' -d "@$TMP/req1.json")
    fi
    [ "$code" = 401 ] || die "$hdr: status $code, expected 401"
    python3 - "$TMP/401.json" <<'PY' || die "$hdr: the 401 body is not {error: {code: unauthorized, message}}"
import json
import sys

d = json.load(open(sys.argv[1]))
assert list(d) == ["error"] and d["error"]["code"] == "unauthorized" and d["error"]["message"], d
PY
  done
  code=$(http GET /v1/runs/run_00000000000000000000000000000000 "$TMP/404.json" -H "@$TMP/auth.hdr")
  [ "$code" = 404 ] || die "an unknown run is $code, expected 404"
  NOTE="a wrong key and no key: 401 {\"error\": {\"code\": \"unauthorized\", ...}}; an unknown run id: 404"
}

check_09_restart_persistence() {
  step "docker restart"
  before=$(docker inspect --format '{{.State.StartedAt}}' "$SERVE")
  SERVE_T0=$(now)
  docker restart -t 10 "$SERVE" >/dev/null || die "docker restart failed"
  after=$(docker inspect --format '{{.State.StartedAt}}' "$SERVE")
  [ "$before" != "$after" ] || die "the container did not restart"
  PORT=$(host_port)
  wait_healthy "$SERVE"
  wait_ready
  step "GET the earlier run"
  code=$(http GET "/v1/runs/$RUN1" "$TMP/run1.json" -H "@$TMP/auth.hdr")
  [ "$code" = 200 ] || die "GET /v1/runs/$RUN1 is $code after the restart"
  python3 - "$TMP/seek1.json" "$TMP/run1.json" <<'PY' || die "the stored run differs from the response"
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
assert a["run_id"] == b["run_id"] and a["answer"] == b["answer"], (a["run_id"], b["run_id"])
PY
  step "the same idempotency key after the restart"
  code=$(http POST /v1/seek "$TMP/seek1c.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' -d "@$TMP/req1.json")
  [ "$code" = 200 ] || die "the replay after the restart is $code"
  [ "$(python3 -c "import json; print(json.load(open('$TMP/seek1c.json'))['run_id'])")" = "$RUN1" ] || die "the replay after the restart ran again"
  step "a new question against the collection"
  printf '%s' '{"need": "How long does the Velmora-Dunmere ferry crossing take, and who operates the ferry?", "sources": [{"type": "hosted", "collection": "smoke-docs"}], "limits": {"deadline_ms": 60000}, "idempotency_key": "smoke-2"}' >"$TMP/req2.json"
  code=$(http POST /v1/seek "$TMP/seek2.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' -d "@$TMP/req2.json")
  [ "$code" = 200 ] || die "a new seek after the restart is $code: $(head -c 300 "$TMP/seek2.json" 2>/dev/null | scrub)"
  got=$(verify_seek "$TMP/seek2.json" ferries.txt 95) || die "the post-restart answer is not grounded in the collection"
  add_spend "$(field cost_usd "$got")"
  NOTE="new process (StartedAt changed), healthy ${HEALTHY_S}s and /readyz 200 ${READY_S}s after the restart; GET /v1/runs/$RUN1 = 200 with the same answer; the same idempotency key returns the same run_id; the collection answers a new question ($got)"
}

check_10_graceful_stop_clean_logs() {
  step "docker stop -t 10"
  t0=$(now)
  docker stop -t 10 "$SERVE" >/dev/null || die "docker stop failed"
  took=$(elapsed_since "$t0")
  lt "$took" 10 || die "stop took $took s (the 10 s grace was used up)"
  code=$(docker inspect --format '{{.State.ExitCode}}' "$SERVE")
  # 0 where PID 1 survives the signal uvicorn re-raises, 143 where it does not (an init as PID 1,
  # or the amd64 image under QEMU); 137 is SIGKILL after the grace period
  case $code in
    0 | 143) ;;
    *) die "exit code $code, expected 0 or 143 (137 would be SIGKILL after the grace)" ;;
  esac
  step "the container's logs"
  docker logs "$SERVE" >"$TMP/serve.log" 2>&1
  for line in "Application shutdown complete" "Finished server process"; do
    grep -F -q "$line" "$TMP/serve.log" || die "the log has no '$line': not a graceful shutdown"
  done
  if grep -q 'Traceback' "$TMP/serve.log"; then die "the log contains a traceback"; fi
  leaked=$(python3 - "$TMP/serve.log" <<'PY'
import os
import sys

text = open(sys.argv[1], errors="replace").read()
names = ("LITELLM_API_KEY", "PINQ_SEEK_ANSWER_NONCE_SECRET", "TENANT_KEY", "WRONG_KEY")
print("yes" if any(os.environ[n] and os.environ[n] in text for n in names) else "no")
PY
  )
  [ "$leaked" = no ] || die "a secret appears in the container's logs"
  lines=$(wc -l <"$TMP/serve.log" | tr -d ' ')
  NOTE="stopped in ${took}s with exit code $code; the log ($lines lines) ends 'Application shutdown complete', no traceback, none of the gateway key, nonce secret, tenant key or wrong key appears in it (checked by value; reported yes/no only)"
}

check_11_compose_config() {
  step "docker compose is available"
  docker compose version >/dev/null 2>&1 || die "the docker compose plugin is not installed"
  step "compose.yaml beside a placeholder seek.env"
  mkdir -p "$TMP/compose/deploy"
  cp "$REPO/deploy/compose.yaml" "$TMP/compose/deploy/compose.yaml"
  cmp -s "$REPO/deploy/compose.yaml" "$TMP/compose/deploy/compose.yaml" || die "the copy differs from deploy/compose.yaml"
  printf '%s\n' 'PINQ_SEEK_LLM_BASE_URL=https://gateway.invalid/v1' 'LITELLM_API_KEY=placeholder-key' \
    'PINQ_SEEK_ANSWER_NONCE_SECRET=placeholder-nonce' >"$TMP/compose/deploy/seek.env"
  cfg=$(docker compose -f "$TMP/compose/deploy/compose.yaml" config 2>&1) || die "docker compose config failed: $(printf '%s' "$cfg" | head -n 5)"
  for want in "read_only: true" "host_ip: 127.0.0.1" "published: \"8080\"" "PINQ_SEEK_PROFILE: gateway" "soft: 4096" "hard: 4096" "tmpfs:
      - /tmp"; do
    case $cfg in *"$want"*) ;; *) die "the resolved compose file lacks '$want'" ;; esac
  done
  step "compose.yaml with compose.selfhosted.yaml"
  cp "$REPO/deploy/compose.selfhosted.yaml" "$TMP/compose/deploy/compose.selfhosted.yaml"
  QUESTIONER_ADAPTER_SHA=$(printf '%064d' 0) docker compose -f "$TMP/compose/deploy/compose.yaml" -f "$TMP/compose/deploy/compose.selfhosted.yaml" config >/dev/null 2>"$TMP/compose.err" ||
    die "compose.yaml with compose.selfhosted.yaml does not resolve: $(head -n 3 "$TMP/compose.err")"
  NOTE="deploy/compose.yaml (byte-identical copy) resolves: read_only, loopback-only port, nofile, tmpfs /tmp, profile gateway; layered with compose.selfhosted.yaml it resolves too (neither is brought up here)"
}

dc() {
  docker compose -p "$PROJECT" -f "$TMP/compose-up/deploy/compose.yaml" -f "$TMP/compose-up/deploy/compose.smoke.yaml" "$@"
}

check_12_compose_documented_path() {
  step "compose.yaml and a private seek.env"
  docker compose version >/dev/null 2>&1 || die "the docker compose plugin is not installed"
  mkdir -p "$TMP/compose-up/deploy"
  cp "$REPO/deploy/compose.yaml" "$TMP/compose-up/deploy/compose.yaml"
  cmp -s "$REPO/deploy/compose.yaml" "$TMP/compose-up/deploy/compose.yaml" || die "the copy differs from deploy/compose.yaml"
  printf '%s\n' "PINQ_SEEK_LLM_BASE_URL=$GATEWAY_URL" "LITELLM_API_KEY=$LITELLM_API_KEY" "PINQ_SEEK_ANSWER_NONCE_SECRET=$PINQ_SEEK_ANSWER_NONCE_SECRET" >"$TMP/compose-up/deploy/seek.env"
  # the only differences from the documented run: the image under test is used as built (no
  # rebuild), and the host port is chosen by Docker so that two runs cannot collide on 8080
  hc=
  if [ -n "${SMOKE_HEALTH_TIMEOUT:-}" ]; then
    hc="    healthcheck:
      timeout: $SMOKE_HEALTH_TIMEOUT"
  fi
  cat >"$TMP/compose-up/deploy/compose.smoke.yaml" <<YAML
services:
  api:
    image: $IMAGE
    pull_policy: never
    ports: !override
      - "127.0.0.1::8080"
$hc
YAML
  COMPOSE_USED=1
  step "compose run: tenants add"
  printf '%s' "$TENANT_KEY" | dc run --rm -T api tenants add --id dev --key-file /dev/stdin >"$TMP/c-add.txt" 2>&1 || die "compose run tenants add failed: $(tail -n 3 "$TMP/c-add.txt" | scrub)"
  step "compose run: index"
  dc run --rm -T -v "$V_DOCS:/docs:ro" api index /docs --tenant dev --name my-docs >"$TMP/c-index.txt" 2>&1 || die "compose run index failed: $(tail -n 3 "$TMP/c-index.txt" | scrub)"
  grep -F -q "indexed dev/my-docs: 4 docs from 3 files" "$TMP/c-index.txt" || die "unexpected index output"
  step "compose run: doctor"
  dc run --rm -T api doctor >"$TMP/c-doctor.txt" 2>&1 || die "compose run doctor failed: $(grep -E '^(FAIL|  *fix)' "$TMP/c-doctor.txt" | head -n 4 | scrub)"
  grep -F -q "0 failed" "$TMP/c-doctor.txt" || die "doctor did not report 0 failed"
  step "compose up -d"
  SERVE_T0=$(now)
  dc up -d >"$TMP/c-up.txt" 2>&1 || die "compose up failed: $(tail -n 3 "$TMP/c-up.txt" | scrub)"
  cid=$(dc ps -q api)
  [ -n "$cid" ] || die "compose started no api container"
  assert_hardened "$cid" compose
  policy=$(docker inspect --format '{{.HostConfig.RestartPolicy.Name}}' "$cid")
  [ "$policy" = unless-stopped ] || die "restart policy is '$policy', expected unless-stopped"
  PORT=$(docker port "$cid" 8080/tcp | head -n 1 | sed 's/.*://')
  [ -n "$PORT" ] || die "no host port for 8080"
  wait_healthy "$cid"
  wait_ready
  step "a real seek through the compose service"
  sed 's/smoke-docs/my-docs/; s/smoke-1/smoke-c1/' "$TMP/req1.json" >"$TMP/req3.json"
  code=$(http POST /v1/seek "$TMP/seek3.json" -H "@$TMP/auth.hdr" -H 'Content-Type: application/json' -d "@$TMP/req3.json")
  [ "$code" = 200 ] || die "POST /v1/seek through compose is $code: $(head -c 300 "$TMP/seek3.json" 2>/dev/null | scrub)"
  got=$(verify_seek "$TMP/seek3.json" harbor.md quillfeather) || die "the compose service's answer is not grounded"
  add_spend "$(field cost_usd "$got")"
  step "compose down -v"
  dc down -v --remove-orphans >"$TMP/c-down.txt" 2>&1 || die "compose down failed"
  left=$(docker volume ls -q --filter "label=com.docker.compose.project=$PROJECT" | wc -l | tr -d ' ')
  [ "$left" = 0 ] || die "$left compose volumes left after down -v"
  NOTE="documented compose path on a byte-identical deploy/compose.yaml: run tenants add, index, doctor (0 failed), up -d; read-only rootfs, nofile 4096, 127.0.0.1 only, restart unless-stopped ($HARDENED_NOTE); healthy ${HEALTHY_S}s and ready ${READY_S}s after up; a real seek cites harbor.md ($got); down -v removed its volumes"
}

for c in $CHECKS; do
  run_check "$c"
done
[ "$FAILED" = 0 ] || exit 1
echo "all $PASSED checks passed"
