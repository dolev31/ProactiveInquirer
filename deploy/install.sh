#!/bin/sh
# Install Q&D Seek into a fresh virtualenv from the hashed locks: the image build
# (deploy/Dockerfile) and the installability test (tests/seek/test_deploy_install.py) both run
# exactly this.
#
#   deploy/install.sh VENV SOURCE_DIR      (SOURCE_DIR holds pyproject.toml, README.md, src/, deploy/)
#
# EXTRAS=hybrid also installs fastembed for hybrid collections (deploy/requirements.hybrid.lock,
# hash-checked); unset or empty, nothing beyond the service is installed.
#
# Python 3.12 or 3.13: PYTHON names the interpreter; without it, the first that fits of python3,
# python3.13, python3.12 and one that uv has installed. Nothing is installed with another version.
#
# 1. every third-party package from deploy/requirements.service.lock, hash-checked, no
#    resolution (--no-deps: the lock is the complete set);
# 2. the project itself, --no-deps, built with the hash-pinned setuptools
#    (deploy/requirements.build.lock), which is then removed;
# 3. the research-only packages are deleted (pi_eval: the gold scorer; pi_run: the sweep
#    runner; pinq_train: the trainers) with the `pi` entry point: the service imports none of
#    them, and an image that holds the scorer is one import away from gold code;
# 4. proof: the API and the CLI import, and the three packages are not importable.
set -eu
if [ $# -ne 2 ]; then
  echo "usage: [PYTHON=...] sh deploy/install.sh VENV SOURCE_DIR   (from a checkout: .venv-seek .)" >&2
  exit 2
fi
VENV=$1
SRC=$2
EXTRAS=${EXTRAS:-}
case $EXTRAS in
  '' | hybrid) ;;
  *)
    echo "install.sh: EXTRAS=$EXTRAS is not an extra this script installs: hybrid, or unset. Nothing was installed." >&2
    exit 2
    ;;
esac

# prints the interpreter's version; fails when it is not one the locks are for (pyproject.toml)
version() {
  "$1" -c 'import sys
print(sys.version.split()[0])
sys.exit(not (3, 12) <= sys.version_info < (3, 14))' 2>/dev/null
}
TRIED=""
PICKED=""
try() {
  command -v "$1" >/dev/null 2>&1 || return 0
  if V=$(version "$1"); then PICKED=$1; else TRIED="$TRIED${TRIED:+, }$1 is ${V:-not a working Python}"; fi
}
if [ -n "${PYTHON:-}" ]; then
  try "$PYTHON"
else
  for P in python3 python3.13 python3.12; do
    [ -n "$PICKED" ] || try "$P"
  done
  if [ -z "$PICKED" ] && command -v uv >/dev/null 2>&1; then
    P=$(uv python find 3.12 2>/dev/null) && try "$P"
  fi
fi
if [ -z "$PICKED" ]; then
  {
    echo "install.sh: Q&D Seek needs Python 3.12 or 3.13 (${TRIED:-${PYTHON:-python3} is not found}). Nothing was installed."
    echo "  With uv:  uv python install 3.12   then run this command again"
    echo "  Or name one you have:  PYTHON=/path/to/python3.12 sh deploy/install.sh $VENV $SRC"
  } >&2
  exit 1
fi
if [ -f "$VENV/pyvenv.cfg" ] && ! V=$(version "$VENV/bin/python"); then
  echo "install.sh: $VENV is already an environment, with Python ${V:-that does not run}, not 3.12 or 3.13:" \
    "delete it, or name another directory. Nothing was installed." >&2
  exit 1
fi
"$PICKED" -m venv "$VENV"
PIP="$VENV/bin/python -m pip --no-cache-dir --disable-pip-version-check --no-input"
$PIP install --require-hashes --no-deps -r "$SRC/deploy/requirements.build.lock"
$PIP install --require-hashes --no-deps -r "$SRC/deploy/requirements.service.lock"
if [ "$EXTRAS" = hybrid ]; then
  $PIP install --require-hashes --no-deps -r "$SRC/deploy/requirements.hybrid.lock"
  "$VENV/bin/python" -c 'import fastembed'
fi
$PIP install --no-deps --no-build-isolation "$SRC"
$PIP uninstall -y setuptools
SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
rm -rf "$SITE/pi_eval" "$SITE/pi_run" "$SITE/pinq_train" "$VENV/bin/pi"
"$VENV/bin/python" - <<'PY'
import importlib.util
import sys

import pinq_service.api  # noqa: F401
import pinq_service.cli  # noqa: F401

present = [m for m in ("pi_eval", "pi_run", "pinq_train") if importlib.util.find_spec(m)]
loaded = sorted({m.split(".")[0] for m in sys.modules} & {"pi_eval", "pi_run", "pinq_train"})
if present or loaded:
    sys.exit(f"research packages present {present} or loaded {loaded}")
print("install ok: pinq_service.api and pinq_service.cli import; pi_eval, pi_run, pinq_train absent")
PY
