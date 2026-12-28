"""pinq_service.retrieval imports without fastembed (the optional `hybrid` extra) and without
litellm: every module, and the hosted source that uses them, loads in a fresh interpreter where
`import fastembed` raises, and only constructing a FastEmbedEmbedder needs it, saying which
extra provides it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"

_PROBE = """
import importlib, json, pkgutil, sys, types
if sys.argv[1] == "poison":
    sys.modules["fastembed"] = None  # any `import fastembed` now raises ImportError
import pinq_service.retrieval as package
mods = sorted(
    i.name for i in pkgutil.walk_packages(package.__path__, prefix="pinq_service.retrieval.")
)
for m in mods:
    importlib.import_module(m)
importlib.import_module("pinq_service.sources.hosted")  # the service's user of the package
loaded = {m: isinstance(sys.modules.get(m), types.ModuleType) for m in ("fastembed", "litellm")}
outcome = "not tried"
if sys.argv[1] == "poison":  # never construct a real model here: it may download one
    from pinq_service.retrieval.embedder import FastEmbedEmbedder
    try:
        FastEmbedEmbedder()
        outcome = "constructed"
    except ImportError as e:
        outcome = "ImportError: " + str(e)
print(json.dumps({"mods": mods, "loaded": loaded, "outcome": outcome}))
"""


def _probe(mode: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["PYTHONPATH"] = str(SRC)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, mode],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_every_retrieval_module_imports_with_fastembed_poisoned() -> None:
    report = _probe("poison")
    want = {f"pinq_service.retrieval.{m}" for m in ("embedder", "dense", "fusion", "hybrid")}
    assert want <= set(report["mods"])  # non-vacuous: the walk found the modules
    assert report["loaded"] == {"fastembed": False, "litellm": False}
    assert report["outcome"].startswith("ImportError: ")
    assert '"hybrid" extra' in report["outcome"]


def test_importing_the_modules_never_imports_fastembed() -> None:
    # Where fastembed is installed (the measurement's venv) this is the stronger check: present
    # on disk, still not loaded by any module import.
    report = _probe("plain")
    assert report["loaded"]["fastembed"] is False and report["loaded"]["litellm"] is False
