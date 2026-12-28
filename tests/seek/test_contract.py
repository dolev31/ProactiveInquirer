"""pinq_service consumes the research code; it is never a party to its evaluation.

The service may import `pinq` and `pinq_adapters`, but never the gold-only `pi_eval`, the
experiment runner `pi_run`, or the trainers in `pinq_train`. `lint-imports` enforces this
statically; these tests keep the contract itself alive (a deleted contract passes silently)
and check the runtime truth in a clean interpreter, which also catches an import performed
by a third-party dependency that the static graph cannot see.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
FORBIDDEN = ("pi_eval", "pi_run", "pinq_train")

# Imports every module of pinq_service (plus any EXTRA, used to prove the probe can see a
# leak) and reports which forbidden top-level packages ended up in sys.modules.
_PROBE = """
import importlib, json, pkgutil, sys
forbidden = set(sys.argv[1].split(","))
for extra in filter(None, sys.argv[2].split(",")):
    importlib.import_module(extra)
import pinq_service
imported = ["pinq_service"]
for info in pkgutil.walk_packages(pinq_service.__path__, prefix="pinq_service."):
    importlib.import_module(info.name)
    imported.append(info.name)
leaked = sorted(m for m in sys.modules if m.split(".")[0] in forbidden)
print(json.dumps({"imported": imported, "leaked": leaked}))
"""


def _probe(extra: str = "") -> dict[str, list[str]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PINQ_SEEK_")}
    env["PYTHONPATH"] = str(SRC)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE, ",".join(FORBIDDEN), extra],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_service_never_imports_research_eval_modules() -> None:
    report = _probe()
    # Non-vacuous: the walk really imported the package's modules, from this checkout.
    assert "pinq_service.settings" in report["imported"]
    assert report["leaked"] == []


def test_probe_sees_a_leak_when_one_exists() -> None:
    # Without this, a probe that never imported anything would also report [].
    assert "pi_eval" in _probe(extra="pi_eval")["leaked"]


def _contracts() -> tuple[dict, list[dict]]:
    cfg = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["importlinter"]
    return cfg, cfg["contracts"]


def test_import_linter_contract_for_the_service_exists() -> None:
    cfg, contracts = _contracts()
    assert "pinq_service" in cfg["root_packages"]
    own = [
        c for c in contracts if c["type"] == "forbidden" and c["source_modules"] == ["pinq_service"]
    ]
    assert len(own) == 1
    assert set(FORBIDDEN) <= set(own[0]["forbidden_modules"])


def test_service_is_inside_the_gold_firewall_contract() -> None:
    _, contracts = _contracts()
    firewall = [
        c
        for c in contracts
        if c["type"] == "forbidden"
        and c["forbidden_modules"] == ["pi_eval"]
        and c["name"].startswith("Nothing outside pi_eval")
    ]
    assert len(firewall) == 1
    assert "pinq_service" in firewall[0]["source_modules"]


SERVICE_EXTRA = {
    "fastapi",
    "uvicorn",
    "pydantic",
    "pydantic-settings",
    "httpx",
    "httpcore",
    "mcp",
    "google-re2",
    "dnspython",
    "jsonschema",
    "sse-starlette",
    "prometheus-client",
    "rank-bm25",
    "numpy",  # pinq_service.bm25 (the postings BM25) imports it directly
    "litellm",
    # imported directly, not only through fastapi / mcp / jsonschema
    "starlette",
    "anyio",
    "jsonschema-specifications",
    "tenacity",
    "pypdf",  # pinq_service.ingest.pdftext (PDF ingestion; imported lazily, only for .pdf files)
}


def test_service_extra_and_console_script_are_declared() -> None:
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    reqs = [Requirement(r) for r in project["optional-dependencies"]["service"]]
    names = [canonicalize_name(r.name) for r in reqs]
    assert len(names) == len(set(names)), "a requirement is listed twice"
    assert set(names) == SERVICE_EXTRA
    assert all(any(s.operator == ">=" for s in r.specifier) for r in reqs), "every pin has a floor"
    # The sources rely on internals of these four (httpx's transport pool, httpcore's network
    # backend, mcp's ClientSession._validate_tool_result, jsonschema's validator internals);
    # pydantic and tenacity are capped below their next major/minor line too. Closed ranges.
    ceilings = {
        canonicalize_name(r.name) for r in reqs if any(s.operator == "<" for s in r.specifier)
    }
    # llm.py calls litellm's own function for the check of certificates (test_llm_connections.py)
    assert ceilings == {
        "httpx", "httpcore", "mcp", "jsonschema", "pydantic", "tenacity", "litellm"
    }  # fmt: skip
    by_name = {canonicalize_name(r.name): r.specifier for r in reqs}
    assert "0.28.1" in by_name["httpx"] and "0.29.0" not in by_name["httpx"]
    assert "1.11.0" in by_name["mcp"] and "1.12.0" not in by_name["mcp"]
    assert "1.82.6" in by_name["litellm"] and "1.83.0" not in by_name["litellm"]
    # pinq_service.schemas relies on jsonschema internals (validator._resolver, evolve, the
    # 2019-09 keyword module); checked at import by schemas.check_jsonschema_internals
    assert "4.26.0" in by_name["jsonschema"] and "4.27.0" not in by_name["jsonschema"]
    # the shim runs the CLI, or names the missing extra (test_entry.py)
    assert project["scripts"]["pinq-seek"] == "pinq_service.entry:main"


# The service's optional extras: distributions the base image does not carry (fastembed pulls
# onnxruntime and tokenizers). pinq_service may import one only inside a function body, so
# importing any of its modules with only `service` installed never needs it.
SERVICE_OPTIONAL_EXTRAS = {"hybrid": {"fastembed"}}


def _imports(source: str) -> list[tuple[str, bool]]:
    """(top-level module, lazy) for every absolute import in `source`. Lazy means inside a
    function body; module level, class bodies and `if`/`try` blocks run at import."""
    import ast

    out: list[tuple[str, bool]] = []

    def visit(node: ast.AST, lazy: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Import):
                out.extend((a.name.split(".")[0], lazy) for a in child.names)
            elif isinstance(child, ast.ImportFrom) and child.module and child.level == 0:
                out.append((child.module.split(".")[0], lazy))
            visit(child, lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)))

    visit(ast.parse(source), False)
    return out


def undeclared_imports(
    sources: list[str],
    *,
    first: set[str],
    service: set[str],
    optional: set[str],
    dists: dict[str, list[str]],
) -> dict[str, list[str]]:
    """module -> its distributions, for every third-party import of `sources` that the service
    extra does not declare, unless every import of it is lazy and an optional extra declares
    it. A module imported eagerly anywhere must be in `service`."""
    import sys

    eager: set[str] = set()
    lazy: set[str] = set()
    for src in sources:
        for top, is_lazy in _imports(src):
            (lazy if is_lazy else eager).add(top)
    lazy -= eager
    missing: dict[str, list[str]] = {}
    for t in sorted((eager | lazy) - first):
        if t in sys.stdlib_module_names:
            continue
        names = {canonicalize_name(d) for d in dists.get(t, [])}
        if names & service:
            continue
        # an extra-only package is usually not installed here: its import name stands for it
        if t in lazy and (names or {canonicalize_name(t)}) & optional:
            continue
        missing[t] = sorted(names) or ["<not installed>"]
    return missing


def test_an_eager_import_of_an_extra_only_package_is_still_undeclared() -> None:
    def check(*sources: str) -> dict[str, list[str]]:
        return undeclared_imports(
            list(sources),
            first={"pinq"},
            service={"numpy"},
            optional={"fastembed"},
            dists={"numpy": ["numpy"]},
        )

    leak = {"fastembed": ["<not installed>"]}
    assert check("import fastembed\n") == leak
    assert check("from fastembed import TextEmbedding\n") == leak
    assert check("class C:\n    import fastembed\n") == leak  # a class body runs at import
    assert check("if True:\n    import fastembed\n") == leak
    assert check("try:\n    import fastembed\nexcept ImportError:\n    pass\n") == leak
    assert check("def f():\n    import fastembed\n", "import fastembed\n") == leak
    assert check("def f():\n    import fastembed\n") == {}
    assert check("async def f():\n    from fastembed import TextEmbedding\n") == {}
    assert check("class C:\n    def f(self):\n        import fastembed\n") == {}
    assert check("def f():\n    import undeclared_pkg\n") == {"undeclared_pkg": ["<not installed>"]}
    assert check("import numpy\nimport pinq\nimport json\n") == {}


def test_the_service_optional_extras_are_declared_and_stay_out_of_the_service_extra() -> None:
    extras = tomllib.loads((REPO / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]
    for extra, names in SERVICE_OPTIONAL_EXTRAS.items():
        reqs = [Requirement(r) for r in extras[extra]]
        assert {canonicalize_name(r.name) for r in reqs} == names
        assert all(any(s.operator == ">=" for s in r.specifier) for r in reqs), "a floor each"
        assert not names & SERVICE_EXTRA  # the base image never carries them


def test_every_third_party_import_of_the_service_is_declared() -> None:
    """An import scan of pinq_service and the pinq / pinq_expt / pinq_adapters modules it runs:
    every third-party distribution imported is a direct requirement of the service extra, so
    `pip install .[service]` (and the lock built from it) cannot miss one that a transitive
    dependency happened to provide. The one exception is a package of a service optional extra
    (SERVICE_OPTIONAL_EXTRAS) imported only inside functions: no module import needs it."""
    import importlib.metadata as md

    first = {
        "pinq",
        "pinq_service",
        "pinq_expt",
        "pinq_adapters",
        "pi_eval",
        "pi_run",
        "pinq_train",
    }
    roots = ["pinq_service", "pinq_adapters/llm", "pinq_adapters/retrieval", "pinq_expt", "pinq"]
    sources = [f.read_text() for root in roots for f in (REPO / "src" / root).rglob("*.py")]
    extras = tomllib.loads((REPO / "pyproject.toml").read_text())["project"][
        "optional-dependencies"
    ]

    def declared(extra: str) -> set[str]:
        return {canonicalize_name(Requirement(r).name) for r in extras[extra]}

    dists = dict(md.packages_distributions())
    optional = set().union(*(declared(e) for e in SERVICE_OPTIONAL_EXTRAS))
    missing = undeclared_imports(
        sources, first=first, service=declared("service"), optional=optional, dists=dists
    )
    assert missing == {}
    # non-vacuous: without the exemption the scan reports exactly what the optional extras cover
    bare = undeclared_imports(
        sources, first=first, service=declared("service"), optional=set(), dists=dists
    )
    assert set(bare) == optional
