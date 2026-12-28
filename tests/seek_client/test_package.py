"""The client package's shape: what it may import, its version, its one runtime dependency.

The client ships on its own (`clients/python`), so it must not import anything of this
repository: not the service (`pinq_service`), not the research code (`pinq`, `pinq_adapters`,
any `pi_*`). This is an AST check over every module, not an import-linter contract (CONTRIBUTING.md
pins the contract count). The module-level imports outside `adapters/` are the standard library
and httpx only: the frameworks are extras, imported inside the adapter that needs them.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from typing import Any

import pytest

CLIENT = Path(__file__).resolve().parents[2] / "clients" / "python"
PACKAGE = CLIENT / "src" / "pinq_seek_client"
FORBIDDEN = ("pinq", "pinq_service", "pinq_adapters")


def imported_roots(source: str) -> list[tuple[str, bool]]:
    """(top-level module, imported at module level) for every absolute import in `source`."""
    tree = ast.parse(source)
    top = {id(n) for n in tree.body}
    found: list[tuple[str, bool]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [(a.name.split(".")[0], id(node) in top) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.module.split(".")[0], id(node) in top))
    return found


def project() -> dict[str, Any]:
    """The [project] table of clients/python/pyproject.toml (tomllib: Python 3.11+; the package
    supports 3.10, where only the checks that read the file are skipped)."""
    tomllib = pytest.importorskip("tomllib", reason="tomllib is Python 3.11+")
    return tomllib.loads((CLIENT / "pyproject.toml").read_text())["project"]


def forbidden(root: str) -> bool:
    return root in FORBIDDEN or root.startswith("pi_")


def modules() -> list[Path]:
    found = sorted(PACKAGE.rglob("*.py"))
    assert found, f"no modules under {PACKAGE}"
    return found


def test_the_checker_catches_a_forbidden_import() -> None:
    """The check itself, on sources that break the rule (it must not pass vacuously)."""
    for source in (
        "import pinq_service",
        "from pinq_service.models import SeekResponse",
        "def f():\n    import pi_eval.report",
        "from pinq.types import TaskView",
        "import pinq_adapters.llm",
    ):
        assert any(forbidden(root) for root, _ in imported_roots(source)), source
    assert not any(forbidden(root) for root, _ in imported_roots("import httpx\nimport json"))


def test_no_module_imports_the_service_or_the_research_packages() -> None:
    for path in modules():
        bad = [root for root, _ in imported_roots(path.read_text()) if forbidden(root)]
        assert not bad, f"{path.relative_to(CLIENT)} imports {bad}"


def test_module_level_imports_are_the_stdlib_and_httpx_only() -> None:
    allowed = set(sys.stdlib_module_names) | {"httpx", "pinq_seek_client", "__future__"}
    for path in modules():
        top = {root for root, at_top in imported_roots(path.read_text()) if at_top}
        assert top <= allowed, f"{path.relative_to(CLIENT)} imports {sorted(top - allowed)}"


def test_the_distribution_declares_one_runtime_dependency_and_four_extras() -> None:
    table = project()
    assert table["name"] == "pinq-seek-client"
    assert table["requires-python"] == ">=3.10"
    assert table["dependencies"] == ["httpx>=0.27"]
    assert set(table["optional-dependencies"]) == {
        "langchain",
        "openai-agents",
        "llamaindex",
        "cuga",
    }


def test_version_and_user_agent() -> None:
    import pinq_seek_client

    assert pinq_seek_client.__version__ == "0.2.0"
    assert pinq_seek_client.USER_AGENT == "pinq-seek-client/0.2.0"
    assert project()["version"] == pinq_seek_client.__version__


def test_the_service_and_its_client_have_the_same_number() -> None:
    import pinq_service

    its, repo = project()["version"], CLIENT.parents[1]
    assert pinq_service.__version__ == its
    assert f'\nversion = "{its}"\n' in (repo / "pyproject.toml").read_text()
    assert f"Q&D Seek {its}\n" in (repo / "CHANGELOG.md").read_text()
