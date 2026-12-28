"""docs/SEEK_CONTROLS.md lists every control of the service, the CLI and the client, with the
code's own default: a setting, flag, request field or option added without a row here fails."""

from __future__ import annotations

import argparse
import inspect
import re
from pathlib import Path
from typing import Any

import pytest
from pinq_seek_client import SeekClient, SeekTool, mcp_config
from pydantic import SecretStr
from pydantic_core import PydanticUndefined

import pinq_service.api  # noqa: F401  (imported first: mcp_server needs it loaded)
from pinq_service import cli, mcp_server
from pinq_service.models import Limits, SeekRequest, Want
from pinq_service.settings import DEV_NONCE_SECRET, ENV_PREFIX, ROLES, Settings
from pinq_service.tenants import TenantRecord

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "docs" / "SEEK_CONTROLS.md"
GUIDE = REPO / "docs" / "SEEK.md"


def section(title: str) -> str:
    """The text under the `## title` heading, its subsections included."""
    text = PAGE.read_text()
    found = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert found, f"no section {title!r}"
    return found.group(1)


def rows(text: str) -> dict[str, list[str]]:
    """first cell's code spans -> the row's cells, for every table row in `text`."""
    out: dict[str, list[str]] = {}
    for line in text.splitlines():
        if not line.startswith("| `"):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        for name in re.findall(r"`([^`]+)`", cells[0]):
            assert name not in out, f"{name} has two rows"
            out[name] = cells
    return out


def shown(value: Any) -> str:
    """A default as the page writes it."""
    if isinstance(value, SecretStr):
        value = value.get_secret_value()
    if value == DEV_NONCE_SECRET:
        return "a development value"
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, (tuple, list)):
        return "[]" if not value else str(list(value))
    if isinstance(value, dict):
        return "{}" if not value else str(value)
    return '""' if value == "" else str(value)


def default(cell: str) -> str:
    found = re.match(r"`([^`]+)`", cell)
    return found.group(1) if found else cell


def of(field: Any) -> Any:
    if field.default_factory is not None:
        return field.default_factory()
    return "required" if field.default is PydanticUndefined else field.default


def test_every_setting_has_a_row_with_its_default_and_its_cost() -> None:
    listed = rows(section("Settings of the service"))
    assert set(listed) == {f.upper() for f in Settings.model_fields}
    for name, field in Settings.model_fields.items():
        cells = listed[name.upper()]
        assert len(cells) == 4 and all(cells), cells
        assert default(cells[1]) == shown(of(field)), name


@pytest.mark.parametrize(
    ("model", "prefix"), [(SeekRequest, ""), (Want, "want."), (Limits, "limits.")]
)
def test_every_request_field_has_a_row(model: Any, prefix: str) -> None:
    listed = rows(section("Fields of a request"))
    for name, field in model.model_fields.items():
        if name in ("want", "limits"):
            continue
        cells = listed[prefix + name]
        assert all(cells), cells
        if name not in (
            "max_tool_calls",
            "deadline_ms",
            "max_questions",
            "max_cost_usd",
            "sources",
        ):
            assert default(cells[1]) == shown(of(field)), name  # the others: the server's


def test_every_mcp_url_parameter_has_a_row() -> None:
    listed = rows(section("Parameters of the MCP address"))
    assert set(listed) == set(mcp_server.QUERY_PARAMETERS)


def test_every_field_of_a_tenant_has_a_row() -> None:
    listed = rows(section("A tenant"))
    assert set(listed) == set(TenantRecord.model_fields)
    for name in ("rpm", "max_cost_usd"):
        assert float(default(listed[name][1])) == TenantRecord.model_fields[name].default


def commands(p: argparse.ArgumentParser, path: str = "") -> dict[str, argparse.ArgumentParser]:
    subs = [a for a in p._actions if isinstance(a, argparse._SubParsersAction)]
    if not subs:
        return {path.strip(): p}
    out: dict[str, argparse.ArgumentParser] = {}
    for name, child in subs[0].choices.items():
        out |= commands(child, f"{path} {name}")
    return out


def test_every_command_and_flag_is_listed() -> None:
    listed = rows(section("Commands"))
    found = commands(cli.parser())
    assert set(listed) == set(found)
    for name, p in found.items():
        flags = {o for a in p._actions for o in a.option_strings if o not in ("-h", "--help")}
        assert set(re.findall(r"--[a-z-]+", " ".join(listed[name][1:]))) >= flags, name


@pytest.mark.parametrize("target", [SeekClient.__init__, SeekTool.__init__, mcp_config])
def test_every_client_option_has_a_row(target: Any) -> None:
    listed = rows(section("The Python client"))
    for name, p in inspect.signature(target).parameters.items():
        if name in ("self", "client"):
            continue
        assert name in listed, name
        if p.default not in (inspect.Parameter.empty, None) and name not in ("retry", "transport"):
            assert default(listed[name][1]).lower() == shown(p.default).lower(), name


def test_the_provider_section_names_every_role_and_every_way_to_state_a_price() -> None:
    text = section("Models and the provider")
    assert all(f"`{role}`" in text for role in ROLES)
    for name in ("LLM_BASE_URL", "LLM_API_KEY_ENV", "LLM_API_KEY_HEADER", "ROLE_BASE_URLS"):
        assert ENV_PREFIX + name in text or f"`{name}`" in text, name
    assert '"free"' in text and '"unknown"' in text and '"cached_input"' in text


def test_the_page_says_there_is_no_tracing() -> None:
    assert "no tracing" in section("What it records").lower()


def test_the_guides_table_has_every_setting_too() -> None:
    table = GUIDE.read_text().split("## Configuration reference", 1)[1].split("\n## ", 1)[0]
    named = set(re.findall(r"`([A-Z][A-Z0-9_]*)`", table))
    assert {f.upper() for f in Settings.model_fields} <= named
