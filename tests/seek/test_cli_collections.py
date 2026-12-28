"""`pinq-seek collections list | show | delete`: what an operator sees, and a delete that
removes the collection, the tenant's access to it, and nothing else."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pinq_service import cli, doctor
from pinq_service.sources.base import SourceError
from pinq_service.sources.hosted import CollectionRegistry
from pinq_service.tenants import TenantRegistry

KEY = "coll-key-" + "k" * 40


@pytest.fixture(autouse=True)
def seek_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("PINQ_SEEK_TENANTS_FILE", str(tmp_path / "tenants.json"))
    monkeypatch.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", str(tmp_path / "runs"))
    for tenant in ("acme", "beta"):
        key = tmp_path / f"{tenant}.key"
        key.write_text(KEY + tenant)
        assert cli.main(["tenants", "add", "--id", tenant, "--key-file", str(key)]) == 0
    return tmp_path


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = cli.main(list(argv))
    out = capsys.readouterr()
    return code, out.out, out.err


def index(root: Path, name: str, tenant: str = "acme", text: str = "Some text.") -> None:
    d = root / "src" / tenant / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "a.txt").write_text(text)
    (d / "b.md").write_text("# B\nBee text.\n")
    assert cli.main(["index", str(d), "--tenant", tenant, "--name", name]) == 0


def collections_of(root: Path, tenant: str) -> tuple[str, ...]:
    t = TenantRegistry(root / "tenants.json").authenticate(KEY + tenant)
    assert t is not None
    return t.collections


def collections_check() -> doctor.Check:
    (check,) = [c for c in doctor.run_doctor(offline=True) if c.name == "collections"]
    return check


def set_enabled(root: Path, tenant_index: int, names: list[str]) -> None:
    raw = json.loads((root / "tenants.json").read_text())
    raw["tenants"][tenant_index]["collections"] = names
    (root / "tenants.json").write_text(json.dumps(raw))


# ----------------------------------------------------------------- list and show


def test_list_shows_every_collection_and_whether_it_is_enabled(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, "collections", "list")
    assert code == 0 and "no collections" in out
    index(seek_env, "notes")
    index(seek_env, "wiki", tenant="beta")
    registry = CollectionRegistry(seek_env / "collections")
    registry.register("acme", "orphan", [{"id": "o", "text": "x"}])  # registered, not enabled
    code, out, _ = run(capsys, "collections", "list")
    assert code == 0
    lines = out.splitlines()
    header = ["TENANT", "NAME", "DOCS", "SHA256", "CREATED", "ENABLED", "SOURCES"]
    assert lines[0].split() == header
    notes = registry.manifest("acme", "notes")
    assert notes is not None
    assert lines[1].split() == [
        "acme",
        "notes",
        "2",
        notes["sha256"][:12],
        notes["created_at"],
        "yes",
        "2",
    ]
    assert lines[2].split()[:2] == ["acme", "orphan"] and lines[2].split()[5:] == ["no", "-"]
    assert lines[3].split()[:2] == ["beta", "wiki"] and lines[3].split()[5] == "yes"
    code, out, _ = run(capsys, "collections", "list", "--tenant", "beta")
    assert [line.split()[1] for line in out.splitlines()[1:]] == ["wiki"]


def test_list_names_a_collection_enabled_but_not_registered(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_enabled(seek_env, 0, ["ghost"])
    code, out, _ = run(capsys, "collections", "list")
    assert code == 0 and "enabled but not registered: acme/ghost" in out


def test_show_prints_the_manifest_with_its_sources(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index(seek_env, "notes")
    code, out, _ = run(capsys, "collections", "show", "--tenant", "acme", "--name", "notes")
    assert code == 0
    body, _, tail = out.partition("\n}\n")
    shown = json.loads(body + "\n}")
    assert shown == CollectionRegistry(seek_env / "collections").manifest("acme", "notes")
    assert [s["path"] for s in shown["sources"]] == ["a.txt", "b.md"]
    assert "enabled for acme: yes" in tail
    code, _, err = run(capsys, "collections", "show", "--tenant", "acme", "--name", "nope")
    assert code == 2 and "unknown collection 'nope'" in err


# ----------------------------------------------------------------- delete


def test_delete_without_yes_lists_what_would_go_and_deletes_nothing(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index(seek_env, "notes")
    d = seek_env / "collections" / "acme" / "notes"
    before = sorted(p.name for p in d.iterdir())
    tenants = (seek_env / "tenants.json").read_bytes()
    code, out, _ = run(capsys, "collections", "delete", "--tenant", "acme", "--name", "notes")
    assert code == 1
    m = CollectionRegistry(seek_env / "collections").manifest("acme", "notes")
    assert m is not None
    assert f"would delete acme/notes (2 docs, sha256 {m['sha256'][:12]}):" in out
    assert f"  {d / 'manifest.json'}" in out and f"  {d / m['docs']}" in out
    assert "tenant acme loses access (its collections list names notes)" in out
    assert "nothing deleted: pass --yes to delete" in out
    assert sorted(p.name for p in d.iterdir()) == before
    assert (seek_env / "tenants.json").read_bytes() == tenants


def test_delete_with_yes_removes_the_collection_and_the_tenant_s_access(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    index(seek_env, "notes")
    index(seek_env, "keep")
    index(seek_env, "notes", tenant="beta")  # another tenant's collection of the same name
    server = CollectionRegistry(seek_env / "collections")
    server.get("acme", "notes")  # loaded and cached by the "server"
    assert collections_check().status == "PASS"
    code, out, _ = run(
        capsys, "collections", "delete", "--tenant", "acme", "--name", "notes", "--yes"
    )
    assert code == 0
    assert "deleted acme/notes: 2 files removed" in out
    assert "tenant acme no longer lists it" in out
    d = seek_env / "collections" / "acme" / "notes"
    assert sorted(p.name for p in d.iterdir()) == [".lock"]
    assert collections_of(seek_env, "acme") == ("keep",)
    assert collections_of(seek_env, "beta") == ("notes",)  # untouched
    assert CollectionRegistry(seek_env / "collections").manifest("beta", "notes") is not None
    with pytest.raises(SourceError, match="unknown collection 'notes'"):
        server.get("acme", "notes")  # the cached index is not served
    assert collections_check().status == "PASS"  # doctor still passes
    code, out, _ = run(capsys, "collections", "list", "--tenant", "acme")
    assert [line.split()[1] for line in out.splitlines()[1:]] == ["keep"]
    # the name can be indexed again, and is served fresh
    index(seek_env, "notes", text="Fresh text about otters.")
    assert server.get("acme", "notes").retriever.search("otters", 1)[0].doc_id == "a.txt"
    assert collections_of(seek_env, "acme") == ("keep", "notes")


def test_delete_of_an_enabled_but_unregistered_collection_revokes_it(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    set_enabled(seek_env, 0, ["ghost"])
    assert collections_check().status == "FAIL"
    code, out, _ = run(capsys, "collections", "delete", "--tenant", "acme", "--name", "ghost")
    assert code == 1 and "acme/ghost is not registered; nothing on disk" in out
    code, out, _ = run(
        capsys, "collections", "delete", "--tenant", "acme", "--name", "ghost", "--yes"
    )
    assert code == 0 and "tenant acme no longer lists it" in out
    assert collections_of(seek_env, "acme") == ()
    assert collections_check().status != "FAIL"


def test_delete_refusals_exit_2(seek_env: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run(capsys, "collections", "delete", "--tenant", "acme", "--name", "nope")
    assert code == 2 and "unknown collection 'nope' of tenant 'acme'" in err
    code, _, err = run(capsys, "collections", "delete", "--tenant", "acme", "--name", "..")
    assert code == 2 and "collection name must match" in err
