"""TenantRegistry: hashed API keys, constant-time lookup, per-tenant token buckets."""

from __future__ import annotations

import hashlib
import hmac
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from pinq_service import tenants as tenants_mod
from pinq_service.driver import Tenant as DriverTenant
from pinq_service.models import HostedSourceSpec
from pinq_service.settings import Settings
from pinq_service.tenants import (
    MIN_KEY_CHARS,
    TenantRegistry,
    TenantsError,
    TokenBucket,
    add_tenant,
    allow_collection,
    disallow_collection,
)

KEY_A = "a" * 40
KEY_B = "b" * 40


def sha(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def write(path: Path, *entries: dict[str, Any]) -> Path:
    path.write_text(json.dumps({"tenants": list(entries)}))
    return path


def entry(tid: str, key: str, **kw: Any) -> dict[str, Any]:
    return {"id": tid, "key_sha256": sha(key), **kw}


@pytest.fixture
def registry(tmp_path: Path) -> TenantRegistry:
    path = write(
        tmp_path / "tenants.json",
        entry(
            "acme",
            KEY_A,
            collections=["wiki"],
            default_sources=[{"type": "hosted", "collection": "wiki"}],
            rpm=2,
            max_cost_usd=0.5,
        ),
        entry("other", KEY_B),
    )
    return TenantRegistry(path)


def test_authenticate_maps_a_key_to_its_tenant(registry: TenantRegistry) -> None:
    t = registry.authenticate(KEY_A)
    assert t is not None and t.id == "acme"
    assert t.collections == ("wiki",) and t.rpm == 2 and t.max_cost_usd == 0.5
    assert isinstance(t.default_sources[0], HostedSourceSpec)
    other = registry.authenticate(KEY_B)
    assert other is not None and other.id == "other"
    assert other.rpm == 60 and other.max_cost_usd == 1.0 and other.default_sources == ()


@pytest.mark.parametrize("token", ["", None, "a" * 39, KEY_A + " ", sha(KEY_A)])
def test_anything_but_the_key_is_refused(registry: TenantRegistry, token: Any) -> None:
    assert registry.authenticate(token) is None


def test_the_tenant_satisfies_the_driver_protocol(registry: TenantRegistry) -> None:
    t = registry.authenticate(KEY_A)
    assert t is not None
    as_driver: DriverTenant = t  # type-checks structurally
    assert as_driver.id == "acme" and isinstance(as_driver.default_sources, tuple)


def test_lookup_compares_every_tenant_in_constant_time(
    registry: TenantRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []
    real = hmac.compare_digest

    def spy(a: str, b: str) -> bool:
        calls.append((a, b))
        return real(a, b)

    monkeypatch.setattr(tenants_mod.hmac, "compare_digest", spy)
    registry.authenticate(KEY_A)  # the first tenant matches: no early exit
    assert len(calls) == 2
    calls.clear()
    registry.authenticate("z" * 40)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "bad",
    [
        [entry("Acme", KEY_A)],  # not a COLLECTION_PATTERN id
        [entry("acme", KEY_A), entry("acme", KEY_B)],  # duplicate id
        [entry("acme", KEY_A), entry("b", KEY_A)],  # one key, two tenants
        [{"id": "acme", "key_sha256": "abc"}],  # not a sha256
        [{"id": "acme", "key_sha256": sha(KEY_A).upper()}],
        [entry("acme", KEY_A, rpm=0)],
        [entry("acme", KEY_A, extra=1)],  # unknown field
        [entry("acme", KEY_A, collections=["../x"])],
        [entry("acme", KEY_A, default_sources=[{"type": "nope"}])],
    ],
)
def test_a_bad_tenants_file_fails_loudly(tmp_path: Path, bad: list[dict[str, Any]]) -> None:
    with pytest.raises(TenantsError):
        TenantRegistry(write(tmp_path / "t.json", *bad))


def test_a_missing_or_unparseable_file_fails_at_load(tmp_path: Path) -> None:
    with pytest.raises(TenantsError, match="not found"):
        TenantRegistry(tmp_path / "absent.json")
    (tmp_path / "junk.json").write_text("{")
    with pytest.raises(TenantsError):
        TenantRegistry(tmp_path / "junk.json")


def test_errors_never_echo_a_header_secret(tmp_path: Path) -> None:
    src = {"type": "http", "url": "ftp://x", "headers": {"Authorization": "Bearer sekrit-value"}}
    with pytest.raises(TenantsError) as info:
        TenantRegistry(write(tmp_path / "t.json", entry("acme", KEY_A, default_sources=[src])))
    assert "sekrit-value" not in str(info.value)


def test_an_edited_file_is_reloaded_and_a_broken_edit_keeps_the_last_good(
    tmp_path: Path,
) -> None:
    now = [0.0]
    path = write(tmp_path / "t.json", entry("acme", KEY_A))
    reg = TenantRegistry(path, clock=lambda: now[0])
    assert reg.authenticate(KEY_B) is None
    write(path, entry("acme", KEY_A), entry("other", KEY_B))
    now[0] += 5.0
    t = reg.authenticate(KEY_B)
    assert t is not None and t.id == "other"
    path.write_text("{broken")
    now[0] += 5.0
    assert reg.authenticate(KEY_B) is not None  # last good file still serves
    assert reg.ids() == ("acme", "other")


def mounted(folder: Path, version: str, *entries: dict[str, Any]) -> Path:
    """The tenants file as Kubernetes mounts a Secret: links, `tenants.json` -> `..data/tenants.json` and
    `..data` -> a folder of this version. A change swaps `..data` and deletes the old folder."""
    data, old = folder / "..data", (folder / "..data").resolve()
    (folder / version).mkdir()
    write(folder / version / "tenants.json", *entries)
    (folder / "..next").symlink_to(version)
    (folder / "..next").replace(data)
    if old != data:
        (old / "tenants.json").unlink()
        old.rmdir()
    if not (folder / "tenants.json").is_symlink():
        (folder / "tenants.json").symlink_to("..data/tenants.json")
    return folder / "tenants.json"


def test_a_replaced_kubernetes_secret_is_read_without_a_restart(tmp_path: Path) -> None:
    """The settings followed the links once, at the start: a new tenant did not come, and a revoked key
    stayed good until the pod was restarted."""
    now = [0.0]
    path = mounted(tmp_path, "..1", entry("acme", KEY_A))
    reg = TenantRegistry(Settings(tenants_file=path).tenants_file, clock=lambda: now[0])
    assert reg.authenticate(KEY_A) is not None
    mounted(tmp_path, "..2", entry("other", KEY_B))
    now[0] += 5.0
    assert reg.authenticate(KEY_A) is None
    assert reg.ids() == ("other",)


def test_a_tenants_file_behind_a_link_is_edited_where_it_is(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    real = write(tmp_path / "real" / "t.json", entry("acme", KEY_A))
    link = tmp_path / "t.json"
    link.symlink_to(real)
    add_tenant(link, "other", KEY_B)
    assert link.is_symlink() and [t["id"] for t in json.loads(real.read_text())["tenants"]] == [
        "acme",
        "other",
    ]


# ----------------------------------------------------------------- rate limits


def test_token_bucket_refills_at_rpm() -> None:
    now = [100.0]
    b = TokenBucket(rpm=2, clock=lambda: now[0])
    assert b.take() == 0.0 and b.take() == 0.0
    wait = b.take()
    assert wait == pytest.approx(30.0)
    now[0] += 29.0
    assert b.take() == pytest.approx(1.0)
    now[0] += 1.0
    assert b.take() == 0.0


def test_rate_limit_is_per_tenant(tmp_path: Path) -> None:
    now = [0.0]
    path = write(tmp_path / "t.json", entry("acme", KEY_A, rpm=1), entry("other", KEY_B, rpm=1))
    reg = TenantRegistry(path, clock=lambda: now[0])
    a, b = reg.authenticate(KEY_A), reg.authenticate(KEY_B)
    assert a is not None and b is not None
    assert reg.rate_limit(a) == 0.0
    assert reg.rate_limit(a) == pytest.approx(60.0)
    assert reg.rate_limit(b) == 0.0  # the other tenant's bucket is its own


# ----------------------------------------------------------------- the CLI's writers


def test_add_tenant_stores_only_the_hash(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "tenants.json"
    add_tenant(path, "acme", KEY_A, rpm=30, max_cost_usd=2.0)
    text = path.read_text()
    assert KEY_A not in text and sha(KEY_A) in text
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    t = TenantRegistry(path).authenticate(KEY_A)
    assert t is not None and t.rpm == 30 and t.max_cost_usd == 2.0


def test_add_tenant_refuses_duplicates_and_short_keys(tmp_path: Path) -> None:
    path = tmp_path / "tenants.json"
    add_tenant(path, "acme", KEY_A)
    with pytest.raises(TenantsError, match="exists"):
        add_tenant(path, "acme", KEY_B)
    with pytest.raises(TenantsError, match="another tenant"):
        add_tenant(path, "other", KEY_A)
    with pytest.raises(TenantsError, match=str(MIN_KEY_CHARS)):
        add_tenant(path, "third", "short")
    with pytest.raises(TenantsError):
        add_tenant(path, "Bad Id", KEY_B)


def test_allow_collection_enables_a_collection_once(tmp_path: Path) -> None:
    path = tmp_path / "tenants.json"
    add_tenant(path, "acme", KEY_A)
    allow_collection(path, "acme", "wiki")
    allow_collection(path, "acme", "wiki")
    t = TenantRegistry(path).authenticate(KEY_A)
    assert t is not None and t.collections == ("wiki",)
    with pytest.raises(TenantsError, match="unknown tenant"):
        allow_collection(path, "nobody", "wiki")


def test_disallow_collection_removes_only_that_name_and_is_idempotent(tmp_path: Path) -> None:
    path = tmp_path / "tenants.json"
    add_tenant(path, "acme", KEY_A)
    add_tenant(path, "other", KEY_B)
    for name in ("wiki", "kb"):
        allow_collection(path, "acme", name)
    allow_collection(path, "other", "wiki")
    disallow_collection(path, "acme", "wiki")
    disallow_collection(path, "acme", "wiki")  # already gone: no error, no change
    a = TenantRegistry(path).authenticate(KEY_A)
    b = TenantRegistry(path).authenticate(KEY_B)
    assert a is not None and a.collections == ("kb",)
    assert b is not None and b.collections == ("wiki",)  # another tenant's list is untouched
    with pytest.raises(TenantsError, match="unknown tenant"):
        disallow_collection(path, "nobody", "wiki")


def test_writers_keep_other_tenants_default_source_credentials(tmp_path: Path) -> None:
    """The writers edit the raw file: a model dump would turn every header into '***'."""
    src = {"type": "http", "url": "https://s.example/search", "headers": {"X-Key": "v-123"}}
    path = write(tmp_path / "t.json", entry("acme", KEY_A, default_sources=[src]))
    add_tenant(path, "other", KEY_B)
    allow_collection(path, "acme", "wiki")
    raw = json.loads(path.read_text())
    assert raw["tenants"][0]["default_sources"] == [src]
    t = TenantRegistry(path).authenticate(KEY_A)
    assert t is not None
    assert t.default_sources[0].headers["X-Key"].get_secret_value() == "v-123"  # type: ignore[union-attr]


# ----------------------------------------------------------------- review minors: the writers


def test_concurrent_writers_lose_no_update(tmp_path: Path) -> None:
    """Each writer reads, edits and replaces the file under its flock."""
    import threading

    path = tmp_path / "tenants.json"
    add_tenant(path, "seed", "s" * 40)
    barrier = threading.Barrier(12)

    def add(i: int) -> None:
        barrier.wait()
        add_tenant(path, f"t{i}", f"{i:02d}" * 20)

    threads = [threading.Thread(target=add, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert set(TenantRegistry(path).ids()) == {"seed", *(f"t{i}" for i in range(12))}


def test_a_write_keeps_the_files_mode_and_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    path = tmp_path / "tenants.json"
    add_tenant(path, "acme", KEY_A)
    path.chmod(0o640)
    owned: list[tuple[int, int]] = []
    real = os.fchown
    monkeypatch.setattr(
        tenants_mod.os, "fchown", lambda fd, u, g: (owned.append((u, g)), real(fd, u, g))
    )
    add_tenant(path, "other", KEY_B)
    st = path.stat()
    assert stat.S_IMODE(st.st_mode) == 0o640
    assert owned == [(st.st_uid, st.st_gid)]


def test_an_unwritable_tenants_file_is_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "d" / "tenants.json"
    add_tenant(path, "acme", KEY_A)
    path.parent.chmod(0o500)
    try:
        with pytest.raises(TenantsError, match="not writable"):
            add_tenant(path, "other", KEY_B)
    finally:
        path.parent.chmod(0o700)


def test_writes_fsync_the_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    dirs: list[int] = []
    real = os.fsync

    def spy(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            dirs.append(fd)
        real(fd)

    monkeypatch.setattr(tenants_mod.os, "fsync", spy)
    add_tenant(tmp_path / "tenants.json", "acme", KEY_A)
    assert dirs


def test_remove_and_rotate(tmp_path: Path) -> None:
    from pinq_service.tenants import remove_tenant, rotate_key

    path = tmp_path / "tenants.json"
    add_tenant(path, "acme", KEY_A)
    add_tenant(path, "other", KEY_B)
    new_key = "n" * 40
    rotate_key(path, "acme", new_key)
    reg = TenantRegistry(path)
    assert reg.authenticate(KEY_A) is None
    t = reg.authenticate(new_key)
    assert t is not None and t.id == "acme"
    with pytest.raises(TenantsError, match="another tenant"):
        rotate_key(path, "acme", KEY_B)
    with pytest.raises(TenantsError, match="at least"):
        rotate_key(path, "acme", "short")
    with pytest.raises(TenantsError, match="unknown tenant"):
        rotate_key(path, "nobody", "z" * 40)
    remove_tenant(path, "other")
    assert TenantRegistry(path).ids() == ("acme",)
    with pytest.raises(TenantsError, match="unknown tenant"):
        remove_tenant(path, "other")
