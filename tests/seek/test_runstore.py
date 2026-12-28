"""FileRunStore: per-tenant run records, atomic writes, idempotency claims."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from pinq_service.runstore import (
    FileRunStore,
    IdempotencyConflict,
    RunStore,
    fingerprint,
    new_run_id,
    valid_run_id,
)

RECORD = {"run_id": "x", "response": {"answer": {"text": "a"}}, "trajectory": {"turns": []}}
REQUEST = {"need": "n", "sources": [{"type": "http", "headers": {"Authorization": "***"}}]}


def test_the_file_store_is_a_run_store(tmp_path: Path) -> None:
    assert isinstance(FileRunStore(tmp_path), RunStore)


def test_put_then_get_round_trips_under_the_tenant(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    rid = new_run_id()
    store.put("acme", rid, dict(RECORD, run_id=rid), REQUEST)
    got = store.get("acme", rid)
    assert got is not None
    assert got["response"] == RECORD["response"] and got["request"] == REQUEST
    path = tmp_path / "acme" / "runs" / rid / "run.json"
    assert json.loads(path.read_text())["run_id"] == rid
    assert stat.S_IMODE(path.stat().st_mode) == 0o600  # caller context lives here
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert [p.name for p in path.parent.iterdir()] == ["run.json"]  # no temp file left


def test_another_tenant_cannot_read_a_run(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    rid = new_run_id()
    store.put("acme", rid, RECORD, REQUEST)
    assert store.get("other", rid) is None
    assert store.get("acme", new_run_id()) is None


@pytest.mark.parametrize("rid", ["../acme", "run_..", "", "run_" + "g" * 32, "x" * 400])
def test_malformed_run_ids_are_not_found_and_never_touch_the_disk(tmp_path: Path, rid: str) -> None:
    assert not valid_run_id(rid)
    assert FileRunStore(tmp_path).get("acme", rid) is None


@pytest.mark.parametrize("tenant", ["../x", "A", "", "a/b"])
def test_malformed_tenants_are_refused(tmp_path: Path, tenant: str) -> None:
    store = FileRunStore(tmp_path)
    assert store.get(tenant, new_run_id()) is None
    with pytest.raises(ValueError):
        store.put(tenant, new_run_id(), RECORD, REQUEST)


def test_run_ids_are_unique_and_valid() -> None:
    ids = {new_run_id() for _ in range(1000)}
    assert len(ids) == 1000 and all(valid_run_id(i) for i in ids)


def test_fingerprint_is_an_hmac_of_the_body_bytes() -> None:
    a = fingerprint(b"k1", b'{"need":"n"}')
    assert a == fingerprint(b"k1", b'{"need":"n"}')
    assert a != fingerprint(b"k2", b'{"need":"n"}')  # keyed: not a bare hash of the body
    assert a != fingerprint(b"k1", b'{"need": "n"}')  # the raw bytes, not a re-serialization
    assert a != hashlib.sha256(b'{"need":"n"}').hexdigest()


# ----------------------------------------------------------------- idempotency


def test_a_claim_owns_a_key_once_and_a_same_body_retry_gets_its_run(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    first = store.claim("acme", "key-1", "fp", "run_a")
    assert first.owner and first.run_id == "run_a"
    again = store.claim("acme", "key-1", "fp", "run_b")
    assert not again.owner and again.run_id == "run_a" and not again.done  # still running


def test_same_key_with_another_body_is_a_conflict(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    store.claim("acme", "key-1", "fp", "run_a")
    with pytest.raises(IdempotencyConflict):
        store.claim("acme", "key-1", "other-fp", "run_b")


def test_keys_are_per_tenant_and_never_written_in_the_clear(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    assert store.claim("acme", "secret-ish-key", "fp", "run_a").owner
    assert store.claim("other", "secret-ish-key", "fp2", "run_b").owner
    names = [p.name for p in tmp_path.rglob("*")]
    assert not any("secret-ish-key" in n for n in names)
    assert not any("secret-ish-key" in p.read_text() for p in tmp_path.rglob("*.json"))


def test_a_released_claim_can_be_taken_again(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    store.claim("acme", "k", "fp", "run_a")
    store.release("acme", "k", "run_a")
    assert store.claim("acme", "k", "other-fp", "run_b").owner


def test_release_only_removes_its_own_claim(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    store.claim("acme", "k", "fp", "run_a")
    store.release("acme", "k", "run_zzz")
    assert store.claim("acme", "k", "fp", "run_b").run_id == "run_a"


def test_a_stale_claim_without_a_stored_run_is_taken_over(tmp_path: Path) -> None:
    now = [1000.0]
    store = FileRunStore(tmp_path, clock=lambda: now[0], stale_after_s=600.0)
    store.claim("acme", "k", "fp", "run_a")
    now[0] += 599.0
    assert not store.claim("acme", "k", "fp", "run_b").owner
    now[0] += 2.0
    taken = store.claim("acme", "k", "fp", "run_b")
    assert taken.owner and taken.run_id == "run_b"


def test_a_finished_claim_is_never_stale(tmp_path: Path) -> None:
    now = [1000.0]
    store = FileRunStore(tmp_path, clock=lambda: now[0], stale_after_s=600.0)
    rid = new_run_id()
    store.claim("acme", "k", "fp", rid)
    store.put("acme", rid, RECORD, REQUEST)
    now[0] += 10_000.0
    c = store.claim("acme", "k", "fp", new_run_id())
    assert not c.owner and c.run_id == rid and c.done


def test_concurrent_claims_of_one_key_have_exactly_one_owner(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    barrier = threading.Barrier(16)
    owners: list[str] = []
    seen: set[str] = set()

    def go(i: int) -> None:
        barrier.wait()
        c = store.claim("acme", "k", "fp", f"run_{i}")
        seen.add(c.run_id)
        if c.owner:
            owners.append(c.run_id)

    threads = [threading.Thread(target=go, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(owners) == 1 and seen == set(owners)


def test_a_corrupt_index_is_not_a_silent_new_claim(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path)
    store.claim("acme", "k", "fp", "run_a")
    (idx,) = (tmp_path / "acme" / "idem").glob("*.json")
    idx.write_text("{not json")
    with pytest.raises(RuntimeError, match="idempotency index"):
        store.claim("acme", "k", "fp", "run_b")


def test_writes_are_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash between writing and publishing leaves the previous version, never a torn file."""
    store = FileRunStore(tmp_path)
    rid = new_run_id()
    store.put("acme", rid, RECORD, REQUEST)

    def boom(src: object, dst: object) -> None:
        raise OSError("disk gone")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        store.put("acme", rid, dict(RECORD, run_id="new"), REQUEST)
    monkeypatch.undo()
    assert store.get("acme", rid)["run_id"] == "x"  # type: ignore[index]
    assert [p.name for p in (tmp_path / "acme" / "runs" / rid).iterdir()] == ["run.json"]


# ----------------------------------------------------------------- bounded, retained


def test_locks_are_a_fixed_set_of_stripes_however_many_keys(tmp_path: Path) -> None:
    from pinq_service.runstore import N_STRIPES

    store = FileRunStore(tmp_path)
    for i in range(1000):
        store.claim("acme", f"key-{i}", "fp", f"run_{i}")
    assert len(store._thread_locks) == N_STRIPES == 64
    lock_files = sorted(p.name for p in tmp_path.rglob("*.lock"))
    alive = [n for n in lock_files if n.startswith("alive-")]
    assert len(alive) == 1  # this process's own
    assert len(lock_files) <= N_STRIPES + 1
    assert all(n.startswith("stripe-") for n in lock_files if n not in alive)  # none per key


def test_the_sweeper_removes_expired_runs_and_claims_only(tmp_path: Path) -> None:
    now = [10_000_000.0]
    store = FileRunStore(tmp_path, clock=lambda: now[0], run_ttl_s=1000.0, idempotency_ttl_s=100.0)
    old, new = new_run_id(), new_run_id()
    store.claim("acme", "old-key", "fp", old)
    store.put("acme", old, RECORD, REQUEST)
    os.utime(tmp_path / "acme" / "runs" / old / "run.json", (now[0] - 2000, now[0] - 2000))
    now[0] += 150.0  # the old claim is past its TTL; the new one is not
    store.claim("acme", "new-key", "fp", new)
    store.put("acme", new, RECORD, REQUEST)
    os.utime(tmp_path / "acme" / "runs" / new / "run.json", (now[0], now[0]))
    removed = store.sweep()
    assert removed == {"runs": 1, "claims": 1}
    assert store.get("acme", old) is None and store.get("acme", new) is not None
    assert not (tmp_path / "acme" / "runs" / old).exists()
    assert store.claim("acme", "old-key", "other-fp", new_run_id()).owner  # key free again
    assert store.claim("acme", "new-key", "fp", "x").run_id == new  # still held
    assert sorted(p.name for p in tmp_path.rglob("*.lock"))  # lock files survive sweeps


def test_a_sweep_racing_claims_never_yields_two_owners(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pinq_service.runstore as rs

    now = [10_000_000.0]
    store = FileRunStore(tmp_path, clock=lambda: now[0], idempotency_ttl_s=10.0, stale_after_s=30.0)
    store.claim("acme", "k", "fp", "run_old")
    # Expired (the sweeper removes it) and stale (a claimer takes it over): without the
    # stripe lock, a claimer's fresh claim could be unlinked by a sweep that read the old one.
    now[0] += 60.0
    read = threading.Event()

    def pause() -> None:  # the sweeper has read the old claim; let the claimers go
        read.set()
        time.sleep(0.1)

    monkeypatch.setattr(rs, "_sweep_pause", pause)
    owners: list[str] = []

    def claimer(i: int) -> None:
        assert read.wait(5)
        for _ in range(30):  # 300 ms of claiming: past the sweeper's 100 ms pause
            c = store.claim("acme", "k", "fp", f"run_{i}")
            if c.owner:
                owners.append(c.run_id)
            time.sleep(0.01)

    threads = [threading.Thread(target=claimer, args=(i,)) for i in range(8)]
    threads.append(threading.Thread(target=store.sweep))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(owners) == 1  # swept once, then claimed by exactly one


def test_intermediate_directories_are_private(tmp_path: Path) -> None:
    root = tmp_path / "a" / "b"
    store = FileRunStore(root)
    rid = new_run_id()
    store.put("acme", rid, RECORD, REQUEST)
    store.claim("acme", "k", "fp", rid)
    for d in (root, root / "acme", root / "acme" / "runs", root / "acme" / "idem"):
        assert stat.S_IMODE(d.stat().st_mode) == 0o700, d


def test_replace_is_followed_by_a_directory_fsync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import pinq_service.runstore as rs

    synced: list[str] = []
    real = os.fsync

    def spy(fd: int) -> None:
        import stat as st

        if st.S_ISDIR(os.fstat(fd).st_mode):
            synced.append("dir")
        real(fd)

    monkeypatch.setattr(rs.os, "fsync", spy)
    store = FileRunStore(tmp_path)
    store.put("acme", new_run_id(), RECORD, REQUEST)
    assert "dir" in synced


def test_runs_with_the_server_sweeper_thread(tmp_path: Path) -> None:
    from pinq_service.runstore import Sweeper

    now = [10_000_000.0]
    store = FileRunStore(tmp_path, clock=lambda: now[0], run_ttl_s=10.0)
    rid = new_run_id()
    store.put("acme", rid, RECORD, REQUEST)
    os.utime(tmp_path / "acme" / "runs" / rid / "run.json", (now[0] - 100, now[0] - 100))
    sweeper = Sweeper(store, interval_s=0.01)
    sweeper.start()
    try:
        for _ in range(200):
            if store.get("acme", rid) is None:
                break
            time.sleep(0.01)
    finally:
        sweeper.stop()
    assert store.get("acme", rid) is None and not sweeper.is_alive()


def _claim_in_process(root: str, i: int, start: float, q: object, all_claimed: object) -> None:
    from pinq_service.runstore import FileRunStore

    store = FileRunStore(Path(root))
    while time.time() < start:
        pass
    c = store.claim("acme", "k", "fp", f"run_{i:032x}")
    q.put((i, c.owner, c.run_id))  # type: ignore[attr-defined]
    all_claimed.wait(30)  # type: ignore[attr-defined]  # the claim of a process that ended is free


def test_claims_across_processes_have_one_owner(tmp_path: Path) -> None:
    """Separate processes, separate stores, a real lock on the stripe file."""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    q, all_claimed = ctx.Queue(), ctx.Event()
    start = time.time() + 1.5
    procs = [
        ctx.Process(target=_claim_in_process, args=(str(tmp_path), i, start, q, all_claimed))
        for i in range(8)
    ]
    for p in procs:
        p.start()
    results = [q.get(timeout=30) for _ in procs]
    all_claimed.set()
    for p in procs:
        p.join(10)
    owners = [r for r in results if r[1]]
    assert len(owners) == 1
    assert {r[2] for r in results} == {owners[0][2]}


def test_check_writable_and_pending_markers(tmp_path: Path) -> None:
    store = FileRunStore(tmp_path / "store")
    assert store.check_writable() == ""
    rid = new_run_id()
    store.mark_pending("acme", rid)
    assert store.status("acme", rid) == "running" and store.get("acme", rid) is None
    store.put("acme", rid, RECORD, REQUEST)
    assert store.status("acme", rid) == "stored"
    assert not (tmp_path / "store" / "acme" / "runs" / rid / "pending.json").exists()
    other = new_run_id()
    store.mark_pending("acme", other)
    store.clear_pending("acme", other)
    assert store.status("acme", other) is None
    assert [p.name for p in (tmp_path / "store").iterdir() if p.name.startswith(".probe")] == []
    (tmp_path / "store").chmod(0o500)
    try:
        assert "not writable" in store.check_writable()
    finally:
        (tmp_path / "store").chmod(0o700)


# ----------------------------------------------------------------- orphaned markers


def _orphan(root: Path, age_s: float, now: float) -> str:
    rid = new_run_id()
    d = root / "acme" / "runs" / rid
    d.mkdir(parents=True)
    (d / "pending.json").write_text(json.dumps({"started_at": now - age_s}))
    os.utime(d / "pending.json", (now - age_s, now - age_s))
    return rid


def test_a_marker_older_than_stale_after_is_lost_not_running(tmp_path: Path) -> None:
    now = time.time()
    store = FileRunStore(tmp_path, stale_after_s=900.0)
    old = _orphan(tmp_path, 7200.0, now)  # the process died two hours ago
    fresh = _orphan(tmp_path, 10.0, now)
    assert store.status("acme", old) == "lost"
    assert store.status("acme", fresh) == "running"


def test_the_sweeper_removes_orphaned_markers_only(tmp_path: Path) -> None:
    now = time.time()
    store = FileRunStore(tmp_path, stale_after_s=900.0)
    old = _orphan(tmp_path, 7200.0, now)
    fresh = _orphan(tmp_path, 10.0, now)
    done = new_run_id()
    store.put("acme", done, RECORD, REQUEST)
    removed = store.sweep()
    assert removed["runs"] == 1
    assert not (tmp_path / "acme" / "runs" / old).exists()
    assert store.status("acme", fresh) == "running" and store.get("acme", done) is not None


def test_the_sweeper_runs_its_extra_tasks_and_survives_their_failures(tmp_path: Path) -> None:
    from pinq_service.runstore import Sweeper

    ran: list[str] = []

    def boom() -> int:
        ran.append("boom")
        raise OSError("disk")

    def count() -> int:
        ran.append("count")
        return 1

    sweeper = Sweeper(
        FileRunStore(tmp_path), interval_s=0.01, tasks=(("boom", boom), ("count", count))
    )
    sweeper.start()
    try:
        for _ in range(200):
            if ran.count("count") >= 2:
                break
            time.sleep(0.01)
    finally:
        sweeper.stop()
    assert ran.count("count") >= 2 and ran.count("boom") >= 2


# --------------------------------------------- A killed process does not keep its keys

_DIES = """
import sys, time
from pathlib import Path
from pinq_service.runstore import FileRunStore

store = FileRunStore(Path(sys.argv[1]))
store.claim("acme", "http:k", "fp", sys.argv[2])
store.mark_pending("acme", sys.argv[2])
print("running", flush=True)
time.sleep(120)
"""


@pytest.fixture
def other_process(tmp_path: Path) -> Iterator[tuple[subprocess.Popen[str], str]]:
    """Another service process on the same store, in the middle of a run."""
    rid = new_run_id()
    p = subprocess.Popen(
        [sys.executable, "-c", _DIES, str(tmp_path), rid], stdout=subprocess.PIPE, text=True
    )
    assert p.stdout is not None and p.stdout.readline().strip() == "running"
    yield p, rid
    p.kill()
    p.wait()
    p.stdout.close()


def test_the_key_of_a_killed_process_is_free_at_once(
    tmp_path: Path, other_process: tuple[subprocess.Popen[str], str]
) -> None:
    """A repeat used to be told "still running" until the claim was 900 s old."""
    p, first = other_process
    store = FileRunStore(tmp_path)
    c = store.claim("acme", "http:k", "fp", new_run_id())
    assert (c.owner, c.run_id, c.done) == (False, first, False)  # it lives: wait for it
    assert store.status("acme", first) == "running"
    p.kill()
    p.wait()
    assert store.status("acme", first) == "lost"
    second = new_run_id()
    c = store.claim("acme", "http:k", "fp", second)
    assert c.owner and c.run_id == second
    assert not store.claim("acme", "http:k", "fp", new_run_id()).owner  # and this one lives


def test_a_run_stored_by_a_process_that_then_ended_is_not_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Between the look for the run and the look at its process, the run can be stored."""
    mine, theirs, rid = FileRunStore(tmp_path), FileRunStore(tmp_path), new_run_id()
    theirs.claim("acme", "k", "fp", rid)
    theirs.mark_pending("acme", rid)
    ended = mine._ended

    def stored_then_ended(by: object) -> bool:
        assert not ended(by)
        theirs.put("acme", rid, RECORD, REQUEST)
        theirs.close()
        return ended(by)

    monkeypatch.setattr(mine, "_ended", stored_then_ended)
    assert mine.status("acme", rid) == "stored"
    c = mine.claim("acme", "k", "fp", new_run_id())
    assert not c.owner and c.done and c.run_id == rid


def test_a_claim_that_names_no_process_waits_as_before(tmp_path: Path) -> None:
    """Written by an earlier version, or by hand: nobody can tell, so its age decides."""
    now = [1000.0]
    store = FileRunStore(tmp_path, clock=lambda: now[0], stale_after_s=600.0)
    store.claim("acme", "k", "fp", "run_a")
    (index,) = (tmp_path / "acme" / "idem").glob("*.json")
    for by in ("absent", None, "../../x", 7):
        entry = json.loads(index.read_text()) | {"by": by}
        if by == "absent":
            del entry["by"]
        index.write_text(json.dumps(entry))
        assert not store.claim("acme", "k", "fp", "run_b").owner
    now[0] += 601.0
    assert store.claim("acme", "k", "fp", "run_b").owner


def test_the_sweeper_removes_the_locks_of_ended_processes_only(tmp_path: Path) -> None:
    mine, theirs = FileRunStore(tmp_path), FileRunStore(tmp_path)
    mine.claim("acme", "k1", "fp", new_run_id())
    theirs.claim("acme", "k2", "fp", new_run_id())
    locks = sorted((tmp_path / ".locks").glob("alive-*.lock"))
    assert len(locks) == 2 and all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in locks)
    theirs.close()
    mine.sweep()
    assert len(list((tmp_path / ".locks").glob("alive-*.lock"))) == 2  # too young to tell
    old = time.time() - 7200
    for p in locks:
        os.utime(p, (old, old))
    mine.sweep()
    assert len(list((tmp_path / ".locks").glob("alive-*.lock"))) == 1
    assert not mine.claim("acme", "k1", "fp", new_run_id()).owner  # still held
    assert mine.claim("acme", "k2", "fp", new_run_id()).owner  # its lock is gone: ended
