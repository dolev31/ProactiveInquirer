"""How many cores the process may use, and that the local embedder starts no more threads than that.

onnxruntime starts one thread for each core of the machine. In a container that may use 8 of a
node's 128 cores a request's searches took 17 to 24 s instead of 0.7 s (measured)."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from pinq_service import cli, cores
from pinq_service.doctor import run_doctor
from pinq_service.retrieval import embedder as emb
from pinq_service.settings import Settings
from pinq_service.sources.hosted import embedder_pool


@pytest.fixture
def machine(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """A Linux machine of 128 cores on which nothing limits this process, until told otherwise."""

    class Machine:
        mount = tmp_path / "sys/fs/cgroup"
        proc = tmp_path / "proc/self/cgroup"

        def affinity(self, n: int) -> None:
            monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(n)), raising=False)

        def file(self, path: str, text: str) -> Path:
            p = self.mount / path
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            return p

        def cgroup(self, text: str) -> None:
            self.proc.parent.mkdir(parents=True, exist_ok=True)
            self.proc.write_text(text)

    m = Machine()
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    monkeypatch.setattr(cores, "PROC_CGROUP", m.proc)
    monkeypatch.setattr(cores, "CGROUP_MOUNT", m.mount)
    m.affinity(128)
    return m


def test_nothing_limits_a_plain_machine(machine: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert cores.allowed_cores() == (None, "")
    machine.cgroup("0::/user.slice/session-1.scope\n")
    machine.file("user.slice/session-1.scope/cpu.max", "max 100000\n")
    assert cores.allowed_cores() == (None, "")
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)  # macOS and Windows have none
    assert cores.allowed_cores() == (None, "")


def test_the_scheduler_affinity_limits_it(machine: Any) -> None:
    machine.affinity(8)
    n, why = cores.allowed_cores()
    assert n == 8 and "affinity" in why and "128" in why


@pytest.mark.parametrize(
    ("quota", "n"),
    [
        ("400000 100000", 4),
        ("150000 100000", 2),  # rounded up
        ("50000 100000", 1),  # below one core
        ("1000 100000", 1),
        ("50000 25000", 2),
        ("12800000 100000", None),  # as many as the machine has
        ("99900000 100000", None),
        ("max 100000", None),
        ("max", None),
        ("", None),
        ("0 100000", None),
        ("400000 0", None),
        ("400000", None),
        ("four 100000", None),
        ("9" * 400 + " 1", None),  # too large for a float
        ("9" * 5000 + " 1", None),  # too long for `int`
    ],
)
def test_a_cgroup_v2_quota_limits_it(machine: Any, quota: str, n: int | None) -> None:
    """In a container the process's own cgroup is the root of what it sees."""
    machine.cgroup("0::/\n")
    file = machine.file("cpu.max", quota + "\n")
    got, why = cores.allowed_cores()
    assert got == n
    assert (str(file) in why) is (n is not None)


@pytest.mark.parametrize("path", ["//a/b", "///a", "/../..", "a/b", ""])
def test_a_path_that_is_none_is_not_an_error(machine: Any, path: str) -> None:
    """Whatever stands in /proc/self/cgroup, the limit at the root of the mount is read."""
    machine.cgroup(f"0::{path}\n")
    machine.file("cpu.max", "200000 100000\n")
    assert cores.allowed_cores()[0] == 2


@pytest.mark.parametrize(
    ("quota", "period", "n"),
    [("400000", "100000", 4), ("30000", "100000", 1), ("-1", "100000", None), ("400000", "", None)],
)
@pytest.mark.parametrize(
    ("name", "folder"),
    [("cpu", "cpu"), ("cpu,cpuacct", "cpu,cpuacct"), ("cpuacct,cpu", "cpu")],  # RHEL 7: the last
)
@pytest.mark.parametrize("path", ["/", "/docker/0123abc"])  # with a cgroup namespace, and without
def test_a_cgroup_v1_quota_limits_it(
    machine: Any, quota: str, period: str, n: int | None, name: str, folder: str, path: str
) -> None:
    machine.cgroup(f"12:memory:{path}\n4:{name}:{path}\n1:name=systemd:{path}\n0::{path}\n")
    machine.file(f"{folder}/cpu.cfs_quota_us", quota + "\n")
    machine.file(f"{folder}/cpu.cfs_period_us", period + "\n")
    assert cores.allowed_cores()[0] == n


def test_a_quota_of_a_group_above_binds_too(machine: Any) -> None:
    """A slice's limit holds for every service in it, whose own file says "max"."""
    machine.cgroup("0::/seek.slice/seek.service\n")
    machine.file("seek.slice/seek.service/cpu.max", "max 100000\n")
    machine.file("seek.slice/cpu.max", "300000 100000\n")
    assert cores.allowed_cores()[0] == 3
    machine.file("seek.slice/seek.service/cpu.max", "200000 100000\n")
    assert cores.allowed_cores()[0] == 2


def test_the_smaller_of_both_counts(machine: Any) -> None:
    machine.cgroup("0::/\n")
    machine.file("cpu.max", "400000 100000\n")
    machine.affinity(16)
    n, why = cores.allowed_cores()
    assert n == 4 and "cpu.max" in why
    machine.affinity(2)
    n, why = cores.allowed_cores()
    assert n == 2 and "affinity" in why


def test_files_that_are_missing_or_cannot_be_read_limit_nothing(
    machine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    machine.cgroup("0::/\n")
    (machine.mount / "cpu.max").mkdir(parents=True)  # reading it raises
    assert cores.allowed_cores() == (None, "")
    machine.proc.write_bytes(b"\xff\xfe not a cgroup file\n")
    assert cores.allowed_cores() == (None, "")

    def no(_: int) -> set[int]:
        raise OSError("not permitted")

    monkeypatch.setattr(os, "sched_getaffinity", no, raising=False)
    assert cores.allowed_cores() == (None, "")


def test_the_root_is_read_when_the_process_file_is_missing(machine: Any) -> None:
    machine.file("cpu.max", "400000 100000\n")
    assert cores.allowed_cores()[0] == 4
    machine.file("cpu/cpu.cfs_quota_us", "200000\n")
    machine.file("cpu/cpu.cfs_period_us", "100000\n")
    assert cores.allowed_cores()[0] == 2


# ------------------------------------------------------------------------ the embedder


@pytest.fixture
def threads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[int | None]:
    """The `threads` of every local model that is loaded, in order."""
    got: list[int | None] = []

    class TextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None, threads: int | None) -> None:
            got.append(threads)
            self.embedding_size, self.model = 4, types.SimpleNamespace(_model_dir=tmp_path / "none")

        @staticmethod
        def list_supported_models() -> list[dict[str, Any]]:
            return []

    mod = types.ModuleType("fastembed")
    mod.TextEmbedding = TextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", mod)
    return got


def _loads(settings: Settings) -> None:
    """The index's embedder, and then the queries' for that collection."""
    made = cli._embedder(settings, "fastembed")
    embedder_pool(settings)(made.identity())


def test_the_index_and_the_queries_are_embedded_with_the_allowed_cores(
    machine: Any, threads: list[int | None]
) -> None:
    _loads(Settings())
    assert threads == [None, None]  # nothing limits it: as before
    machine.file("cpu.max", "400000 100000\n")
    _loads(Settings())
    assert threads[2:] == [4, 4]
    _loads(Settings(embed_threads=6))
    assert threads[4:] == [6, 6]  # what the operator says


def test_the_threads_are_no_part_of_the_identity(threads: list[int | None]) -> None:
    one, six = (emb.embedder_from_spec("fastembed", threads=n) for n in (1, 6))
    assert one.identity() == six.identity() and "threads" not in json.loads(one.identity())
    assert threads == [1, 6]
    emb.embedder_for_identity(one.identity(), threads=6)


def test_the_setting_is_at_least_one(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().embed_threads is None
    monkeypatch.setenv("PINQ_SEEK_EMBED_THREADS", "3")
    assert Settings().embed_threads == 3
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            Settings(embed_threads=bad)


def test_doctor_says_how_many_and_why(machine: Any) -> None:
    def said(env: dict[str, str]) -> str:
        checks = {c.name: c for c in run_doctor(offline=True, env=env)}
        assert checks["embedding threads"].status == "INFO"
        return checks["embedding threads"].detail

    assert "128" in said({}) and "nothing limits" in said({})
    file = machine.file("cpu.max", "400000 100000\n")
    assert said({}).startswith("4:") and str(file) in said({})
    machine.affinity(2)
    assert said({}).startswith("2:") and "affinity" in said({})
    assert said({"PINQ_SEEK_EMBED_THREADS": "6"}) == "6: PINQ_SEEK_EMBED_THREADS"
