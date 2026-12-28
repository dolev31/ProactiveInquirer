"""DenseIndex (pinq_service.retrieval.dense): exact cosine top-k, ties by uid, deterministic, and its
self-describing file format, which refuses any file that is not exactly the one it wrote."""

from __future__ import annotations

import hashlib
import inspect
import struct
import threading
from pathlib import Path

import numpy as np
import pytest

from pinq.types import EvidenceUnit
from pinq_service.retrieval import dense
from pinq_service.retrieval.dense import MAGIC, DenseIndex, DenseIndexError, units_digest
from pinq_service.retrieval.embedder import l2_normalize

EMB = '{"backend":"hashing","dim":16}'


def units_of(n: int, corpus: str = "test/dense") -> list[EvidenceUnit]:
    return [
        EvidenceUnit.make(corpus_id=corpus, doc_id=f"d{i}", span="0:1", title=f"t{i}", text=f"x{i}")
        for i in range(n)
    ]


def random_index(n: int = 300, d: int = 16, seed: int = 0) -> DenseIndex:
    rng = np.random.default_rng(seed)
    return DenseIndex(units_of(n), l2_normalize(rng.normal(size=(n, d))), EMB)


def query(d: int = 16, seed: int = 1) -> np.ndarray:
    return l2_normalize(np.random.default_rng(seed).normal(size=(1, d)))[0]


def ranked(index: DenseIndex, q: np.ndarray, k: int) -> list[tuple[str, float]]:
    return [(u.uid, u.score) for u in index.search_vector(q, k)]


# --------------------------------------------------------------------------- ranking


def test_scores_are_the_cosine() -> None:
    index = random_index()
    q = query()
    want = index.vectors.astype(np.float64) @ q.astype(np.float64)
    assert index.scores(q).dtype == np.float64
    assert np.allclose(index.scores(q), want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 7, 50, 299, 300, 1000])
def test_top_k_is_the_exact_sort_of_the_positive_scores(k: int) -> None:
    index = random_index()
    for seed in range(5):
        q = query(seed=seed + 10)
        s = index.scores(q)
        units = index.units
        want = sorted((-float(s[i]), units[i].uid) for i in range(len(units)) if s[i] > 0.0)[:k]
        got = index.search_vector(q, k)
        assert [u.uid for u in got] == [uid for _, uid in want]
        assert [u.score for u in got] == [round(-neg, 6) for neg, _ in want]
        assert all(u.score > 0 for u in got)


def test_identical_vectors_score_bit_identically_wherever_they_sit() -> None:
    rng = np.random.default_rng(3)
    n, d = 5000, 384
    vecs = l2_normalize(rng.normal(size=(n, d)))
    twin = l2_normalize(rng.normal(size=(1, d)))[0]
    at = sorted(rng.choice(n, size=60, replace=False).tolist())
    vecs[at] = twin
    index = DenseIndex(units_of(n), vecs, EMB)
    q = l2_normalize(twin[None, :] + 0.01 * rng.normal(size=(1, d)))[0]
    s = index.scores(q)
    assert len({s[i].tobytes() for i in at}) == 1  # one score, bit for bit
    # and the twins, the best matches, come back in uid order, not in position order
    top = index.search_vector(q, 60)
    assert {u.uid for u in top} == {index.units[i].uid for i in at}
    assert [u.uid for u in top] == sorted(u.uid for u in top)
    assert [u.uid for u in top] != [index.units[i].uid for i in at]  # the order is not position


def test_only_positive_cosines_are_returned() -> None:
    e = np.eye(3, dtype=np.float32)
    index = DenseIndex(units_of(3), np.vstack([e[0], -e[0], e[1]]), EMB)
    assert [u.uid for u in index.search_vector(e[0], 10)] == [index.units[0].uid]
    assert index.search_vector(e[2], 10) == ()  # orthogonal to every unit: nothing
    assert index.search_vector(np.zeros(3, dtype=np.float32), 10) == ()


def test_zero_rows_are_allowed_and_never_returned() -> None:
    vecs = np.zeros((4, 3), dtype=np.float32)
    vecs[2] = [0.0, 1.0, 0.0]
    index = DenseIndex(units_of(4), vecs, EMB)
    assert [u.uid for u in index.search_vector(np.array([0, 1, 0], np.float32), 10)] == [
        index.units[2].uid
    ]


def test_k_at_most_zero_returns_nothing() -> None:
    index = random_index()
    assert index.search_vector(query(), 0) == ()
    assert index.search_vector(query(), -3) == ()


def test_an_empty_index_returns_nothing() -> None:
    index = DenseIndex([], np.zeros((0, 8), dtype=np.float32), EMB)
    assert index.search_vector(query(d=8), 5) == ()


def test_returned_units_are_the_index_units_with_the_score() -> None:
    index = random_index(n=20)
    for u in index.search_vector(query(), 5):
        original = next(x for x in index.units if x.uid == u.uid)
        assert (u.title, u.text, u.doc_id, u.span) == (
            original.title,
            original.text,
            original.doc_id,
            original.span,
        )


def test_search_is_deterministic_across_threads() -> None:
    index = random_index(n=2000, d=64)
    queries = [query(d=64, seed=s) for s in range(20)]
    serial = [ranked(index, q, 25) for q in queries]
    results: list[list[list[tuple[str, float]]]] = []
    lock = threading.Lock()

    def work() -> None:
        mine = [ranked(index, q, 25) for q in queries]
        with lock:
            results.append(mine)

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 8 and all(r == serial for r in results)


# --------------------------------------------------------------------------- validation


@pytest.mark.parametrize(
    "vectors, n_units, match",
    [
        (np.ones(4, dtype=np.float32), 4, "2-D"),
        (np.ones((3, 4), dtype=np.float32) / 2, 4, "units"),
        (np.full((2, 4), np.nan, dtype=np.float32), 2, "finite"),
        (np.full((2, 4), 1.0, dtype=np.float32), 2, "normalised"),
        (np.zeros((2, 0), dtype=np.float32), 2, "dimension"),
    ],
)
def test_bad_vectors_are_refused(vectors: np.ndarray, n_units: int, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        DenseIndex(units_of(n_units), vectors, EMB)


@pytest.mark.parametrize(
    "q, match", [(np.ones(5, np.float32), "dimension"), (np.full(16, np.nan), "finite")]
)
def test_bad_queries_are_refused(q: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        random_index().search_vector(q, 3)


def test_the_index_does_not_alias_the_callers_array() -> None:
    vecs = l2_normalize(np.random.default_rng(0).normal(size=(5, 4)))
    index = DenseIndex(units_of(5), vecs, EMB)
    before = index.vectors.tobytes()
    vecs[:] = 0.0
    assert index.vectors.tobytes() == before
    with pytest.raises(ValueError):
        index.vectors[0, 0] = 1.0  # read-only


# --------------------------------------------------------------------------- the file


def test_the_file_layout_is_as_documented(tmp_path: Path) -> None:
    index = random_index(n=7, d=5)
    path = tmp_path / "emb.f32"
    index.save(path)
    data = path.read_bytes()
    ident = EMB.encode()
    assert data[:8] == MAGIC
    version, n, d, id_len = struct.unpack_from("<IQII", data, 8)
    assert (version, n, d, id_len) == (1, 7, 5, len(ident))
    at = 8 + 20
    assert data[at : at + id_len] == ident
    at += id_len
    assert data[at : at + 32].hex() == units_digest(index.units)
    at += 32
    assert data[at : at + 7 * 5 * 4] == index.vectors.astype("<f4").tobytes()
    at += 7 * 5 * 4
    assert data[at:] == hashlib.sha256(data[:at]).digest()
    assert len(data) == at + 32


def test_same_inputs_write_the_same_bytes_and_load_back_equal(tmp_path: Path) -> None:
    a, b = random_index(seed=5), random_index(seed=5)
    a.save(tmp_path / "a.f32")
    b.save(tmp_path / "b.f32")
    assert (tmp_path / "a.f32").read_bytes() == (tmp_path / "b.f32").read_bytes()
    loaded = DenseIndex.load(tmp_path / "a.f32", expect_units=a.units, expect_embedder_id=EMB)
    assert loaded.vectors.tobytes() == a.vectors.tobytes()
    assert loaded.embedder_id == EMB and loaded.units == a.units
    for s in range(5):
        assert ranked(loaded, query(seed=s), 30) == ranked(a, query(seed=s), 30)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.f32", "b.f32"]  # no temp left


def test_units_digest_covers_uid_title_and_text_in_order() -> None:
    u = units_of(3)
    base = units_digest(u)
    assert units_digest(list(u)) == base
    assert units_digest([u[1], u[0], u[2]]) != base
    from dataclasses import replace

    assert units_digest([replace(u[0], text="other"), u[1], u[2]]) != base
    assert units_digest([replace(u[0], title="other"), u[1], u[2]]) != base
    assert units_digest([replace(u[0], score=9.0), u[1], u[2]]) == base  # a score is not content


def _written(tmp_path: Path) -> tuple[DenseIndex, Path, bytes]:
    index = random_index(n=9, d=6)
    path = tmp_path / "emb.f32"
    index.save(path)
    return index, path, path.read_bytes()


def _load(index: DenseIndex, path: Path, **kw: object) -> DenseIndex:
    args: dict[str, object] = {"expect_units": index.units, "expect_embedder_id": EMB} | kw
    return DenseIndex.load(path, **args)  # type: ignore[arg-type]


def _rehash(body: bytes) -> bytes:
    return body + hashlib.sha256(body).digest()


@pytest.mark.parametrize("cut", [1, 4, 33, 200])
def test_a_truncated_file_is_refused(tmp_path: Path, cut: int) -> None:
    index, path, data = _written(tmp_path)
    path.write_bytes(data[: len(data) - cut])
    with pytest.raises(DenseIndexError, match="size"):
        _load(index, path)


def test_a_file_shorter_than_the_fixed_header_is_refused(tmp_path: Path) -> None:
    index, path, data = _written(tmp_path)
    path.write_bytes(data[:12])
    with pytest.raises(DenseIndexError, match="truncated"):
        _load(index, path)


def test_a_padded_file_is_refused(tmp_path: Path) -> None:
    index, path, data = _written(tmp_path)
    path.write_bytes(data + b"\x00")
    with pytest.raises(DenseIndexError, match="size"):
        _load(index, path)


@pytest.mark.parametrize("where", ["payload", "header_id", "units_sha", "trailer"])
def test_a_flipped_byte_is_refused(tmp_path: Path, where: str) -> None:
    index, path, data = _written(tmp_path)
    id_len = len(EMB.encode())
    at = {
        "payload": 28 + id_len + 32 + 17,
        "header_id": 28 + 3,
        "units_sha": 28 + id_len + 5,
        "trailer": len(data) - 1,
    }[where]
    bad = bytearray(data)
    bad[at] ^= 0x01
    path.write_bytes(bytes(bad))
    with pytest.raises(DenseIndexError, match="sha256"):
        _load(index, path)


def test_a_wrong_magic_is_refused(tmp_path: Path) -> None:
    index, path, data = _written(tmp_path)
    path.write_bytes(_rehash(b"NOTDENSE" + data[8:-32]))
    with pytest.raises(DenseIndexError, match="magic"):
        _load(index, path)


def test_an_unknown_version_is_refused(tmp_path: Path) -> None:
    index, path, data = _written(tmp_path)
    body = bytearray(data[:-32])
    struct.pack_into("<I", body, 8, 2)
    path.write_bytes(_rehash(bytes(body)))
    with pytest.raises(DenseIndexError, match="version 2"):
        _load(index, path)


def test_a_file_of_another_embedder_is_refused(tmp_path: Path) -> None:
    index, path, _ = _written(tmp_path)
    with pytest.raises(DenseIndexError, match="embedder"):
        _load(index, path, expect_embedder_id='{"backend":"other"}')


def test_a_file_for_another_number_of_units_is_refused(tmp_path: Path) -> None:
    index, path, _ = _written(tmp_path)
    with pytest.raises(DenseIndexError, match=r"9 vectors.*8 units"):
        _load(index, path, expect_units=index.units[:8])


def test_a_file_for_other_units_of_the_same_count_is_refused(tmp_path: Path) -> None:
    index, path, _ = _written(tmp_path)
    other = units_of(9, corpus="test/other")
    with pytest.raises(DenseIndexError, match="units sha256"):
        _load(index, path, expect_units=other)


def test_a_header_claiming_a_huge_index_is_refused_before_any_allocation(tmp_path: Path) -> None:
    index, path, data = _written(tmp_path)
    body = bytearray(data[:-32])
    struct.pack_into("<Q", body, 12, 2**60)  # n
    path.write_bytes(_rehash(bytes(body)))
    with pytest.raises(DenseIndexError, match="size"):
        _load(index, path)


def test_the_format_never_uses_pickle() -> None:
    src = inspect.getsource(dense)
    for banned in ("import pickle", "pickle.load", "np.load(", "allow_pickle", "marshal"):
        assert banned not in src
