"""A hosted collection WITHOUT the applicability index is byte for byte what it was before the
index existed: manifest, files, cache key, memory estimate, identity, tool listing, search
results, evidence uids, errors, and what the CLI prints.

The values were recorded by running the code from BEFORE this feature with
`tests/seek/_applies_base.py`, twice, and the two recordings agreed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.seek._applies_base import collection, commands, environment

BASE_PLAIN = json.loads(
    '{"cache_key": [["acme", "wiki", "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf"]], "cached_bytes": 36480, "calls": [{"error": "", "items": [["d1", "Paris", "https://x/1", 31], ["d2", "Berlin", null, 33]], "uids": ["766aac750364e78af4e8f82d2787175a3fccd22dbd2c1975cc1968c8be3c0662", "053ca2e96b12bd2ec581acd15b75670588d7e6dc2e14787a3b948a68dca39a9f"]}, {"error": "", "items": [["d4", "Rivers", null, 1199], ["d4", "Rivers", null, 799], ["d2", "Berlin", null, 33]], "uids": ["1377940c9285fa2e683bde112e7a1a3db4759250e8b5f5929231c9c3ae00d2f9", "47842791c604515cb11e83d25179d7a2c9ba6f1d89331433d31168e94f67a834", "053ca2e96b12bd2ec581acd15b75670588d7e6dc2e14787a3b948a68dca39a9f"]}, {"error": "", "items": [], "uids": []}, {"error": "\'query\' must be a non-empty string", "items": [], "uids": []}, {"error": "\'k\' must be an integer in 1..50", "items": [], "uids": []}, {"error": "unexpected argument(s): other", "items": [], "uids": []}], "delete_plan": ["docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl", "manifest.json"], "files": {".lock": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl": "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf", "manifest.json": "c5965984d4824315eaa330baceed13a2d27737a94dc8bcc39e34fb2c1fe33f85"}, "identity": "hosted:acme/wiki@46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf", "listing": [{"description": "Keyword (BM25) search over the collection \'wiki\'.", "input_schema": "{\\"additionalProperties\\":false,\\"properties\\":{\\"k\\":{\\"maximum\\":50,\\"minimum\\":1,\\"type\\":\\"integer\\"},\\"query\\":{\\"minLength\\":1,\\"type\\":\\"string\\"}},\\"required\\":[\\"query\\"],\\"type\\":\\"object\\"}", "kind": "search", "name": "search", "query_arg": "query", "read_only": true, "refused_reason": "", "source": "hosted:wiki"}], "manifest": "{\\"created_at\\": \\"2026-12-22T09:00:00+00:00\\", \\"docs\\": \\"docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl\\", \\"n_docs\\": 4, \\"name\\": \\"wiki\\", \\"sha256\\": \\"46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf\\"}", "returned": {"created_at": "2026-12-22T09:00:00+00:00", "docs": "docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl", "n_docs": 4, "name": "wiki", "sha256": "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf"}, "summary": [{"created_at": "2026-12-22T09:00:00+00:00", "n_docs": 4, "n_sources": null, "name": "wiki", "sha256": "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf", "tenant": "acme"}]}'  # pragma: allowlist secret
)

BASE_HYBRID = json.loads(
    '{"cache_key": [["acme", "wiki", "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf+emb-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf-0d8499b20d198dc7.f32@1281e22a0b6178e752766b31e4654c38f7aa9af92220a7a4a9a5d090a3b5bb7f"]], "cached_bytes": 37916, "calls": [{"error": "", "items": [["d1", "Paris", "https://x/1", 31], ["d2", "Berlin", null, 33]], "uids": ["766aac750364e78af4e8f82d2787175a3fccd22dbd2c1975cc1968c8be3c0662", "053ca2e96b12bd2ec581acd15b75670588d7e6dc2e14787a3b948a68dca39a9f"]}, {"error": "", "items": [["d4", "Rivers", null, 1199], ["d2", "Berlin", null, 33], ["d4", "Rivers", null, 799]], "uids": ["1377940c9285fa2e683bde112e7a1a3db4759250e8b5f5929231c9c3ae00d2f9", "053ca2e96b12bd2ec581acd15b75670588d7e6dc2e14787a3b948a68dca39a9f", "47842791c604515cb11e83d25179d7a2c9ba6f1d89331433d31168e94f67a834"]}, {"error": "", "items": [], "uids": []}, {"error": "\'query\' must be a non-empty string", "items": [], "uids": []}, {"error": "\'k\' must be an integer in 1..50", "items": [], "uids": []}, {"error": "unexpected argument(s): other", "items": [], "uids": []}], "delete_plan": ["docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl", "emb-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf-0d8499b20d198dc7.f32", "manifest.json"], "files": {".lock": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl": "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf", "emb-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf-0d8499b20d198dc7.f32": "1281e22a0b6178e752766b31e4654c38f7aa9af92220a7a4a9a5d090a3b5bb7f", "manifest.json": "d95f7030e3233f78252578649a93433ef4c3c4505781e83e312356f384c0cc7b"}, "identity": "hosted:acme/wiki@46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf+hybrid:0d8499b20d198dc7:1281e22a0b6178e7:rrf_k=60:depth=100", "listing": [{"description": "Hybrid (BM25 and dense, fused) search over the collection \'wiki\'.", "input_schema": "{\\"additionalProperties\\":false,\\"properties\\":{\\"k\\":{\\"maximum\\":50,\\"minimum\\":1,\\"type\\":\\"integer\\"},\\"query\\":{\\"minLength\\":1,\\"type\\":\\"string\\"}},\\"required\\":[\\"query\\"],\\"type\\":\\"object\\"}", "kind": "search", "name": "search", "query_arg": "query", "read_only": true, "refused_reason": "", "source": "hosted:wiki"}], "manifest": "{\\"created_at\\": \\"2026-12-22T09:00:00+00:00\\", \\"docs\\": \\"docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl\\", \\"n_docs\\": 4, \\"name\\": \\"wiki\\", \\"retrieval\\": {\\"artifact\\": \\"emb-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf-0d8499b20d198dc7.f32\\", \\"artifact_bytes\\": 1436, \\"artifact_sha256\\": \\"1281e22a0b6178e752766b31e4654c38f7aa9af92220a7a4a9a5d090a3b5bb7f\\", \\"depth\\": 100, \\"embedder\\": \\"{\\\\\\"backend\\\\\\":\\\\\\"hashing\\\\\\",\\\\\\"dim\\\\\\":64,\\\\\\"norm\\\\\\":\\\\\\"l2\\\\\\",\\\\\\"seed\\\\\\":\\\\\\"\\\\\\",\\\\\\"version\\\\\\":1}\\", \\"mode\\": \\"hybrid\\", \\"rrf_k\\": 60}, \\"sha256\\": \\"46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf\\"}", "returned": {"created_at": "2026-12-22T09:00:00+00:00", "docs": "docs-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf.jsonl", "n_docs": 4, "name": "wiki", "retrieval": {"artifact": "emb-46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf-0d8499b20d198dc7.f32", "artifact_bytes": 1436, "artifact_sha256": "1281e22a0b6178e752766b31e4654c38f7aa9af92220a7a4a9a5d090a3b5bb7f", "depth": 100, "embedder": "{\\"backend\\":\\"hashing\\",\\"dim\\":64,\\"norm\\":\\"l2\\",\\"seed\\":\\"\\",\\"version\\":1}", "mode": "hybrid", "rrf_k": 60}, "sha256": "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf"}, "summary": [{"created_at": "2026-12-22T09:00:00+00:00", "n_docs": 4, "n_sources": null, "name": "wiki", "sha256": "46ef86cdc5080ce5d88a8fa995db5003bd1a7c6bc4c76a48b0d5c5d8b286a8bf", "tenant": "acme"}]}'  # pragma: allowlist secret
)

BASE_CLI = json.loads(
    '[{"argv": ["index", "{docs}", "--tenant", "acme", "--name", "notes", "--dry-run"], "code": 0, "text": "dry run: would publish acme/notes: 2 docs from 2 files, sha256 06233aec08a28868f0658ccca5302d66df1a8cd18d4d642a7231b64f816c25e6 (acme/notes is not registered); nothing written\\n  a.txt  txt  1 docs\\n  b.md  md  1 docs\\n"}, {"argv": ["index", "{docs}", "--tenant", "acme", "--name", "notes"], "code": 0, "text": "indexed acme/notes: 2 docs from 2 files, sha256 06233aec08a28868f0658ccca5302d66df1a8cd18d4d642a7231b64f816c25e6\\nsearch it with {\\"type\\": \\"hosted\\", \\"collection\\": \\"notes\\"} (tenant acme)\\n"}, {"argv": ["index", "{docs}", "--tenant", "acme", "--name", "notes", "--sync"], "code": 0, "text": "sync acme/notes: 0 added, 0 changed, 0 removed, 2 unchanged\\n  unchanged  a.txt\\n  unchanged  b.md\\nno change: acme/notes is already sha256 06233aec08a28868f0658ccca5302d66df1a8cd18d4d642a7231b64f816c25e6 (nothing written)\\n"}, {"argv": ["collections", "show", "--tenant", "acme", "--name", "notes"], "code": 0, "text": "{\\n  \\"created_at\\": \\"2026-12-22T09:00:00+00:00\\",\\n  \\"docs\\": \\"docs-06233aec08a28868f0658ccca5302d66df1a8cd18d4d642a7231b64f816c25e6.jsonl\\",\\n  \\"n_docs\\": 2,\\n  \\"name\\": \\"notes\\",\\n  \\"sha256\\": \\"06233aec08a28868f0658ccca5302d66df1a8cd18d4d642a7231b64f816c25e6\\",\\n  \\"sources\\": [\\n    {\\n      \\"bytes\\": 51,\\n      \\"extractor\\": \\"pinq_service.localdocs.txt\\",\\n      \\"extractor_version\\": \\"1\\",\\n      \\"kind\\": \\"txt\\",\\n      \\"n_docs\\": 1,\\n      \\"path\\": \\"a.txt\\",\\n      \\"sha256\\": \\"e089ba4146eef9e85db24a870e6c38db72823f6af31e9d4f6876a80c22b61bb2\\"\\n    },\\n    {\\n      \\"bytes\\": 54,\\n      \\"extractor\\": \\"pinq_service.localdocs.md\\",\\n      \\"extractor_version\\": \\"1\\",\\n      \\"kind\\": \\"md\\",\\n      \\"n_docs\\": 1,\\n      \\"path\\": \\"b.md\\",\\n      \\"sha256\\": \\"768ab96e88d1e51cd0047f1dde81c3672a09517bc2471b50976ab5309b6ad84a\\"\\n    }\\n  ]\\n}\\nenabled for acme: yes\\n"}, {"argv": ["collections", "list"], "code": 0, "text": "TENANT  NAME   DOCS  SHA256        CREATED                    ENABLED  SOURCES\\nacme    notes  2     06233aec08a2  2026-12-22T09:00:00+00:00  yes      2\\n"}, {"argv": ["collections", "delete", "--tenant", "acme", "--name", "notes"], "code": 1, "text": "would delete acme/notes (2 docs, sha256 06233aec08a2):\\n  ROOT/collections/acme/notes/docs-06233aec08a28868f0658ccca5302d66df1a8cd18d4d642a7231b64f816c25e6.jsonl\\n  ROOT/collections/acme/notes/manifest.json\\ntenant acme loses access (its collections list names notes)\\nnothing deleted: pass --yes to delete\\n"}]'  # pragma: allowlist secret
)


@pytest.mark.parametrize(("hybrid", "base"), [(False, BASE_PLAIN), (True, BASE_HYBRID)])
def test_a_collection_without_the_index_is_the_commit_before_s(
    tmp_path: Path, hybrid: bool, base: dict
) -> None:
    got = json.loads(json.dumps(collection(tmp_path, hybrid=hybrid)))
    for key in sorted(base):  # one key at a time: a failure names what moved
        assert got[key] == base[key], key
    assert set(got) == set(base)


# Printed since the `dossier` format was added, on purpose: a tenant without default sources gets an
# empty answer to every call that names none, so the command that makes them says what to run next. The recording
# above stays as it was taken; the later line is taken out of what is compared, and must be there.
PRINTED_SINCE = {
    "index {docs} --tenant acme --name notes": (
        "an agent's tool names no source and reads the tenant's default sources, of which there "
        "are none: pinq-seek collections default --tenant acme --name notes\n"
    )
}


def test_the_commands_print_what_the_commit_before_printed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name, value in environment(tmp_path).items():
        monkeypatch.setenv(name, value)
    got = commands(tmp_path)
    for one, base in zip(got, BASE_CLI, strict=True):
        later = PRINTED_SINCE.get(" ".join(base["argv"]), "")
        assert one["text"].endswith(later)
        one["text"] = one["text"].removesuffix(later)
        assert one == base, " ".join(base["argv"])
