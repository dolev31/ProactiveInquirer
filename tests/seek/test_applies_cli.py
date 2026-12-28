"""`pinq-seek index --applies-to MODEL`: says what it will send before it sends it and what it cost
after, stops at a spending limit, resumes without paying twice, and publishes whole or not at
all. Without the option (and no `PINQ_SEEK_APPLIES_MODEL`) nothing changes (test_applies_off.py)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from tests.seek._applies_fakes import FakeModel, entry, reply

from pinq_service import cli, llm
from pinq_service.applicability import identity_of
from pinq_service.retrieval.embedder import HashingEmbedder
from pinq_service.settings import Settings
from pinq_service.sources.base import ToolCall
from pinq_service.sources.hosted import CollectionRegistry, HostedSource

GW_KEY = "gateway-key-" + "g" * 40  # pragma: allowlist secret
FREE = {"input": 0.0, "output": 0.0, "cached_input": 0.0}


@pytest.fixture(autouse=True)
def seek_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for k in list(os.environ):
        if k.startswith("PINQ_SEEK_"):
            monkeypatch.delenv(k)
    monkeypatch.setenv("PINQ_SEEK_TENANTS_FILE", str(tmp_path / "tenants.json"))
    monkeypatch.setenv("PINQ_SEEK_COLLECTIONS_DIR", str(tmp_path / "collections"))
    monkeypatch.setenv("PINQ_SEEK_RUNSTORE_DIR", str(tmp_path / "runs"))
    monkeypatch.setenv("PINQ_SEEK_LLM_BASE_URL", "https://gw.example/v1")
    monkeypatch.setenv("PINQ_SEEK_APPLIES_CONCURRENCY", "1")
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    prices = tmp_path / "prices.json"
    prices.write_text(
        json.dumps({"version": "t", "models": {"free": FREE, "paid": {**FREE, "output": 100.0}}})
    )
    monkeypatch.setenv("PINQ_SEEK_PRICE_TABLE", str(prices))
    key = tmp_path / "acme.key"
    key.write_text("tenant-key-" + "k" * 40)
    assert cli.main(["tenants", "add", "--id", "acme", "--key-file", str(key)]) == 0
    docs = tmp_path / "docs"
    docs.mkdir()
    for word in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot"):
        (docs / f"{word}.txt").write_text(f"{word} rules are written here.")
    return tmp_path


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    """The gateway's model, faked; the real price table and cost bound stay."""
    fake = FakeModel()
    real = llm.applies_client

    def client(*args: Any, **kw: Any) -> Any:
        return fake, real(*args, **kw)[1]

    monkeypatch.setattr(cli, "applies_client", client)
    return fake


def run(root: Path, capsys: pytest.CaptureFixture[str], *more: str) -> tuple[int, str, str]:
    capsys.readouterr()
    code = cli.main(["index", str(root / "docs"), "--tenant", "acme", "--name", "notes", *more])
    out = capsys.readouterr()
    assert GW_KEY not in out.out + out.err
    return code, out.out, out.err


def manifest(root: Path) -> dict | None:
    return CollectionRegistry(root / "collections").manifest("acme", "notes")


def test_it_publishes_an_index_and_says_what_it_sends_and_what_it_cost(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    code, out, err = run(seek_env, capsys, "--applies-to", "free")
    assert code == 0, err
    assert "6 passages: 2 calls to free expected" in out
    assert "gw.example" in out  # where the text goes
    assert out.index("expected") < out.index("recorded cost $0.0000") < out.index("indexed acme")
    m = manifest(seek_env)
    assert m is not None and m["applies"]["identity"] == identity_of("free", "low")
    assert f"applicability index: {m['applies']['artifact']}" in out
    coll = CollectionRegistry(seek_env / "collections").get("acme", "notes")
    src = HostedSource("hosted:notes", coll)
    args = {"query": "an echo question", "k": 1, "applies_to": True}
    r = src.call(ToolCall(src.name, "search", args), timeout_s=5)
    assert [i.doc_id for i in r.items] == ["echo.txt"]


def test_the_setting_is_the_default_and_none_turns_it_off(
    seek_env: Path,
    capsys: pytest.CaptureFixture[str],
    model: FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert run(seek_env, capsys)[0] == 0
    assert "applies" not in (manifest(seek_env) or {}) and model.calls == 0
    monkeypatch.setenv("PINQ_SEEK_APPLIES_MODEL", "free")
    assert run(seek_env, capsys)[0] == 0
    assert "applies" in (manifest(seek_env) or {})
    assert run(seek_env, capsys, "--applies-to", "none")[0] == 0
    assert "applies" not in (manifest(seek_env) or {})
    monkeypatch.setenv("PINQ_SEEK_APPLIES_MODEL", "")
    assert run(seek_env, capsys)[0] == 0 and "applies" not in (manifest(seek_env) or {})


def test_sync_asks_only_about_what_changed(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    assert run(seek_env, capsys, "--applies-to", "free", "--sync")[0] == 0
    model.prompts.clear()
    code, out, _ = run(seek_env, capsys, "--applies-to", "free", "--sync")
    assert code == 0 and "no change" in out and model.calls == 0
    (seek_env / "docs" / "bravo.txt").write_text("bravo rules have changed.")
    (seek_env / "docs" / "golf.txt").write_text("golf rules are new.")
    (seek_env / "docs" / "alpha.txt").unlink()
    code, out, _ = run(seek_env, capsys, "--applies-to", "free", "--sync")
    assert code == 0 and "6 passages, 4 known: 1 call to free expected" in out
    assert [b.split()[-2:] for b in model.bodies] == [["have", "changed."], ["are", "new."]]


def test_sync_counts_a_change_of_the_index_as_a_change(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    assert run(seek_env, capsys, "--sync")[0] == 0
    _, out, _ = run(seek_env, capsys, "--sync", "--applies-to", "free")
    assert "applicability index: none -> free" in out and "no change" not in out
    _, out, _ = run(seek_env, capsys, "--sync", "--applies-to", "paid")
    assert "applicability index: free -> paid" in out
    _, out, _ = run(seek_env, capsys, "--sync")
    assert "applicability index: paid -> none" in out
    assert "applies" not in (manifest(seek_env) or {})


def test_dropping_an_index_is_said_with_or_without_sync(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    """It was paid for, and its file is collected: an operator who forgot the option must see it."""
    assert run(seek_env, capsys, "--applies-to", "free")[0] == 0
    for more in (("--dry-run",), ()):
        _, out, _ = run(seek_env, capsys, *more)
        assert "applicability index: free -> none" in out and "--applies-to free" in out
    _, out, _ = run(seek_env, capsys)
    assert "applicability" not in out


def test_dry_run_counts_the_calls_and_makes_none(
    seek_env: Path,
    capsys: pytest.CaptureFixture[str],
    model: FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LITELLM_API_KEY")  # a dry run needs no key
    code, out, err = run(seek_env, capsys, "--applies-to", "free", "--dry-run")
    assert code == 0, err
    assert "6 passages: 2 calls to free expected" in out and "nothing written" in out
    assert model.calls == 0 and not (seek_env / "collections").exists()
    monkeypatch.setenv("LITELLM_API_KEY", GW_KEY)
    assert run(seek_env, capsys, "--applies-to", "free")[0] == 0
    (seek_env / "docs" / "golf.txt").write_text("golf rules are new.")
    before = manifest(seek_env)
    _, out, _ = run(seek_env, capsys, "--applies-to", "free", "--dry-run", "--sync")
    assert "7 passages, 6 known: 1 call to free expected" in out and manifest(seek_env) == before


def test_the_spending_stop_publishes_nothing_and_a_higher_one_finishes(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    model.usd = 0.5  # at most 6,000 completion tokens at $100 a million: $0.60 a call
    code, out, err = run(seek_env, capsys, "--applies-to", "paid", "--applies-max-usd", "1")
    assert code == 2 and manifest(seek_env) is None
    assert model.calls == 1 and "recorded cost $0.5000" in out
    assert "4 of 6 done and kept" in err and "$1.00" in err
    model.prompts.clear()
    code, out, err = run(seek_env, capsys, "--applies-to", "paid", "--applies-max-usd", "2")
    assert code == 0, err
    assert model.calls == 1 and "6 passages, 4 known: 1 call" in out
    assert "applies" in (manifest(seek_env) or {})


@pytest.mark.parametrize("bad", ["-1", "nan", "inf", "lots"])
def test_a_stop_that_cannot_stop_is_refused(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel, bad: str
) -> None:
    try:
        code = run(seek_env, capsys, "--applies-to", "free", f"--applies-max-usd={bad}")[0]
    except SystemExit as e:  # argparse
        code = int(e.code or 0)
    assert code == 2 and model.calls == 0 and manifest(seek_env) is None


def test_a_stop_without_an_index_is_refused(
    seek_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(seek_env, capsys, "--applies-max-usd", "1")
    assert code == 2 and "--applies-to" in err and manifest(seek_env) is None


def test_a_partly_failed_build_names_the_files_and_publishes_nothing(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    model.script = lambda p, i: reply([entry(n, b) for n, b in p.items() if "bravo" not in b])
    code, _, err = run(seek_env, capsys, "--applies-to", "free")
    assert code == 2 and "bravo.txt: the reply left it out" in err and "5 of 6 done" in err
    assert manifest(seek_env) is None
    assert "notes" not in json.loads((seek_env / "tenants.json").read_text())["tenants"][0].get(
        "collections", []
    )


def test_an_interruption_is_reported_and_resumed(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    def stop(i: int) -> None:
        if i == 1:
            raise KeyboardInterrupt

    model.on_call = stop
    code, _, err = run(seek_env, capsys, "--applies-to", "free")
    assert code == 2 and "interrupted" in err and "kept" in err and manifest(seek_env) is None
    model.on_call = None
    model.prompts.clear()
    code, out, _ = run(seek_env, capsys, "--applies-to", "free")
    assert code == 0 and "6 passages, 4 known" in out and len(model.bodies) == 2


def test_a_limit_that_an_unknown_price_makes_empty_is_refused(
    seek_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    model: FakeModel,
) -> None:
    monkeypatch.setenv("PINQ_SEEK_MODEL_PRICES", '{"unpriced": "unknown"}')
    code, _, err = run(seek_env, capsys, "--applies-to", "unpriced", "--applies-max-usd", "1")
    assert code == 2 and "cannot limit unpriced" in err and "PINQ_SEEK_MODEL_PRICES" in err
    assert not model.prompts and manifest(seek_env) is None
    code, out, _ = run(seek_env, capsys, "--applies-to", "unpriced")  # without a limit it runs
    assert "$" not in out and "cost unknown: no price for unpriced" in out  # never a silent zero
    assert code == 0


@pytest.mark.parametrize(
    ("unset", "applies", "names"),
    [
        ("PINQ_SEEK_LLM_BASE_URL", "free", "PINQ_SEEK_LLM_BASE_URL"),
        ("LITELLM_API_KEY", "free", "LITELLM_API_KEY"),
        ("", "gpt-nobody", "no price for 'gpt-nobody'"),
    ],
)
def test_a_model_that_cannot_be_called_is_refused_before_anything_is_written(
    seek_env: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    unset: str,
    applies: str,
    names: str,
) -> None:
    if unset:
        monkeypatch.delenv(unset)
    code, _, err = run(seek_env, capsys, "--applies-to", applies)
    assert code == 2 and names in err
    assert not (seek_env / "collections").exists()


def test_it_combines_with_embed(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    argv = ("--applies-to", "free", "--embed", "hashing:32", "--sync")
    code, out, err = run(seek_env, capsys, *argv)
    assert code == 0, err
    m = manifest(seek_env) or {}
    assert m["retrieval"]["embedder"] == HashingEmbedder(32).identity() and "applies" in m
    assert "hybrid: dense file" in out and "applicability index: applies-" in out
    model.prompts.clear()
    code, out, _ = run(seek_env, capsys, *argv)
    assert "no change" in out and model.calls == 0
    _, out, _ = run(seek_env, capsys, "--applies-to", "free", "--sync")
    assert "retrieval: hybrid -> bm25" in out and model.calls == 0
    assert "applies" in (manifest(seek_env) or {})


def test_show_reports_it_and_the_expansions_are_never_printed(
    seek_env: Path, capsys: pytest.CaptureFixture[str], model: FakeModel
) -> None:
    model.script = lambda p, i: reply([{**entry(n, b), "said_as": ["zebra crossing words"]} for n, b in p.items()])  # fmt: skip
    _, out, err = run(seek_env, capsys, "--applies-to", "free")
    assert cli.main(["collections", "show", "--tenant", "acme", "--name", "notes"]) == 0
    shown = capsys.readouterr().out
    assert "applicability index: 6 passages by free (reasoning effort low, prompt " in shown
    assert cli.main(["collections", "list"]) == 0
    assert "zebra" not in out + err + shown + capsys.readouterr().out


def test_the_settings_default_to_off() -> None:
    s = Settings.from_env({})
    assert (s.applies_model, s.applies_reasoning_effort, s.applies_concurrency) == ("", "low", 4)
