"""The `evidence` result format is OFF unless a request or a connection names it, and off is
the service of the commit before it: the response, the stored run record, the MCP tool listing
and text, the idempotency fingerprint, the stream's final event, `GET /v1/runs/{id}` and the
metric families, byte for byte.

The goldens below were recorded by running `tests/seek/_evidence_base.py` (`python -m
tests.seek._evidence_base`, `wire_goldens`) with this repository's `src` on the
path, BEFORE any file under `src/` was edited, and nothing here derives a golden from the code
under test (the technique of test_anticipate_driver.py). Two further pins are inherited:
test_anticipate_surfaces.py pins all 24 listings and the 8 fingerprints of the code before
`also_needed`, and test_anticipate_driver.py the off run, response and record of that code; both stay unchanged
and must keep passing.

Wall-clock fields (latency_ms_by_stage, wall_ms, ttft_ms, rate_limit_stall_ms) are machine
artifacts: scrubbed, never compared. A run id is random and scrubbed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.seek._evidence_base import wire_goldens

from pinq_service import api, mcp_server  # noqa: F401  (api first: mcp_server needs it loaded)

# wire_goldens(tmp) before the feature: each leaf is the sha256 of the canonical JSON (or text)
# of one surface of a real app serving a fake model and fake sources
WIRE_AT_0892BB08: dict[str, Any] = {
    "brief_server": {
        "http_citing": {
            "record": (
                "e367f885518c62a71cfb16475259ec25fa6c55bea8a8576a265cf0b61c27a6d7"  # pragma: allowlist secret
            ),
            "response": (
                "80f3ed0d854446ca70dfb24893ded73afca2d7a6fa5f7fb2d13161bca9d21044"  # pragma: allowlist secret
            ),
            "run_get": (
                "80f3ed0d854446ca70dfb24893ded73afca2d7a6fa5f7fb2d13161bca9d21044"  # pragma: allowlist secret
            ),
        },
        "http_stream_final": (
            "b33d28ca102ffd798f56a7bd935c025ebd560b263e088832298efb40604c3834"  # pragma: allowlist secret
        ),
        "http_unset": {
            "record": (
                "a5aaf99ba72d6d6adfc4e6104ca9a916c0ed70bb996fcec83313221039bf9973"  # pragma: allowlist secret
            ),
            "response": (
                "b33d28ca102ffd798f56a7bd935c025ebd560b263e088832298efb40604c3834"  # pragma: allowlist secret
            ),
            "run_get": (
                "b33d28ca102ffd798f56a7bd935c025ebd560b263e088832298efb40604c3834"  # pragma: allowlist secret
            ),
        },
        "mcp_agent": {
            "tool": (
                "d6770455245ea00078227d65d96872f8b544e271944ddeceef8cee3035dd3526"  # pragma: allowlist secret
            ),
        },
        "mcp_brief": {
            "record": (
                "75cca4893ad1c44440539b51175f70a0796a3f2c8c53ade320157423c53b4ac4"  # pragma: allowlist secret
            ),
            "structured": (
                "b33d28ca102ffd798f56a7bd935c025ebd560b263e088832298efb40604c3834"  # pragma: allowlist secret
            ),
            "summary_is_text": True,
            "text": (
                "3a5045419dba4f1fb5b9738c11ecd1c8c25a801eece2b5005268f4675326a575"  # pragma: allowlist secret
            ),
            "tool": (
                "173759d4c9f7e4d82151e78cf60ca450d3b1ace1e6da8cb161cd9cda577b2f7b"  # pragma: allowlist secret
            ),
        },
        "mcp_citing": {
            "record": (
                "e367f885518c62a71cfb16475259ec25fa6c55bea8a8576a265cf0b61c27a6d7"  # pragma: allowlist secret
            ),
            "structured": (
                "80f3ed0d854446ca70dfb24893ded73afca2d7a6fa5f7fb2d13161bca9d21044"  # pragma: allowlist secret
            ),
            "summary_is_text": True,
            "text": (
                "3cf8dd8dade9d38d3359942dfea82db12dd797d3d7b33679ef6d45ab9446209d"  # pragma: allowlist secret
            ),
            "tool": (
                "c6395f92fca98b8d7ffddba207e190c5fcd34fa0709fda64422a7a50ef28010b"  # pragma: allowlist secret
            ),
        },
        "mcp_unset": {
            "record": (
                "a5aaf99ba72d6d6adfc4e6104ca9a916c0ed70bb996fcec83313221039bf9973"  # pragma: allowlist secret
            ),
            "structured": (
                "b33d28ca102ffd798f56a7bd935c025ebd560b263e088832298efb40604c3834"  # pragma: allowlist secret
            ),
            "summary_is_text": True,
            "text": (
                "3a5045419dba4f1fb5b9738c11ecd1c8c25a801eece2b5005268f4675326a575"  # pragma: allowlist secret
            ),
            "tool": (
                "173759d4c9f7e4d82151e78cf60ca450d3b1ace1e6da8cb161cd9cda577b2f7b"  # pragma: allowlist secret
            ),
        },
        "metrics_families": (
            "1afa6cae7bf39718d8704a859e288f954d802d18f344246e710af4eaf8b9615e"  # pragma: allowlist secret
        ),
    },
    "citing_server": {
        "http_citing": {
            "record": (
                "4c619e8ae6c71370373b97feae098c6ed880cfc946c7eaae76c44489bd97fe1e"  # pragma: allowlist secret
            ),
            "response": (
                "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
            ),
            "run_get": (
                "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
            ),
        },
        "http_stream_final": (
            "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
        ),
        "http_unset": {
            "record": (
                "feae716456241c8d6c50d64fae9ee0bba7704ed25bd610d8a26780495ba20fbd"  # pragma: allowlist secret
            ),
            "response": (
                "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
            ),
            "run_get": (
                "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
            ),
        },
        "mcp_agent": {
            "tool": (
                "1cf5fb9816237d866f535b17a79e25e005a586574c3e517168526eb84fc4706c"  # pragma: allowlist secret
            ),
        },
        "mcp_brief": {
            "record": (
                "ca284a597d5e11478fd12b92965952c4e16251e953474eedcdfe17538edd329d"  # pragma: allowlist secret
            ),
            "structured": (
                "1193eb90f68e00bc75ca5166dd3a0df76a3cbb592aebec095f21a9306dc654d8"  # pragma: allowlist secret
            ),
            "summary_is_text": True,
            "text": (
                "bc4ef717f1cc4cd95342b450e16a140a25ab929f8751baae5c2263de7e367e74"  # pragma: allowlist secret
            ),
            "tool": (
                "173759d4c9f7e4d82151e78cf60ca450d3b1ace1e6da8cb161cd9cda577b2f7b"  # pragma: allowlist secret
            ),
        },
        "mcp_citing": {
            "record": (
                "4c619e8ae6c71370373b97feae098c6ed880cfc946c7eaae76c44489bd97fe1e"  # pragma: allowlist secret
            ),
            "structured": (
                "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
            ),
            "summary_is_text": True,
            "text": (
                "e5505a68d0ce31602f8cf7f7eeaa0e16c79028c6d3c1dfb7c32f7c9b44ef3ea1"  # pragma: allowlist secret
            ),
            "tool": (
                "c6395f92fca98b8d7ffddba207e190c5fcd34fa0709fda64422a7a50ef28010b"  # pragma: allowlist secret
            ),
        },
        "mcp_unset": {
            "record": (
                "feae716456241c8d6c50d64fae9ee0bba7704ed25bd610d8a26780495ba20fbd"  # pragma: allowlist secret
            ),
            "structured": (
                "e1e375f34384cdb6e9ab3573e28ed5bcc5b3bd71eb75abbd394fb5274bebde79"  # pragma: allowlist secret
            ),
            "summary_is_text": True,
            "text": (
                "e5505a68d0ce31602f8cf7f7eeaa0e16c79028c6d3c1dfb7c32f7c9b44ef3ea1"  # pragma: allowlist secret
            ),
            "tool": (
                "c6395f92fca98b8d7ffddba207e190c5fcd34fa0709fda64422a7a50ef28010b"  # pragma: allowlist secret
            ),
        },
        "metrics_families": (
            "f708cf7a4f59d795b65ff7f95a663ab3ef90d8c364c27aba84229f6bac647f1a"  # pragma: allowlist secret
        ),
    },
}


@pytest.fixture(scope="module")
def recorded_again(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    with pytest.MonkeyPatch.context() as mp:
        # the brief listing is over the 1,024 characters it has been held to since: compared as it is
        # written (conftest's `as_written`; test_description_length.py has what is listed)
        mp.setattr(mcp_server, "fitted", lambda description: description)
        return wire_goldens(Path(tmp_path_factory.mktemp("evidence-off")))


@pytest.mark.parametrize("server", sorted(WIRE_AT_0892BB08))
def test_every_surface_of_a_server_is_the_byte_for_byte_service_of_the_commit_before(
    server: str, recorded_again: dict[str, Any]
) -> None:
    assert recorded_again[server] == WIRE_AT_0892BB08[server]
