"""The tool listings a /mcp connection can name, enumerated once (SEEK context guidance).

`combos()` is every (server, format, rule, listing, also_needed mode, linked mode) the
`context=user` tests walk. `_context_golden.GOLDEN` holds the sha256 of each one's tool
definition as the code before the `context=` option existed built it; the
generator that wrote it imports this module and nothing else of the tests.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pinq_service.settings import Settings

# The servers: the default (a prompted gateway Questioner, citing) walks the whole option
# matrix; the others (a brief server's own format, its best rule, a trained Questioner) walk
# format, rule and listing, which is all a server changes in a listing.
SERVERS: dict[str, dict[str, Any]] = {
    "citing": {},
    "brief": {"answerer_mode": "brief"},
    "brief_best": {"answerer_mode": "brief", "brief_answer_rule": "best"},
    "trained": {"questioner_model": "q", "self_hosted_models": ("q",)},
}
FORMATS: tuple[str | None, ...] = (None, "citing", "brief", "evidence")
RULES: tuple[str | None, ...] = (None, "strict", "best")
LISTINGS: tuple[str | None, ...] = (None, "agent")
ANTICIPATE: tuple[str | None, ...] = (None, "off", "on", "control")
LINKED: tuple[str | None, ...] = (None, "off", "on")

Combo = tuple[str, str | None, str | None, str | None, str | None, str | None]


def settings(server: str) -> Settings:
    return Settings(**SERVERS[server])


def _valid(s: Settings, fmt: str | None, rule: str | None) -> bool:
    # a brief answer rule needs a brief connection; the evidence format takes none
    return rule is None or (fmt or s.answerer_mode) == "brief"


def combos() -> list[Combo]:
    out: list[Combo] = []
    for server in SERVERS:
        s = settings(server)
        full = server == "citing"
        for fmt in FORMATS:
            for rule in RULES:
                if not _valid(s, fmt, rule):
                    continue
                for listing in LISTINGS:
                    for anticipate in ANTICIPATE if full else (None,):
                        for linked in LINKED if full else (None,):
                            if fmt == "evidence" and anticipate in ("on", "control"):
                                continue  # refused: the evidence format has no also_needed
                            out.append((server, fmt, rule, listing, anticipate, linked))
    return out


def key(c: Combo) -> str:
    return "|".join(str(x) for x in c)


def canon(o: Any) -> str:
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def sha(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def tool_sha(t: Any) -> str:
    return sha(canon(t.model_dump(mode="json", exclude_none=True)))
