"""Q&D Seek: the paper's Questioner/Drafter loop served as an evidence-gathering service.

The service calls `pinq.loop.run_loop` unchanged and adapts at its seams. It may import `pinq` and
`pinq_adapters`; it never imports `pi_eval`, `pi_run` or `pinq_train` (import-linter contract).

`Settings` and `SettingsError` are loaded on first use, so importing the package needs no
third-party dependency: `pinq_service.entry` can then tell a user who installed without the
`service` extra what to install.
"""

from typing import Any

__version__ = "0.2.0"

__all__ = ["Settings", "SettingsError", "__version__"]


def __getattr__(name: str) -> Any:
    if name in ("Settings", "SettingsError"):
        from pinq_service import settings

        return getattr(settings, name)
    raise AttributeError(f"module 'pinq_service' has no attribute {name!r}")
