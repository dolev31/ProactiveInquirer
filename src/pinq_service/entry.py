"""The `pinq-seek` console script: the CLI, or what to install when a dependency is missing.

`pip install .` installs the project with no dependencies (pinq itself is stdlib-only); the
service needs the `service` extra. Without it the CLI's first third-party import fails, and
this says so instead of a traceback (exit 2, like every CLI refusal).
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

FIRST_PARTY = ("pinq", "pinq_adapters", "pinq_service")


def main(argv: Sequence[str] | None = None) -> int:
    try:
        from pinq_service.cli import main as cli_main
    except ModuleNotFoundError as e:
        top = (e.name or "").split(".")[0]
        if not top or top in FIRST_PARTY:
            raise
        print(
            f"pinq-seek: the Python package {top!r} is not installed. Install the service in an "
            "environment of its own, from a checkout: sh deploy/install.sh .venv-seek . "
            "(docs/SEEK_QUICKSTART.md). For development: pip install '.[service]'",
            file=sys.stderr,
        )
        return 2
    return cli_main(argv)


if __name__ == "__main__":
    sys.exit(main())
