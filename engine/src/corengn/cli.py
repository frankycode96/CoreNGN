"""CoreNGN unified CLI entry point.

Delegates every command to the canonical :mod:`agent_bridge.cli` implementation,
which provides the full command surface:

    init, run, doctor, tui, inspect, pin, unpin, forget, prune, consolidate,
    explain, memory ..., rlm ..., benchmark, serve

This keeps ``corengn`` (and its aliases ``agentic`` / ``agent-bridge``) as a
single source of truth while preserving 100% backward compatibility for both
import paths and CLI scripts.
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> int:
    """Unified CLI entry point (delegates to :func:`agent_bridge.cli.main`)."""
    from agent_bridge.cli import main as _bridge_main

    return _bridge_main(argv)


if __name__ == "__main__":
    sys.exit(main())
