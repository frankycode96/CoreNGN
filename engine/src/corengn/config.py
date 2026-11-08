"""CoreNGN centralized configuration.

Re-exports the canonical Pydantic settings from :mod:`agent_bridge.config` so
both import paths (``corengn.config`` and ``agent_bridge.config``) resolve to
the same classes, keeping 100% backward compatibility for existing callers.

Default database locations:
    - ``~/.corengn/memory.db`` — CoreNGN Exobrain daemon (Hindsight adapter).
    - ``~/.agent_bridge/memory.db`` — agent_bridge local-first memory engine.
"""

from __future__ import annotations

import os
from pathlib import Path

from agent_bridge.config import (  # noqa: F401
    BridgeConfig,
    ContextBudgetConfig,
    DecisionConfig,
    LLMConfig,
    SQLiteConfig,
    SubWorkerConfig,
)


def default_db_path() -> Path:
    """Return the CoreNGN Exobrain database path (``~/.corengn/memory.db``)."""
    return Path(os.environ.get("CORENGN_DB_PATH", "~/.corengn/memory.db")).expanduser()


def agent_bridge_db_path() -> Path:
    """Return the agent_bridge local memory database path (``~/.agent_bridge/memory.db``)."""
    return Path(os.environ.get("AGENT_BRIDGE_DB_PATH", "~/.agent_bridge/memory.db")).expanduser()
