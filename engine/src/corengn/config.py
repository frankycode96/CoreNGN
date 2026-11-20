"""CoreNGN centralized configuration.

Re-exports the canonical Pydantic settings from :mod:`agent_bridge.config` so
both import paths (``corengn.config`` and ``agent_bridge.config``) resolve to
the same classes, keeping 100% backward compatibility for existing callers.

Default database location:
    - ``~/.corengn/memory.db`` — unified CoreNGN Exobrain & agent_bridge SQLite WAL store.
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
    load_dotenv_file,
)


def default_db_path() -> Path:
    """Return the CoreNGN Exobrain database path (``~/.corengn/memory.db``)."""
    return Path(os.path.expanduser(os.environ.get("CORENGN_DB_PATH", "~/.corengn/memory.db")))


def agent_bridge_db_path() -> Path:
    """Return the agent_bridge local memory database path (defaults to ``~/.corengn/memory.db``)."""
    raw = os.environ.get("CORENGN_DB_PATH") or os.environ.get("AGENT_BRIDGE_DB_PATH") or "~/.corengn/memory.db"
    return Path(os.path.expanduser(raw))


def default_port() -> int:
    """Return the default CoreNGN daemon port (``$CORENGN_PORT`` or ``8766``)."""
    try:
        return int(os.environ.get("CORENGN_PORT", "8766"))
    except ValueError:
        return 8766
