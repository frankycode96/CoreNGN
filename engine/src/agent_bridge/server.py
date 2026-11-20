"""agent_bridge/server.py — Re-export shim for the unified CoreNGN Exobrain FastAPI server."""

from __future__ import annotations

from corengn.server.app import (  # noqa: F401
    ALLOWED_HOSTS,
    LOOPBACK_CORS_ORIGINS,
    _apply_intercept,
    _apply_resume,
    _drive_pipeline,
    create_app,
)
from corengn.server.hindsight_adapter import (  # noqa: F401
    CoreNGNServerContext,
    DEFAULT_MENTAL_MODEL,
    MENTAL_MODEL_TO_CATEGORY,
    RECALL_TOKEN_CEILING,
    detect_python_code,
    strip_transient_reasoning,
)

__all__ = [
    "ALLOWED_HOSTS",
    "CoreNGNServerContext",
    "DEFAULT_MENTAL_MODEL",
    "LOOPBACK_CORS_ORIGINS",
    "MENTAL_MODEL_TO_CATEGORY",
    "RECALL_TOKEN_CEILING",
    "create_app",
    "detect_python_code",
    "strip_transient_reasoning",
]
