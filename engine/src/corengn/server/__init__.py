"""corengn.server — CoreNGN Exobrain daemon (Hindsight adapter + SSE bus).

The canonical home for the HTTP surface of the CoreNGN local-first memory engine:

* :mod:`corengn.server.hindsight_adapter` — the Hindsight protocol bridge translating
  agent turns/queries to/from ``declarative_facts`` and ``episodic_artifacts`` with a
  strict < 300 token recall ceiling, Mental Model mapping, and Git branch isolation.
* :mod:`corengn.server.sse_bus` — the real-time tracer event bus (ring-buffer replay)
  plus shared SSE transport helpers.
* :mod:`corengn.server.app` — the FastAPI application factory wiring every route to the
  adapter and bus above.

``corengn.api.server`` re-exports this package for backward compatibility, so existing
callers (tests, CLI, dashboards) keep working unchanged.
"""

from corengn.server.app import create_app
from corengn.server.hindsight_adapter import CoreNGNServerContext
from corengn.server.sse_bus import TracerEventBus

__all__ = [
    "create_app",
    "CoreNGNServerContext",
    "TracerEventBus",
]
