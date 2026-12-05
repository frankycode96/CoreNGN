"""Neutral SQLite + FTS5 knowledge graph store and recursive-CTE query helpers."""

from .context import context_pack
from .models import Confidence, Edge, IndexReport, Node
from .query import (
    DEFAULT_IMPACT_RELATIONS,
    get_node,
    hubs,
    impact,
    neighbors,
    search,
    shortest_path,
)
from .store import (
    drop_scope,
    ensure_schema,
    remove_source,
    replace_source,
    scope_counts,
    stale_sources,
)

__all__ = [
    "Confidence",
    "DEFAULT_IMPACT_RELATIONS",
    "Edge",
    "IndexReport",
    "Node",
    "context_pack",
    "drop_scope",
    "ensure_schema",
    "get_node",
    "hubs",
    "impact",
    "neighbors",
    "remove_source",
    "replace_source",
    "scope_counts",
    "search",
    "shortest_path",
    "stale_sources",
]
__version__ = "0.1.0"
