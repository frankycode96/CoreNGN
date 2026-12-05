"""Domain dataclasses for the ngn-graph knowledge graph store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Confidence = Literal["EXTRACTED", "INFERRED", "AMBIGUOUS"]

VALID_CONFIDENCES: frozenset[str] = frozenset({"EXTRACTED", "INFERRED", "AMBIGUOUS"})


@dataclass(frozen=True)
class Node:
    """Typed entity stored in ``kg_nodes`` within a logical graph scope."""

    node_id: str
    label: str
    kind: str
    source_key: str | None = None
    location: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize node fields into a JSON-compatible dictionary."""
        return {
            "node_id": self.node_id,
            "label": self.label,
            "kind": self.kind,
            "source_key": self.source_key,
            "location": self.location,
            "attrs": dict(self.attrs),
        }


@dataclass(frozen=True)
class Edge:
    """Directed relationship stored in ``kg_edges`` between two node IDs."""

    src: str
    dst: str
    relation: str
    confidence: Confidence = "EXTRACTED"
    weight: float = 1.0
    source_key: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.confidence not in VALID_CONFIDENCES:
            raise ValueError(
                f"Invalid edge confidence {self.confidence!r}; expected one of {sorted(VALID_CONFIDENCES)}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize edge fields into a JSON-compatible dictionary."""
        return {
            "src": self.src,
            "dst": self.dst,
            "relation": self.relation,
            "confidence": self.confidence,
            "weight": float(self.weight),
            "source_key": self.source_key,
            "attrs": dict(self.attrs),
        }


@dataclass(frozen=True)
class IndexReport:
    """Summary metrics produced after incremental indexing of a repository scope."""

    scope: str
    root: str
    total_files: int
    changed: int
    removed: int
    unchanged: int
    nodes_count: int
    edges_count: int
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize indexing metrics into a JSON-compatible dictionary."""
        return {
            "scope": self.scope,
            "root": self.root,
            "total_files": int(self.total_files),
            "changed": int(self.changed),
            "removed": int(self.removed),
            "unchanged": int(self.unchanged),
            "nodes_count": int(self.nodes_count),
            "edges_count": int(self.edges_count),
            "elapsed_ms": round(float(self.elapsed_ms), 2),
        }
