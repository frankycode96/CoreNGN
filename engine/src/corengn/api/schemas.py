"""corengn/api/schemas.py — Pydantic v2 request/response models for the CoreNGN API.

Covers the Hindsight REST protocol endpoints (`/recall`, `/retain`, `/health`,
`/telemetry/stream`), FSM node definitions, System-1 result envelopes
(`ScoreResult`, `NoulResult`, `ChoiceResult`) and RRF (Reciprocal Rank Fusion)
score breakdowns.
"""

from __future__ import annotations

import enum
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class HealthStatus(str, enum.Enum):
    OK = "ok"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


class RetainPolicy(str, enum.Enum):
    PERSISTENT = "persistent"
    SESSION = "session"
    EPHEMERAL = "ephemeral"


# ---------------------------------------------------------------------------
# FSM nodes
# ---------------------------------------------------------------------------


class FsmNodeId(BaseModel):
    """Unique identifier for a node within an FSM graph."""

    machine: str = Field(..., description="Name of the finite-state machine.")
    state: str = Field(..., description="State name within the machine.")
    revision: int = Field(default=0, ge=0, description="Schema revision of this node definition.")

    @property
    def qualified(self) -> str:
        return f"{self.machine}:{self.state}"


class FsmTransition(BaseModel):
    """A single outgoing transition from an FSM state."""

    event: str = Field(..., min_length=1, description="Event name that triggers the transition.")
    target_state: str = Field(..., min_length=1, description="State reached on this transition.")
    guard: str | None = Field(None, description="Optional guard expression evaluated before firing.")


class FsmNode(BaseModel):
    """Definition of a single FSM state node (machine + state pair)."""

    machine: str = Field(..., min_length=1)
    state: str = Field(..., min_length=1)
    revision: int = Field(default=0, ge=0)
    is_initial: bool = Field(default=False, description="True if this node is the entry state.")
    transitions: list[FsmTransition] = Field(default_factory=list)

    @property
    def qualified(self) -> str:
        return f"{self.machine}:{self.state}"


# ---------------------------------------------------------------------------
# Hindsight Recall (/recall)
# ---------------------------------------------------------------------------


class HindsightRecallRequest(BaseModel):
    """Request to recall historical FSM state snapshots."""

    fsm_node_id: FsmNodeId = Field(..., description="Target node to recall from.")
    since: datetime | None = Field(None, description="Lower-bound timestamp (inclusive).")
    until: datetime | None = Field(None, description="Upper-bound timestamp (exclusive).")
    limit: int = Field(default=100, ge=1, le=5000, description="Maximum number of snapshots to return.")
    include_transitions: bool = Field(default=True, description="Whether to include transition metadata.")


class HindsightSnapshot(BaseModel):
    """A single recalled state snapshot."""

    timestamp: datetime
    fsm_node_id: FsmNodeId
    context: dict[str, Any] = Field(default_factory=dict)
    transition_source: str | None = Field(None, description="State that triggered the entry.")
    transition_event: str | None = Field(None, description="Event name that caused the transition.")


class HindsightRecallResponse(BaseModel):
    """Response containing recalled snapshots."""

    fsm_node_id: FsmNodeId
    count: int
    snapshots: list[HindsightSnapshot]
    truncated: bool = Field(default=False, description="True if results were cut by limit.")


# ---------------------------------------------------------------------------
# Retain (/retain)
# ---------------------------------------------------------------------------


class RetainRequest(BaseModel):
    """Request to retain (persist) a set of FSM state artifacts."""

    fsm_node_id: FsmNodeId
    policy: RetainPolicy = Field(default=RetainPolicy.SESSION)
    ttl_seconds: int | None = Field(None, ge=1, description="Optional TTL override in seconds.")
    payload: dict[str, Any] = Field(default_factory=dict, description="Arbitrary data to retain alongside the state.")


class RetainResponse(BaseModel):
    """Acknowledgement of a retain operation."""

    fsm_node_id: FsmNodeId
    policy: RetainPolicy
    expires_at: datetime | None = None
    retained_at: datetime


# ---------------------------------------------------------------------------
# Health (/health)
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Service health probe response."""

    status: HealthStatus
    version: str
    uptime_seconds: float = Field(ge=0)
    fsm_machines_loaded: int = Field(default=0, ge=0)
    active_sessions: int = Field(default=0, ge=0)
    checked_at: datetime
    wal_status: str | None = Field(None, description="SQLite journal mode (WAL) verification.")
    vram_bytes_used: int = Field(default=0, ge=0, description="Zero-VRAM invariant: always 0 on this daemon.")


# ---------------------------------------------------------------------------
# Telemetry (/telemetry/stream)
# ---------------------------------------------------------------------------


class TelemetryMetrics(BaseModel):
    """Periodic telemetry snapshot."""

    timestamp: datetime
    cpu_percent: float = Field(ge=0, le=100)
    memory_bytes: int = Field(ge=0)
    fsm_transitions_per_sec: float = Field(default=0.0, ge=0)
    recall_latency_ms_p50: float = Field(default=0.0, ge=0)
    recall_latency_ms_p99: float = Field(default=0.0, ge=0)
    active_sessions: int = Field(default=0, ge=0)
    error_rate: float = Field(default=0.0, ge=0, le=1.0)


class TelemetryStreamFrame(BaseModel):
    """One frame of the `/telemetry/stream` SSE stream."""

    seq: int = Field(ge=0, description="Monotonically increasing sequence number.")
    metrics: TelemetryMetrics


class TelemetryResponse(BaseModel):
    """Wrapper for a batch of telemetry samples (polling variant)."""

    window_seconds: int = Field(ge=1)
    samples: list[TelemetryMetrics]


# ---------------------------------------------------------------------------
# ScoreResult (System-1)
# ---------------------------------------------------------------------------


class ScoreBreakdown(BaseModel):
    """Individual component contributing to an overall score."""

    name: str
    weight: float = Field(default=1.0, ge=0)
    value: float


class RrfSourceRank(BaseModel):
    """Per-source rank contribution in a Reciprocal Rank Fusion (RRF) aggregation.

    Each ranked source contributes ``1 / (k + rank)`` to the fused score;
    ranks are 1-based. Sources absent from the ranking list contribute 0.
    """

    source: str = Field(..., min_length=1, description="Ranked-source identifier (e.g. 'fts', 'vec').")
    rank: int = Field(default=0, ge=0, description="1-based rank; 0 means the candidate was not ranked by this source.")

    def contribution(self, k: int) -> float:
        """RRF contribution of this source at smoothing constant ``k``."""
        if self.rank <= 0:
            return 0.0
        return 1.0 / (k + self.rank)


class RrfScoreBreakdown(BaseModel):
    """Full Reciprocal Rank Fusion score breakdown for one candidate.

    The fused score is ``sum(contribution_i)`` over all ranked sources, with
    the standard smoothing constant ``k = 60`` (Cormack et al., 2009).
    """

    k: int = Field(default=60, ge=1, description="RRF smoothing constant.")
    ranks: list[RrfSourceRank] = Field(default_factory=list)

    @property
    def fused_score(self) -> float:
        return sum(r.contribution(self.k) for r in self.ranks)


class ScoreResult(BaseModel):
    """Outcome of a scoring evaluation against an FSM node or policy."""

    fsm_node_id: FsmNodeId
    total_score: float = Field(ge=0, le=1)
    confidence: float = Field(default=0.0, ge=0, le=1)
    breakdown: list[ScoreBreakdown] = Field(default_factory=list)
    rrf: RrfScoreBreakdown | None = Field(None, description="Optional RRF fusion detail for multi-source recall.")
    evaluated_at: datetime


# ---------------------------------------------------------------------------
# NoulResult (System-1)
# ---------------------------------------------------------------------------


class NoulResult(BaseModel):
    """Result of a NOUL (Natural Output Understanding Layer) interpretation pass."""

    fsm_node_id: FsmNodeId
    interpreted_text: str = Field(default="")
    extracted_entities: list[str] = Field(default_factory=list)
    intent_label: str | None = None
    confidence: float = Field(default=0.0, ge=0, le=1)
    raw_output: dict[str, Any] = Field(default_factory=dict)
    processed_at: datetime


# ---------------------------------------------------------------------------
# ChoiceResult (System-1)
# ---------------------------------------------------------------------------


class ChoiceOption(BaseModel):
    """A single selectable option in a choice resolution."""

    label: str
    fsm_node_id: FsmNodeId
    score: float = Field(default=0.0, ge=0, le=1)


class ChoiceResult(BaseModel):
    """Outcome of a multi-option choice resolution step."""

    prompt: str = Field(default="")
    selected: ChoiceOption | None = None
    alternatives: list[ChoiceOption] = Field(default_factory=list)
    total_candidates: int = Field(default=0, ge=0)
    resolved_at: datetime


# ---------------------------------------------------------------------------
# Generic envelope (optional wrapper for API responses)
# ---------------------------------------------------------------------------


class ApiResponse(BaseModel):
    """Generic API response envelope."""

    success: bool = True
    error: str | None = None
    data: Any | None = None


# ---------------------------------------------------------------------------
# Hindsight & Exobrain schemas (Phase A)
# ---------------------------------------------------------------------------


class MentalModelType(str, enum.Enum):
    """Mental-model taxonomy used to synthesize recall context."""

    USER_PREFERENCES = "user-preferences"
    PROJECT_CONVENTIONS = "project-conventions"
    PROJECT_DECISIONS = "project-decisions"


class ConversationTurn(BaseModel):
    """A single conversation turn ingested via ``POST /retain``."""

    role: str = Field(..., min_length=1)
    content: str = ""
    timestamp: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryRetainRequest(BaseModel):
    """agent conversation-turn / FSM-artifact ingestion request.

    Supports both conversation-turn ingestion (``turns``, ``query``, ``task``, ``artifact``,
    ``mental_model``, ...) and the legacy CoreNGN retain contract (``fsm_node_id``,
    ``policy``, ``ttl_seconds``, ``payload``).
    """

    turns: list[ConversationTurn] = Field(default_factory=list)
    query: str | None = None
    task: str | None = None
    artifact: str | None = None
    mental_model: MentalModelType | None = None
    category: str | None = None
    key: str | None = None
    value: Any | None = None
    repo_identifier: str | None = None
    git_branch: str | None = None
    auto_retain: bool = Field(default=True, description="Run System-1 gating before persistence.")
    validate_code: bool = Field(
        default=False,
        description="Explicitly validate payload through the 5-layer AST sandbox and reject if unsafe.",
    )
    pinned: bool = False
    tags: list[str] = Field(default_factory=list)
    # Backward-compatible legacy CoreNGN retain fields.
    fsm_node_id: FsmNodeId | None = None
    policy: RetainPolicy = Field(default=RetainPolicy.PERSISTENT)
    ttl_seconds: int | None = Field(default=None, ge=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class MemoryRetainResponse(BaseModel):
    """Acknowledgement of a retain operation with System-1 verdict detail."""

    retained: bool
    reason: (
        Literal[
            "sandbox_violation",
            "incomplete_fact",
            "empty_payload_after_strip",
            "system1_discard",
            "transient_ephemeral_filtered",
            "empty_payload",
            "sensitive_data_rejected",
            "sensitive_key_ambiguous",
        ]
        | None
    ) = None
    mental_model: MentalModelType
    tier: str = Field(description="Target storage tier ('declarative' | 'episodic').")
    record_id: int
    repo_identifier: str
    git_branch: str
    stripped_reasoning_chars: int = 0
    system1_verdict: dict[str, Any] = Field(default_factory=dict)
    retained_at: datetime
    categories: list[str] | None = Field(default=None, description="Sensitive pattern names on rejection.")
    fsm_node_id: FsmNodeId | None = None
    policy: RetainPolicy = Field(default=RetainPolicy.PERSISTENT)
    expires_at: datetime | None = None


class RecalledItem(BaseModel):
    """A single recalled memory record mapped onto the mental-model taxonomy."""

    id: int
    tier: str = Field(description="'declarative' or 'episodic'.")
    mental_model: MentalModelType
    repo_identifier: str
    git_branch: str
    key_or_task: str
    content: str
    pinned: bool = False
    score: float = 0.0
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    recency_decay: float = Field(default=1.0, ge=0.0, le=1.0)
    token_estimate: int = Field(default=0, ge=0)


class RecallResponse(BaseModel):
    """Hindsight-compatible recall response with a strict < 300 token ceiling."""

    query: str
    repo_identifier: str
    git_branch: str
    visible_branches: list[str] = Field(default_factory=list)
    context_payload: str = ""
    estimated_tokens: int = Field(lt=300, description="Strictly < 300 tokens (ceiling enforced).")
    max_token_ceiling: int = Field(default=299, ge=1, le=299)
    mental_models: dict[str, list[RecalledItem]] = Field(default_factory=dict)
    items: list[RecalledItem] = Field(default_factory=list)
    code_context: list[dict[str, Any]] = Field(default_factory=list)
    truncated: bool = False
    latency_ms: float = 0.0


class ModelInfo(BaseModel):
    """Descriptor for one mental model or System-1/System-2 runtime component."""

    name: str
    description: str = ""
    kind: Literal["mental-model", "system-1-runtime", "system-2-runtime"] = "mental-model"
    config: dict[str, Any] = Field(default_factory=dict)


class ModelsResponse(BaseModel):
    """``GET /models`` payload: mental models + active runtime configuration."""

    mental_models: list[ModelInfo] = Field(default_factory=list)
    system1_runtime: dict[str, Any] = Field(default_factory=dict)
    system2_runtime: dict[str, Any] = Field(default_factory=dict)


class TracerEvent(BaseModel):
    """One frame of the real-time tracer event bus (WebSocket / SSE)."""

    event_id: str
    seq: int = Field(ge=0)
    timestamp: datetime
    event_type: Literal[
        "node_transition",
        "gatekeeper_verdict",
        "memory_transaction",
        "subworker_round",
        "intercept_paused",
        "time_travel_resumed",
        "graph_index",
        "heartbeat",
    ]
    thread_id: str
    node_name: str | None = None
    status: str = "ok"
    payload: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Time-Travel / Pipeline & Curation request schemas (Phase A daemon endpoints)
# ---------------------------------------------------------------------------


class TimeTravelInterceptRequest(BaseModel):
    """Pause an in-flight pipeline thread at its current node for inspection."""

    thread_id: str = Field(..., min_length=1)
    reason: str | None = None


class TimeTravelResumeRequest(BaseModel):
    """Resume a previously intercepted pipeline thread from the paused node."""

    thread_id: str = Field(..., min_length=1)
    action: Literal["resume", "abort"] = "resume"


class PipelineRunRequest(BaseModel):
    """Execute one full 4-node LangGraph macro-FSM pass (``/pipeline/run``)."""

    task: str = Field(..., min_length=1)
    thread_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    declarative_updates: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PipelineRunResponse(BaseModel):
    """Outcome of a ``/pipeline/run`` execution with the full audit trail."""

    thread_id: str
    status: str
    context_tokens: int = 0
    gatekeeper_passed: bool = False
    gatekeeper_score: float = 0.0
    consolidated_episode_id: int | None = None
    final_artifact: str | None = None
    audit_trail: list[dict[str, Any]] = Field(default_factory=list)


class MemoryPinRequest(BaseModel):
    """Pin (or unpin) a declarative fact as immutable."""

    category: str = Field(..., min_length=1)
    key: str = Field(..., min_length=1)
    pinned: bool = True
    git_branch: str | None = None


class MemoryForgetRequest(BaseModel):
    """Atomically purge a declarative fact or episodic artifact."""

    target: str = Field(..., min_length=1, description="'fact:<id>', 'ep:<id>', '<id>', or 'category:key'.")
    force: bool = False


class MemoryPruneRequest(BaseModel):
    """Batch garbage-collect outdated / low-salience memories."""

    older_than_days: int = Field(default=30, ge=0)
    min_salience_score: float = Field(default=0.5, ge=0.0, le=1.0)
    dry_run: bool = False


class BranchMergeRequest(BaseModel):
    """Promote speculative feature-branch memories into the target branch.

    Used by ``POST /memory/branch/merge`` to merge validated facts and episodes
    from a feature branch into trunk (default: ``main``), respecting pinned rules.
    """

    source_branch: str = Field(..., min_length=1, description="Feature branch holding speculative memories.")
    target_branch: str = Field(default="main", min_length=1, description="Target branch (trunk) for promotion.")
    repo_identifier: str | None = Field(
        None,
        description="Repository scope; defaults to the daemon's active repository.",
    )
