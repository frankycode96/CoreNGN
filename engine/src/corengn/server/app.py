"""corengn/server/app.py — FastAPI application lifecycle & route registration.

Builds the CoreNGN Exobrain daemon app bound to one local WAL database and wires up
every HTTP / WebSocket / SSE route, delegating memory work to
:mod:`corengn.server.hindsight_adapter` (the Hindsight protocol bridge) and live event
fan-out to :class:`~corengn.server.sse_bus.TracerEventBus`.

Routes registered here:

* ``GET/POST /recall`` + ``POST /retain`` — Hindsight recall (< 300 token ceiling) &
  System-1 gated retention.
* ``GET /health`` + ``GET /models`` — zero-VRAM health probe & OMP model registry.
* ``/ws/tracer`` (WebSocket), ``/ws/tracer/sse`` + ``/telemetry/stream`` (SSE) — the
  real-time tracer bus with ring-buffer replay and client commands.
* ``/pipeline/run|intercept|resume`` — time-travel capable macro-FSM execution.
* ``/memory/facts|episodes|pin|forget|prune|explain|branches|branch/merge`` — Phase C/D
  curation & Git branch-scoping endpoints for the Avalonia UI bindings.

CORS is enabled so a browser-based dashboard (or a remote OMP client over Tailscale)
can reach the daemon directly. All persistence flows through the local SQLite WAL
engine; zero VRAM by construction.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from corengn import __version__ as CORENGN_VERSION
from corengn.api.schemas import (
    BranchMergeRequest,
    HealthResponse,
    HealthStatus,
    MemoryForgetRequest,
    MemoryPinRequest,
    MemoryPruneRequest,
    OmpMentalModelType,
    OmpModelsResponse,
    OmpRecallResponse,
    OmpRetainRequest,
    OmpRetainResponse,
    PipelineRunRequest,
    PipelineRunResponse,
    TimeTravelInterceptRequest,
    TimeTravelResumeRequest,
)
from corengn.server.hindsight_adapter import (
    CoreNGNServerContext,
    MENTAL_MODEL_TO_CATEGORY,
    RECALL_TOKEN_CEILING,
)
from corengn.server.hindsight_native import (
    ensure_hindsight_tables,
    router as hindsight_native_router,
)
from corengn.server.sse_bus import (
    client_disconnected,
    serialize_tracer_event,
    sse_headers,
)
from corengn.storage.engine import SCHEMA_VERSION

from agent_bridge.memory.declarative import PinnedMemoryError
from agent_bridge.orchestrator.graph import HybridAgentBridgeRunner


# ---------------------------------------------------------------------------
# Time-travel intercept/resume (shared by the WS command loop & /pipeline routes)
# ---------------------------------------------------------------------------


def _apply_intercept(ctx: CoreNGNServerContext, thread_id: str, cmd: dict[str, Any], session: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Pause an in-flight pipeline thread (time-travel intercept)."""
    if session is None or not session.get("active"):
        return {"ok": False, "error": f"no active pipeline for thread {thread_id!r}"}
    session["paused"] = True
    ctx.bus.publish_sync(
        event_type="intercept_paused",
        thread_id=thread_id,
        node_name=session.get("current_node"),
        status="paused",
        payload={"reason": cmd.get("reason")},
    )
    return {
        "ok": True,
        "action": "intercept",
        "thread_id": thread_id,
        "node": session.get("current_node"),
    }


def _apply_resume(ctx: CoreNGNServerContext, thread_id: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Resume (or abort) a previously intercepted pipeline thread."""
    action = str(cmd.get("action") or "resume").lower()
    session = ctx.active_sessions.get(thread_id)
    if session is None or not session.get("active"):
        return {"ok": False, "error": f"no active pipeline for thread {thread_id!r}"}
    if action == "abort":
        session["aborted"] = True
        ctx.bus.publish_sync(
            event_type="time_travel_resumed",
            thread_id=thread_id,
            status="aborted",
            payload={"action": "abort"},
        )
    else:
        session["paused"] = False
        ctx.bus.publish_sync(
            event_type="time_travel_resumed",
            thread_id=thread_id,
            node_name=session.get("current_node"),
            status="resumed",
            payload={"action": action},
        )
    return {"ok": True, "action": action, "thread_id": thread_id}


# ---------------------------------------------------------------------------
# Pipeline driver: sequential 4-node macro-FSM with live tracer emissions
# ---------------------------------------------------------------------------


def _drive_pipeline(
    ctx: CoreNGNServerContext,
    task: str,
    thread_id: str,
    tags: list[str],
    declarative_updates: dict[str, Any],
) -> dict[str, Any]:
    """Drive the 4-node macro-FSM sequentially with live tracer emissions.

    Runs in a worker thread so that ``/pipeline/intercept`` and ``/pipeline/resume``
    can pause it between nodes (time-travel). Emits ``node_transition``,
    ``gatekeeper_verdict``, and ``subworker_round`` events on the TracerEventBus as
    each stage executes. Returns the final BridgeGraphState dict.
    """
    runner = HybridAgentBridgeRunner(config=ctx.config, engine=ctx.engine)
    state: dict[str, Any] = {
        "task": task,
        "thread_id": thread_id,
        "declarative_updates": declarative_updates or {},
        "tags": tags or ["validated"],
        "retry_count": 0,
        "status": "initialized",
        "audit_trail": [],
    }

    def _session() -> Optional[dict[str, Any]]:
        return ctx.active_sessions.get(thread_id)

    def _wait_for_resume(node_name: str) -> bool:
        """Block until the session is unpaused or aborted; False means abort."""
        deadline = time.monotonic() + 60.0
        while True:
            s = _session()
            if s is None or not s.get("active"):
                return True
            if s.get("aborted"):
                return False
            if not s.get("paused"):
                return True
            if time.monotonic() > deadline:  # safety timeout, never block forever
                break
            time.sleep(0.1)
        return True

    nodes = [
        ("Context_Loader", runner.context_loader_node),
        ("SubWorker_Node", runner.subworker_node),
        ("System1_Gatekeeper", runner.system1_gatekeeper_node),
        ("Episodic_Consolidator", runner.episodic_consolidator_node),
    ]

    for node_name, fn in nodes:
        s = _session()
        if s and (s.get("aborted") or not s.get("active")):
            state["status"] = "aborted"
            break
        if not _wait_for_resume(node_name):
            state["status"] = "aborted"
            break
        s = _session()
        if s is not None:
            s["current_node"] = node_name
        ctx.bus.publish_sync(
            event_type="node_transition",
            thread_id=thread_id,
            node_name=node_name,
            status="entered",
            payload={"task": task[:200]},
        )
        try:
            updates = fn(state) or {}
        except Exception as exc:  # noqa: BLE001 - surface FSM failures to the bus
            ctx.bus.publish_sync(
                event_type="node_transition",
                thread_id=thread_id,
                node_name=node_name,
                status="error",
                payload={"error": str(exc)},
            )
            state["status"] = "aborted"
            break
        for key, value in updates.items():
            if key == "audit_trail":
                existing = list(state.get("audit_trail") or [])
                entries = value if isinstance(value, list) else [value]
                state["audit_trail"] = [*existing, *entries]
            else:
                state[key] = value
        ctx.bus.publish_sync(
            event_type="node_transition",
            thread_id=thread_id,
            node_name=node_name,
            status="completed",
            payload={k: v for k, v in updates.items() if k != "audit_trail"},
        )
        # Extra semantic events after specific nodes
        if node_name == "SubWorker_Node":
            ctx.bus.publish_sync(
                event_type="subworker_round",
                thread_id=thread_id,
                node_name=node_name,
                status="ok",
                payload={
                    "rounds_used": int(updates.get("subworker_rounds_used", 0)),
                    "converged_noul": float(updates.get("subworker_converged_noul", 0.0)),
                },
            )
        if node_name == "System1_Gatekeeper":
            ctx.bus.publish_sync(
                event_type="gatekeeper_verdict",
                thread_id=thread_id,
                node_name=node_name,
                status="ok" if updates.get("gatekeeper_passed") else "rejected",
                payload={
                    "passed": bool(updates.get("gatekeeper_passed")),
                    "score": float(updates.get("gatekeeper_score", 0.0)),
                    "noul": float(updates.get("gatekeeper_noul", 0.0)),
                    "action": updates.get("gatekeeper_action"),
                },
            )
        if state.get("status") == "aborted" and node_name != "Episodic_Consolidator":
            break

    return dict(state)


# ---------------------------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------------------------


def create_app(db_path: Path | str | None = None, repo_root: Path | str | None = None) -> FastAPI:
    """Build the CoreNGN Exobrain daemon app bound to one local WAL database.

    Parameters
    ----------
    db_path:
        SQLite WAL path; defaults to ``$CORENGN_DB_PATH`` or ``~/.corengn/memory.db``.
        Asserted local (never NFS/SMB/CIFS) via :func:`assert_local_storage`.
    repo_root:
        Workspace root for Repo Truth + Git branch scoping; defaults to cwd.
    """
    ctx = CoreNGNServerContext(db_path=db_path, repo_root=repo_root)
    ensure_hindsight_tables(ctx.engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        ctx.close()

    app = FastAPI(
        title="CoreNGN Exobrain Daemon",
        version=CORENGN_VERSION,
        description=(
            "Hindsight-compatible REST adapter with real-time tracer telemetry. "
            "Zero-VRAM: CPU embeddings + SQLite WAL only."
        ),
        lifespan=lifespan,
    )
    app.state.corengn = ctx

    # CORS: allow browser dashboards / remote OMP clients (e.g. over Tailscale).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(hindsight_native_router)

    # ------------------------------------------------------------------
    # Health & models
    # ------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        """Zero-VRAM health probe with WAL verification."""
        stats = ctx.engine.inspect_stats()
        return HealthResponse(
            status=HealthStatus.OK,
            version=CORENGN_VERSION,
            uptime_seconds=round(ctx.uptime_seconds, 3),
            fsm_machines_loaded=0,
            active_sessions=len(ctx.active_sessions),
            checked_at=datetime.now(timezone.utc),
            wal_status=str(stats.get("journal_mode", "WAL")),
            vram_bytes_used=0,
        )

    @app.get("/models", response_model=OmpModelsResponse)
    async def get_models() -> OmpModelsResponse:
        """OMP Mental Model registry + active System-1/System-2 runtime configuration."""
        return OmpModelsResponse(
            mental_models=[
                {
                    "name": mm.value,
                    "description": (
                        "Stylistic preferences of the user (PREFERENCE facts)."
                        if mm is OmpMentalModelType.USER_PREFERENCES
                        else (
                            "Immutable project conventions and constraints (RULE facts)."
                            if mm is OmpMentalModelType.PROJECT_CONVENTIONS
                            else "Recorded architectural decisions and experiences."
                        )
                    ),
                    "kind": "mental-model",
                    "config": {
                        "category": MENTAL_MODEL_TO_CATEGORY[mm][0],
                        "memory_type": MENTAL_MODEL_TO_CATEGORY[mm][1],
                    },
                }
                for mm in OmpMentalModelType
            ],
            system1_runtime={
                "backend": ctx.config.decision.backend,
                "vector_dim": int(ctx.config.sqlite.vector_dim),
                "gatekeeper_min_score": float(ctx.config.decision.gatekeeper_min_score),
                "stopping_min_noul": float(ctx.config.decision.stopping_min_noul),
            },
            system2_runtime={
                "base_url": str(ctx.config.llm.base_url),
                "model": str(ctx.config.llm.model),
                "temperature": float(ctx.config.llm.temperature),
            },
        )

    # ------------------------------------------------------------------
    # Hindsight recall (GET + POST) & retain (POST)
    # ------------------------------------------------------------------

    @app.get("/recall", response_model=OmpRecallResponse)
    async def hindsight_recall(
        query: Optional[str] = None,
        q: Optional[str] = None,
        repo_identifier: Optional[str] = None,
        git_branch: Optional[str] = None,
        mental_model: Optional[str] = None,
        max_tokens: int = RECALL_TOKEN_CEILING,
        limit: int = 10,
    ) -> OmpRecallResponse:
        """Hindsight-compatible recall (query parameters) with < 300 token ceiling."""
        effective_query = query or q or ""
        if not effective_query.strip():
            return JSONResponse(
                status_code=422,
                content={"detail": "Query parameter 'query' (or 'q') is required."},
            )
        ceiling = min(int(max_tokens), RECALL_TOKEN_CEILING)
        if int(limit) < 1:
            limit = 10
        return ctx.recall(
            query=effective_query,
            repo_identifier=repo_identifier,
            git_branch=git_branch,
            mental_model_filter=mental_model,
            max_tokens=ceiling,
            limit=int(limit),
        )

    @app.post("/recall", response_model=OmpRecallResponse)
    async def hindsight_recall_post(request: Request) -> OmpRecallResponse:
        """POST variant of recall (JSON body or query parameters)."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        params = {k: v for k, v in request.query_params.items()}
        merged = {**params, **body}
        effective_query = str(merged.get("query") or merged.get("q") or "").strip()
        if not effective_query:
            return JSONResponse(
                status_code=422,
                content={"detail": "Field 'query' (or 'q') is required."},
            )
        max_tokens = int(merged.get("max_tokens", RECALL_TOKEN_CEILING))
        limit = int(merged.get("limit", 10))
        return ctx.recall(
            query=effective_query,
            repo_identifier=merged.get("repo_identifier"),
            git_branch=merged.get("git_branch"),
            mental_model_filter=merged.get("mental_model"),
            max_tokens=min(max_tokens, RECALL_TOKEN_CEILING),
            limit=max(1, limit),
        )

    @app.post("/retain", response_model=OmpRetainResponse)
    async def hindsight_retain(request: OmpRetainRequest) -> OmpRetainResponse | JSONResponse:
        """Ingest conversation turns / FSM artifacts with System-1 gating.

        Returns HTTP 409 Conflict when an unforced retain attempts to overwrite a
        pinned (immutable) rule on the same ``(repo_identifier, git_branch, category, key)``.
        """
        try:
            return ctx.retain(request)
        except PinnedMemoryError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "error": "pinned_memory_conflict",
                    "hint": "Pass pinned=false to unpin first, or use /memory/pin with force.",
                },
            )

    # ------------------------------------------------------------------
    # Real-time tracer bus: WebSocket + SSE transports
    # ------------------------------------------------------------------

    @app.websocket("/ws/tracer")
    async def ws_tracer(websocket: WebSocket):
        """Live tracer stream with ring-buffer replay and client commands.

        On connect the server sends a ``welcome`` frame containing the bounded ring
        buffer (last 200 events) for replay, then streams live frames as JSON.
        Clients may send command frames: ``{"action": "ping"}`` → pong;
        ``{"action": "intercept", ...}`` / ``{"action": "resume", ...}`` are routed
        to the pipeline time-travel handlers.
        """
        await websocket.accept()
        queue = ctx.bus.subscribe()
        send_task: Optional[Any] = None
        try:
            welcome = {
                "type": "welcome",
                "version": CORENGN_VERSION,
                "replay": [serialize_tracer_event(e) for e in ctx.bus.replay()],
            }
            await websocket.send_text(json.dumps(welcome))

            async def _sender() -> None:
                while True:
                    event = await queue.get()
                    frame = json.dumps({"type": "event", **serialize_tracer_event(event)})
                    await websocket.send_text(frame)

            send_task = asyncio.create_task(_sender())
            while True:
                raw = await websocket.receive_text()
                try:
                    cmd = json.loads(raw)
                except (ValueError, TypeError):
                    continue
                if not isinstance(cmd, dict):
                    continue
                action = str(cmd.get("action", "")).lower()
                if action == "ping":
                    await websocket.send_text(
                        json.dumps({"type": "pong", "ts": datetime.now(timezone.utc).isoformat()})
                    )
                elif action in {"intercept", "resume"}:
                    thread_id = str(cmd.get("thread_id") or cmd.get("id") or "")
                    if not thread_id:
                        await websocket.send_text(
                            json.dumps({"type": "error", "detail": "thread_id required"})
                        )
                        continue
                    if action == "intercept":
                        session = ctx.active_sessions.get(thread_id)
                        result = _apply_intercept(ctx, thread_id, cmd, session)
                    else:
                        result = _apply_resume(ctx, thread_id, cmd)
                    await websocket.send_text(json.dumps({"type": "result", **result}))
        except WebSocketDisconnect:
            pass
        finally:
            if send_task is not None:
                send_task.cancel()
            ctx.bus.unsubscribe(queue)

    @app.get("/ws/tracer/sse")
    async def ws_tracer_sse(request: Request) -> StreamingResponse:
        """SSE variant of the tracer bus (replay frame + live events)."""

        async def _event_stream():
            yield f"event: welcome\ndata: {json.dumps({'version': CORENGN_VERSION, 'replay': [serialize_tracer_event(e) for e in ctx.bus.replay()]})}\n\n"
            queue = ctx.bus.subscribe()
            try:
                while True:
                    if await client_disconnected(request):
                        break
                    event = await queue.get()
                    frame = json.dumps(serialize_tracer_event(event))
                    yield f"data: {frame}\n\n"
            finally:
                ctx.bus.unsubscribe(queue)

        return StreamingResponse(
            _event_stream(), media_type="text/event-stream", headers=sse_headers()
        )

    @app.get("/telemetry/stream")
    async def telemetry_stream(request: Request) -> StreamingResponse:
        """Periodic TelemetryMetrics SSE frames (CPU/memory/session counters)."""

        async def _metrics_stream():
            seq = 0
            while True:
                if await client_disconnected(request):
                    break
                metrics = {
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "cpu_percent": 0.0,
                    "memory_bytes": int(ctx.engine.db_path.stat().st_size) if ctx.engine.db_path.exists() else 0,
                    "fsm_transitions_per_sec": 0.0,
                    "recall_latency_ms_p50": 0.0,
                    "recall_latency_ms_p99": 0.0,
                    "active_sessions": len(ctx.active_sessions),
                    "error_rate": 0.0,
                }
                frame = {"seq": seq, "metrics": metrics}
                yield f"data: {json.dumps(frame)}\n\n"
                seq += 1
                await asyncio.sleep(5.0)

        return StreamingResponse(
            _metrics_stream(), media_type="text/event-stream", headers=sse_headers()
        )

    # ------------------------------------------------------------------
    # Pipeline (time-travel capable macro-FSM) endpoints
    # ------------------------------------------------------------------

    @app.post("/pipeline/run", response_model=PipelineRunResponse)
    async def pipeline_run(request: PipelineRunRequest) -> PipelineRunResponse:
        """Execute the 4-node macro-FSM with live tracer emissions.

        The run is driven in a worker thread so that ``/pipeline/intercept`` and
        ``/pipeline/resume`` can pause it between nodes (time-travel). Every node
        transition, gatekeeper verdict, and sub-worker round is broadcast on the
        tracer bus as it happens.
        """
        thread_id = request.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        session: dict[str, Any] = {
            "active": True,
            "paused": False,
            "aborted": False,
            "current_node": None,
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        ctx.active_sessions[thread_id] = session

        def _worker() -> dict[str, Any]:
            return _drive_pipeline(
                ctx,
                task=request.task,
                thread_id=thread_id,
                tags=list(request.tags),
                declarative_updates=dict(request.declarative_updates or {}),
            )

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, _worker)

        session["active"] = False
        return PipelineRunResponse(
            thread_id=thread_id,
            status=str(result.get("status", "aborted")),
            context_tokens=int(result.get("context_tokens", 0)),
            gatekeeper_passed=bool(result.get("gatekeeper_passed", False)),
            gatekeeper_score=float(result.get("gatekeeper_score", 0.0)),
            consolidated_episode_id=(
                int(result["consolidated_episode_id"])
                if result.get("consolidated_episode_id") is not None
                else None
            ),
            final_artifact=result.get("final_artifact"),
            audit_trail=[dict(e) for e in (result.get("audit_trail") or [])],
        )

    @app.post("/pipeline/intercept")
    async def pipeline_intercept(request: TimeTravelInterceptRequest) -> dict[str, Any]:
        """Pause an in-flight pipeline thread between macro-FSM nodes."""
        session = ctx.active_sessions.get(request.thread_id)
        return _apply_intercept(ctx, request.thread_id, {"reason": request.reason}, session)

    @app.post("/pipeline/resume")
    async def pipeline_resume(request: TimeTravelResumeRequest) -> dict[str, Any]:
        """Resume or abort a previously intercepted pipeline thread."""
        return _apply_resume(ctx, request.thread_id, {"action": request.action})

    # ------------------------------------------------------------------
    # Memory curation endpoints (Phase C/D Avalonia bindings)
    # ------------------------------------------------------------------

    @app.get("/memory/facts")
    async def memory_facts(
        category: Optional[str] = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List declarative facts (optionally filtered by category)."""
        rows = ctx.declarative.list_facts(limit=max(1, min(int(limit), 200)))
        if category:
            rows = [r for r in rows if str(r.get("category", "")).lower() == category.lower()]
        return [dict(r) for r in rows]

    @app.get("/memory/episodes")
    async def memory_episodes(limit: int = 20) -> list[dict[str, Any]]:
        """List recent episodic artifacts with hybrid scores."""
        episodes = ctx.episodic.list_recent(limit=max(1, min(int(limit), 100)))
        return [ep.model_dump() for ep in episodes]

    @app.post("/memory/pin")
    async def memory_pin(request: MemoryPinRequest) -> dict[str, Any]:
        """Pin (or unpin) a declarative fact by category:key."""
        if ":" in request.key:
            cat, key = request.key.split(":", 1)
        else:
            cat, key = request.category or "notes", request.key
        try:
            ctx.curator.pin(cat, key) if request.pinned else ctx.curator.unpin(cat, key)
            ok = True
            error = None
        except Exception as exc:  # noqa: BLE001 - surface curation errors to client
            ok = False
            error = str(exc)
        return {"ok": bool(ok), "pinned": bool(request.pinned), "category": cat, "key": key, "error": error}

    @app.post("/memory/forget")
    async def memory_forget(request: MemoryForgetRequest) -> dict[str, Any]:
        """Forget a target record (force=True bypasses pin protection)."""
        try:
            ctx.curator.forget(request.target, force=bool(request.force))
            return {"ok": True, "target": request.target}
        except Exception as exc:  # noqa: BLE001 - surface curation errors to client
            return {"ok": False, "target": request.target, "error": str(exc)}

    @app.post("/memory/prune")
    async def memory_prune(request: MemoryPruneRequest) -> dict[str, Any]:
        """Prune low-salience records older than the cutoff (dry-run supported)."""
        try:
            result = ctx.curator.prune(
                older_than_days=float(request.older_than_days),
                min_salience_score=float(request.min_salience_score),
                dry_run=bool(request.dry_run),
            )
            return {"ok": True, **dict(result)}
        except Exception as exc:  # noqa: BLE001 - surface curation errors to client
            return {"ok": False, "error": str(exc)}

    @app.get("/memory/explain")
    async def memory_explain(
        query: Optional[str] = None, q: Optional[str] = None, top_k: int = 5
    ) -> dict[str, Any]:
        """Explain why a record was recalled (curation provenance)."""
        effective_query = query or q or ""
        if not effective_query.strip():
            return JSONResponse(
                status_code=422, content={"detail": "Query parameter 'query' is required."}
            )
        try:
            explanation = ctx.curator.explain(effective_query, top_k=max(1, min(int(top_k), 20)))
            return dict(explanation) if isinstance(explanation, dict) else {"explanation": str(explanation)}
        except Exception as exc:  # noqa: BLE001 - surface curation errors to client
            return JSONResponse(status_code=500, content={"detail": str(exc)})

    @app.post("/memory/explain")
    async def memory_explain_post(request: Request) -> dict[str, Any]:
        """POST variant of /memory/explain (JSON body)."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        effective_query = str(body.get("query") or body.get("q") or "").strip()
        top_k = int(body.get("top_k", 5))
        if not effective_query:
            return JSONResponse(
                status_code=422, content={"detail": "Field 'query' is required."}
            )
        try:
            explanation = ctx.curator.explain(effective_query, top_k=max(1, min(top_k, 20)))
            return dict(explanation) if isinstance(explanation, dict) else {"explanation": str(explanation)}
        except Exception as exc:  # noqa: BLE001 - surface curation errors to client
            return JSONResponse(status_code=500, content={"detail": str(exc)})

    # ------------------------------------------------------------------
    # Git branch scoping: listing + speculative merge promotion
    # ------------------------------------------------------------------

    @app.get("/memory/branches")
    async def memory_branches(repo_identifier: Optional[str] = None) -> dict[str, Any]:
        """List active Git branches with per-branch fact/episode counts."""
        target_repo = (repo_identifier or ctx.engine.git_context.repo_identifier).strip()
        with ctx.engine.connection() as conn:
            fact_rows = conn.execute(
                "SELECT git_branch, COUNT(*) AS n FROM declarative_facts"
                " WHERE repo_identifier=? GROUP BY git_branch",
                (target_repo,),
            ).fetchall()
            ep_rows = conn.execute(
                "SELECT git_branch, COUNT(*) AS n FROM episodic_artifacts"
                " WHERE repo_identifier=? GROUP BY git_branch",
                (target_repo,),
            ).fetchall()
        fact_counts = {str(r["git_branch"]): int(r["n"]) for r in fact_rows}
        ep_counts = {str(r["git_branch"]): int(r["n"]) for r in ep_rows}
        active = ctx.engine.git_context.git_branch
        branches: list[dict[str, Any]] = []
        for name in sorted(set(fact_counts) | set(ep_counts)):
            branches.append(
                {
                    "git_branch": name,
                    "fact_count": fact_counts.get(name, 0),
                    "episode_count": ep_counts.get(name, 0),
                    "is_trunk": name.lower() in {"main", "master", "trunk", "default"},
                    "active": bool(name == active),
                }
            )
        return {
            "repo_identifier": target_repo,
            "schema_version": SCHEMA_VERSION,
            "branches": branches,
        }

    @app.post("/memory/branch/merge")
    async def memory_branch_merge(request: BranchMergeRequest) -> dict[str, Any]:
        """Promote validated feature-branch memories into the target (trunk) branch.

        Respects pinned-rule immutability on the target and emits a live
        ``memory_transaction`` event with ``action="branch_merge"``.
        """
        source = request.source_branch.strip()
        target = (request.target_branch or "main").strip()
        repo = (request.repo_identifier or ctx.engine.git_context.repo_identifier).strip()
        if not source:
            return JSONResponse(
                status_code=422, content={"detail": "Field 'source_branch' is required."}
            )
        try:
            stats = ctx.merge_branch_memories(source, target, repo)
        except Exception as exc:  # noqa: BLE001 - surface merge errors to client
            return JSONResponse(status_code=500, content={"detail": str(exc)})
        ctx.bus.publish_sync(
            event_type="memory_transaction",
            thread_id=f"merge:{uuid.uuid4().hex[:8]}",
            node_name=None,
            status="ok",
            payload={
                "action": "branch_merge",
                "source_branch": source,
                "target_branch": target,
                "repo_identifier": repo,
                **stats,
            },
        )
        return {"ok": True, "source_branch": source, "target_branch": target, **stats}

    return app
