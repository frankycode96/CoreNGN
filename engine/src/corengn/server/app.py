"""corengn/server/app.py — FastAPI application lifecycle & route registration.

Builds the CoreNGN Exobrain daemon app bound to one local WAL database and wires up
every HTTP / WebSocket / SSE route, delegating memory work to
:mod:`corengn.server.hindsight_adapter` (the Hindsight protocol bridge) and live event
fan-out to :class:`~corengn.server.sse_bus.TracerEventBus`.

Security hardening:
* Loopback-only CORS origin whitelist (`allow_credentials=False`).
* `TrustedHostMiddleware` restricting `Host` header to loopback & `testserver`.
* Optional constant-time (`hmac.compare_digest`) Bearer token authentication when
  `CORENGN_AUTH_TOKEN` is set in the environment (exempting `GET /health`).
* Sanitized error responses (`logger.exception` internally; no raw tracebacks leaked).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from corengn_kernel.security import configure_local_daemon_security
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse

from agent_bridge.memory.declarative import PinnedMemoryError
from agent_bridge.orchestrator.graph import HybridAgentBridgeRunner
from agent_bridge.orchestrator.state import BridgeGraphState
from corengn import __version__ as CORENGN_VERSION
from corengn.api.schemas import (
    BranchMergeRequest,
    HealthResponse,
    HealthStatus,
    MemoryForgetRequest,
    MemoryPinRequest,
    MemoryPruneRequest,
    MemoryRetainRequest,
    MemoryRetainResponse,
    MentalModelType,
    ModelInfo,
    ModelsResponse,
    PipelineRunRequest,
    PipelineRunResponse,
    RecallResponse,
    TimeTravelInterceptRequest,
    TimeTravelResumeRequest,
)
from corengn.graph import CodeGraphService, build_graph_router
from corengn.server.hindsight_adapter import (
    MENTAL_MODEL_TO_CATEGORY,
    RECALL_TOKEN_CEILING,
    CoreNGNServerContext,
)
from corengn.server.hindsight_native import (
    ensure_hindsight_tables,
)
from corengn.server.hindsight_native import (
    router as hindsight_native_router,
)
from corengn.server.project_registry import ProjectRegistry
from corengn.server.project_routes import build_project_router
from corengn.server.sse_bus import (
    client_disconnected,
    serialize_tracer_event,
    sse_comment_ping,
    sse_headers,
)
from corengn.storage.engine import SCHEMA_VERSION

logger = logging.getLogger(__name__)

LOOPBACK_CORS_ORIGINS: list[str] = [
    "http://127.0.0.1:8766",
    "http://localhost:8766",
    "http://127.0.0.1:8765",
    "http://localhost:8765",
]

ALLOWED_HOSTS: list[str] = [
    "127.0.0.1",
    "localhost",
    "::1",
    "testserver",
]


def _extract_bearer_token(auth_header: str | None, query_token: str | None = None) -> str:
    """Extract Bearer token from Authorization header or query parameter."""
    if auth_header:
        parts = auth_header.strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            return parts[1].strip()
    if query_token:
        return query_token.strip()
    return ""


def _verify_optional_auth(provided_token: str) -> bool:
    """Verify `provided_token` against `CORENGN_AUTH_TOKEN` when configured in env."""
    expected = os.environ.get("CORENGN_AUTH_TOKEN", "").strip()
    if not expected:
        return True
    if not provided_token:
        return False
    return hmac.compare_digest(
        provided_token.encode("utf-8", errors="replace"),
        expected.encode("utf-8", errors="replace"),
    )


# ---------------------------------------------------------------------------
# Time-travel intercept/resume (shared by the WS command loop & /pipeline routes)
# ---------------------------------------------------------------------------


def _apply_intercept(
    ctx: CoreNGNServerContext,
    thread_id: str,
    cmd: dict[str, Any],
    session: dict[str, Any] | None,
) -> dict[str, Any]:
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
        "status": "paused",
        "thread_id": thread_id,
        "node": session.get("current_node"),
    }


def _apply_resume(ctx: CoreNGNServerContext, thread_id: str, cmd: dict[str, Any]) -> dict[str, Any]:
    """Resume (or abort) a previously intercepted pipeline thread."""
    action = str(cmd.get("action") or cmd.get("resume_action") or "resume").lower()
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
    return {"ok": True, "action": action, "status": action, "thread_id": thread_id}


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
    """Drive the 4-node macro-FSM sequentially with live tracer emissions."""
    runner = HybridAgentBridgeRunner(config=ctx.config, engine=ctx.engine)
    state: BridgeGraphState = {
        "task": task,
        "thread_id": thread_id,
        "declarative_updates": declarative_updates or {},
        "tags": tags or ["validated"],
        "retry_count": 0,
        "status": "initialized",
        "audit_trail": [],
    }

    def _session() -> dict[str, Any] | None:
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
            if time.monotonic() > deadline:
                break
            time.sleep(0.05)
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
        ctx.record_fsm_transition()
        ctx.bus.publish_sync(
            event_type="node_transition",
            thread_id=thread_id,
            node_name=node_name,
            status="entered",
            payload={"task": task[:200]},
        )
        try:
            updates = fn(state)
        except Exception:
            logger.exception("Macro-FSM node %s failed on thread %s", node_name, thread_id)
            ctx.record_fsm_transition(is_error=True)
            ctx.bus.publish_sync(
                event_type="node_transition",
                thread_id=thread_id,
                node_name=node_name,
                status="error",
                payload={"error": f"Node {node_name} execution failed."},
            )
            state["status"] = "aborted"
            break
        existing_trail = list(state.get("audit_trail") or [])
        state = {**state, **updates}
        if "audit_trail" in updates:
            entries = updates["audit_trail"]
            state["audit_trail"] = [*existing_trail, *entries]
        ctx.record_fsm_transition()
        ctx.bus.publish_sync(
            event_type="node_transition",
            thread_id=thread_id,
            node_name=node_name,
            status="completed",
            payload={k: v for k, v in updates.items() if k != "audit_trail"},
        )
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


def _format_explain_report(report: Any, latency_ms: float) -> dict[str, Any]:
    """Format an `ExplainRetrievalReport` into the unified REST payload."""
    data = report.model_dump() if hasattr(report, "model_dump") else dict(report)
    raw_candidates = data.get("candidates") or []
    enriched_candidates: list[dict[str, Any]] = []
    for cand in raw_candidates:
        c_dict = dict(cand)
        c_dict.setdefault("bm25_score", float(c_dict.get("bm25_raw_normalized", 0.0)))
        c_dict.setdefault("vec_score", float(c_dict.get("vector_cosine", 0.0)))
        c_dict.setdefault("vector_score", float(c_dict.get("vector_cosine", 0.0)))
        c_dict.setdefault("score", float(c_dict.get("final_hybrid_score", 0.0)))
        enriched_candidates.append(c_dict)

    top_ep = next((c for c in enriched_candidates if c.get("tier") == "episodic"), None)
    top_any = top_ep or (enriched_candidates[0] if enriched_candidates else {})

    w_bm25 = float(data.get("bm25_weight", 0.6))
    w_vec = float(data.get("vector_weight", 0.4))
    return {
        **data,
        "candidates": enriched_candidates,
        "results": enriched_candidates,
        "bm25_score": float(top_any.get("bm25_score", 0.0)),
        "vec_score": float(top_any.get("vec_score", 0.0)),
        "rrf_score": float(top_any.get("rrf_score", 0.0)),
        "weights": {
            "bm25": w_bm25,
            "vector": w_vec,
            "bm25_weight": w_bm25,
            "vector_weight": w_vec,
        },
        "latency_ms": round(latency_ms, 3),
    }


def _parse_since_seq(request_or_ws: Any, explicit_since: int | None = None) -> int | None:
    if explicit_since is not None:
        return int(explicit_since)
    raw_query = request_or_ws.query_params.get("since_seq")
    if raw_query is not None and str(raw_query).strip().lstrip("-").isdigit():
        return int(raw_query)
    raw_header = request_or_ws.headers.get("last-event-id")
    if raw_header is not None and str(raw_header).strip().lstrip("-").isdigit():
        return int(raw_header)
    return None


# ---------------------------------------------------------------------------
# FastAPI application factory
# ---------------------------------------------------------------------------


def create_app(db_path: Path | str | None = None, repo_root: Path | str | None = None) -> FastAPI:
    """Build the CoreNGN Exobrain daemon app bound to one local WAL database."""
    ctx = CoreNGNServerContext(db_path=db_path, repo_root=repo_root)
    ensure_hindsight_tables(ctx.engine)
    graph_service = CodeGraphService(db_path=db_path, bus=ctx.bus)
    ctx.graph_service = graph_service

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
    app.state.graph_service = graph_service
    app.state.project_registry = ProjectRegistry(graph_service)

    configure_local_daemon_security(
        app,
        allowed_hosts=ALLOWED_HOSTS,
        cors_origins=LOOPBACK_CORS_ORIGINS,
        bearer_token_env="CORENGN_AUTH_TOKEN",  # noqa: S106 - environment variable name, not a credential
        exempt_paths=("/health",),
    )

    app.include_router(hindsight_native_router)
    app.include_router(build_graph_router(graph_service))
    app.include_router(build_project_router(app.state.project_registry))

    # ------------------------------------------------------------------
    # Health & models
    # ------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse)
    async def get_health() -> HealthResponse:
        """Zero-VRAM health probe with WAL verification."""
        stats = await asyncio.to_thread(ctx.engine.inspect_stats)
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

    @app.get("/models", response_model=ModelsResponse)
    async def get_models() -> ModelsResponse:
        """Mental-model registry + active System-1/System-2 runtime configuration."""
        return ModelsResponse(
            mental_models=[
                ModelInfo(
                    name=mm.value,
                    description=(
                        "Stylistic preferences of the user (PREFERENCE facts)."
                        if mm is MentalModelType.USER_PREFERENCES
                        else (
                            "Immutable project conventions and constraints (RULE facts)."
                            if mm is MentalModelType.PROJECT_CONVENTIONS
                            else "Recorded architectural decisions and experiences."
                        )
                    ),
                    kind="mental-model",
                    config={
                        "category": MENTAL_MODEL_TO_CATEGORY[mm][0],
                        "memory_type": MENTAL_MODEL_TO_CATEGORY[mm][1],
                    },
                )
                for mm in MentalModelType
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

    @app.get("/recall", response_model=RecallResponse)
    async def hindsight_recall(
        query: str | None = None,
        q: str | None = None,
        repo_identifier: str | None = None,
        git_branch: str | None = None,
        mental_model: str | None = None,
        max_tokens: int = RECALL_TOKEN_CEILING,
        limit: int = 10,
        include_code_context: bool = False,
    ) -> Any:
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
        return await asyncio.to_thread(
            ctx.recall,
            query=effective_query,
            repo_identifier=repo_identifier,
            git_branch=git_branch,
            mental_model_filter=mental_model,
            max_tokens=ceiling,
            limit=int(limit),
            include_code_context=bool(include_code_context),
        )

    @app.post("/recall", response_model=RecallResponse)
    async def hindsight_recall_post(request: Request) -> Any:
        """POST variant of recall (JSON body or query parameters)."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        params = dict(request.query_params.items())
        merged = {**params, **body}
        effective_query = str(merged.get("query") or merged.get("q") or "").strip()
        if not effective_query:
            return JSONResponse(
                status_code=422,
                content={"detail": "Field 'query' (or 'q') is required."},
            )
        max_tokens = int(merged.get("max_tokens", RECALL_TOKEN_CEILING))
        limit = int(merged.get("limit", 10))
        raw_icc = merged.get("include_code_context", False)
        include_cc = raw_icc if isinstance(raw_icc, bool) else str(raw_icc).strip().lower() in {"1", "true", "yes"}
        return await asyncio.to_thread(
            ctx.recall,
            query=effective_query,
            repo_identifier=merged.get("repo_identifier"),
            git_branch=merged.get("git_branch"),
            mental_model_filter=merged.get("mental_model"),
            max_tokens=min(max_tokens, RECALL_TOKEN_CEILING),
            limit=max(1, limit),
            include_code_context=include_cc,
        )

    @app.post("/retain", response_model=MemoryRetainResponse)
    @app.post("/memory/retain", response_model=MemoryRetainResponse)
    async def hindsight_retain(request: MemoryRetainRequest) -> Any:
        """Ingest conversation turns / FSM artifacts with System-1 gating and AST sandbox blocking."""
        try:
            resp = await asyncio.to_thread(ctx.retain, request)
        except PinnedMemoryError:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "Cannot overwrite a pinned (immutable) memory rule without unpinning first.",
                    "error": "pinned_memory_conflict",
                    "hint": "Pass pinned=false to unpin first, or use /memory/pin with force.",
                },
            )
        except Exception:
            logger.exception("Unexpected error during /retain")
            return JSONResponse(
                status_code=500,
                content={"detail": "Memory retention failed due to an internal error."},
            )

        sb_verdict = resp.system1_verdict.get("sandbox") if isinstance(resp.system1_verdict, dict) else None
        if isinstance(sb_verdict, dict) and not sb_verdict.get("safe", True):
            return JSONResponse(
                status_code=422,
                content={
                    "safe": False,
                    "retained": False,
                    "reason": resp.reason,
                    "violations": list(sb_verdict.get("violations") or []),
                    "safety_score": float(sb_verdict.get("safety_score", 0.0)),
                    "detail": "Unsafe code rejected by 5-layer AST sandbox validator.",
                    "system1_verdict": resp.system1_verdict,
                },
            )
        if resp.reason == "incomplete_fact":
            return JSONResponse(
                status_code=422,
                content={
                    "retained": False,
                    "reason": resp.reason,
                    "detail": "A value without ingestion text requires both category and key.",
                },
            )
        return resp

    # ------------------------------------------------------------------
    # Real-time tracer bus: WebSocket + SSE transports
    # ------------------------------------------------------------------

    async def _handle_tracer_websocket(websocket: WebSocket) -> None:
        token = _extract_bearer_token(
            websocket.headers.get("authorization"),
            websocket.query_params.get("token"),
        )
        if not _verify_optional_auth(token):
            await websocket.close(code=1008)
            return

        await websocket.accept()
        ws_session_id = f"ws:{uuid.uuid4().hex[:12]}"
        since_seq = _parse_since_seq(websocket)
        queue = ctx.bus.subscribe()
        send_task: asyncio.Task[None] | None = None
        try:
            welcome = {
                "type": "welcome",
                "version": CORENGN_VERSION,
                "replay": [serialize_tracer_event(e) for e in ctx.bus.replay(since_seq=since_seq)],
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
                elif action in {"snapshots", "history"}:
                    snapshots = await asyncio.to_thread(_collect_time_travel_snapshots, ctx)
                    await websocket.send_text(json.dumps({"type": "snapshots", **snapshots}))
        except WebSocketDisconnect:
            pass
        finally:
            ctx.active_sessions.pop(ws_session_id, None)
            if send_task is not None:
                send_task.cancel()
            ctx.bus.unsubscribe(queue)

    @app.websocket("/ws/tracer")
    async def ws_tracer(websocket: WebSocket) -> None:
        """Live tracer stream with ring-buffer replay and client commands."""
        await _handle_tracer_websocket(websocket)

    @app.websocket("/ws")
    async def ws_root_alias(websocket: WebSocket) -> None:
        """Alias for `/ws/tracer` supporting unified WebSocket connections."""
        await _handle_tracer_websocket(websocket)

    @app.get("/ws/tracer/sse")
    async def ws_tracer_sse(request: Request, since_seq: int | None = None) -> StreamingResponse:
        """SSE variant of the tracer bus (replay frame + live events + periodic `:ping`)."""
        effective_since = _parse_since_seq(request, since_seq)

        async def _event_stream():
            replay_events = [serialize_tracer_event(e) for e in ctx.bus.replay(since_seq=effective_since)]
            yield f"event: welcome\ndata: {json.dumps({'version': CORENGN_VERSION, 'replay': replay_events})}\n\n"
            queue = ctx.bus.subscribe()
            try:
                while True:
                    if await client_disconnected(request):
                        break
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=15.0)
                        serialized = serialize_tracer_event(event)
                        frame = json.dumps(serialized)
                        yield f"id: {serialized['seq']}\nevent: {serialized['event_type']}\ndata: {frame}\n\n"
                    except asyncio.TimeoutError:
                        yield sse_comment_ping()
            finally:
                ctx.bus.unsubscribe(queue)

        return StreamingResponse(
            _event_stream(), media_type="text/event-stream", headers=sse_headers()
        )

    @app.get("/telemetry/stream")
    async def telemetry_stream(request: Request, since_seq: int | None = None) -> StreamingResponse:
        (
            "Real-time TelemetryMetrics SSE stream with `seq`, `event`, `data`, "
            "`:ping` heartbeat, and `since_seq` replay."
        )
        effective_since = _parse_since_seq(request, since_seq)

        async def _metrics_stream():
            if effective_since is not None:
                for past_frame in ctx.replay_telemetry(since_seq=effective_since):
                    yield (
                        f"id: {past_frame['seq']}\n"
                        f"event: telemetry\n"
                        f"data: {json.dumps(past_frame)}\n\n"
                    )
            while True:
                if await client_disconnected(request):
                    break
                frame = await asyncio.to_thread(ctx.sample_telemetry_frame)
                yield (
                    f":ping\n\n"
                    f"id: {frame['seq']}\n"
                    f"event: telemetry\n"
                    f"data: {json.dumps(frame)}\n\n"
                )
                await asyncio.sleep(2.0)

        return StreamingResponse(
            _metrics_stream(), media_type="text/event-stream", headers=sse_headers()
        )

    # ------------------------------------------------------------------
    # Pipeline (time-travel capable macro-FSM) endpoints
    # ------------------------------------------------------------------

    @app.post("/pipeline/run", response_model=PipelineRunResponse)
    async def pipeline_run(request: PipelineRunRequest) -> PipelineRunResponse:
        """Execute the 4-node macro-FSM with live tracer emissions and guaranteed session cleanup."""
        thread_id = request.thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        started_iso = datetime.now(timezone.utc).isoformat()
        session: dict[str, Any] = {
            "thread_id": thread_id,
            "task": request.task,
            "active": True,
            "paused": False,
            "aborted": False,
            "current_node": None,
            "started_at": started_iso,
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

        try:
            result = await asyncio.to_thread(_worker)
        finally:
            session["active"] = False
            ctx.active_sessions.pop(thread_id, None)

        response = PipelineRunResponse(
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
        ctx.completed_sessions.append(
            {
                "thread_id": thread_id,
                "task": request.task,
                "started_at": started_iso,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                **response.model_dump(),
            }
        )
        return response

    @app.post("/pipeline/intercept")
    async def pipeline_intercept(request: TimeTravelInterceptRequest) -> dict[str, Any]:
        """Pause an in-flight pipeline thread between macro-FSM nodes."""
        session = ctx.active_sessions.get(request.thread_id)
        return _apply_intercept(ctx, request.thread_id, {"reason": request.reason}, session)

    @app.post("/pipeline/resume")
    async def pipeline_resume(request: TimeTravelResumeRequest) -> dict[str, Any]:
        """Resume or abort a previously intercepted pipeline thread."""
        return _apply_resume(ctx, request.thread_id, {"action": request.action})

    @app.get("/pipeline/snapshots")
    async def pipeline_snapshots(limit: int = 25) -> dict[str, Any]:
        """Inspect active in-flight sessions, completed pipeline runs, and reasoning journal checkpoints."""
        return await asyncio.to_thread(_collect_time_travel_snapshots, ctx, limit)

    # ------------------------------------------------------------------
    # Memory curation endpoints (Phase C/D Avalonia bindings)
    # ------------------------------------------------------------------

    @app.get("/memory/facts")
    @app.get("/facts")
    async def memory_facts(
        category: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        """List declarative facts (filtered in SQL when `category` is supplied)."""
        cat_clean = category.strip().lower() if category and category.strip() else None
        facts = await asyncio.to_thread(
            ctx.declarative.list_facts,
            category=cat_clean,
            limit=max(1, min(int(limit), 200)),
        )
        results: list[dict[str, Any]] = []
        for f in facts:
            dumped = f.model_dump()
            val = dumped.get("value")
            dumped["value_json"] = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
            results.append(dumped)
        return results

    @app.get("/memory/episodes")
    @app.get("/episodes")
    async def memory_episodes(limit: int = 20) -> list[dict[str, Any]]:
        """List recent episodic artifacts with hybrid scores."""
        episodes = await asyncio.to_thread(
            ctx.episodic.list_recent, limit=max(1, min(int(limit), 100))
        )
        return [ep.model_dump() for ep in episodes]

    @app.post("/memory/pin")
    async def memory_pin(request: MemoryPinRequest) -> dict[str, Any]:
        """Pin (or unpin) a declarative fact by category:key."""
        if ":" in request.key and not request.category:
            cat, key = request.key.split(":", 1)
        else:
            cat, key = request.category or "notes", request.key
        try:
            fn = ctx.curator.pin if request.pinned else ctx.curator.unpin
            await asyncio.to_thread(fn, cat, key, request.git_branch)
            ok = True
            error = None
        except KeyError:
            ok = False
            error = "Declarative fact not found."
        except PinnedMemoryError:
            ok = False
            error = "Declarative fact is pinned."
        except Exception:
            logger.exception("Error in /memory/pin for (%s, %s)", cat, key)
            ok = False
            error = "Pin operation failed."
        return {
            "ok": bool(ok),
            "status": "pinned" if request.pinned else "unpinned",
            "pinned": bool(request.pinned),
            "category": cat,
            "key": key,
            "error": error,
        }

    @app.post("/memory/forget")
    async def memory_forget(request: MemoryForgetRequest) -> dict[str, Any]:
        """Forget a target record (force=True bypasses pin protection)."""
        try:
            res = await asyncio.to_thread(
                ctx.curator.forget, request.target, force=bool(request.force)
            )
            return {
                "ok": bool(res.deleted),
                "status": "deleted" if res.deleted else "not_found",
                "target": request.target,
                "tier": res.tier,
                "deleted_id": res.deleted_id,
                "error": None if res.deleted else "Target memory record not found.",
            }
        except PinnedMemoryError:
            return {
                "ok": False,
                "status": "pinned_conflict",
                "target": request.target,
                "error": "Cannot forget a pinned memory record without force=True.",
            }
        except ValueError:
            return {
                "ok": False,
                "status": "invalid_target",
                "target": request.target,
                "error": "Invalid target identifier.",
            }
        except Exception:
            logger.exception("Error in /memory/forget for target=%s", request.target)
            return {
                "ok": False,
                "status": "error",
                "target": request.target,
                "error": "Forget operation failed.",
            }

    @app.post("/memory/prune")
    async def memory_prune(request: MemoryPruneRequest) -> dict[str, Any]:
        """Prune low-salience records older than the cutoff (dry-run supported)."""
        try:
            result = await asyncio.to_thread(
                ctx.curator.prune,
                older_than_days=int(request.older_than_days),
                min_salience_score=float(request.min_salience_score),
                dry_run=bool(request.dry_run),
            )
            dumped = result.model_dump() if hasattr(result, "model_dump") else dict(result)
            return {"ok": True, "status": "dry_run" if request.dry_run else "pruned", **dumped}
        except Exception:
            logger.exception("Error in /memory/prune")
            return {"ok": False, "status": "error", "error": "Prune operation failed."}

    @app.get("/memory/explain", response_model=dict[str, Any])
    @app.get("/explain", response_model=dict[str, Any])
    async def memory_explain(
        query: str | None = None, q: str | None = None, top_k: int = 5
    ) -> dict[str, Any] | JSONResponse:
        """Explain why a record was recalled (curation provenance + RRF/BM25/Vector breakdown)."""
        effective_query = (query or q or "").strip()
        if not effective_query:
            return JSONResponse(
                status_code=422, content={"detail": "Query parameter 'query' is required."}
            )
        started = time.perf_counter()
        try:
            report = await asyncio.to_thread(
                ctx.curator.explain, effective_query, top_k=max(1, min(int(top_k), 20))
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            return _format_explain_report(report, latency_ms)
        except Exception:
            logger.exception("Error in GET /memory/explain")
            return JSONResponse(
                status_code=500,
                content={"detail": "Failed to generate retrieval explanation."},
            )

    @app.post("/memory/explain", response_model=dict[str, Any])
    @app.post("/explain", response_model=dict[str, Any])
    async def memory_explain_post(request: Request) -> dict[str, Any] | JSONResponse:
        """POST variant of /memory/explain (accepts JSON body or query string)."""
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict):
            body = {}
        params = dict(request.query_params.items())
        merged = {**params, **body}
        effective_query = str(merged.get("query") or merged.get("q") or "").strip()
        top_k = int(merged.get("top_k", 5))
        if not effective_query:
            return JSONResponse(
                status_code=422, content={"detail": "Field 'query' is required."}
            )
        started = time.perf_counter()
        try:
            report = await asyncio.to_thread(
                ctx.curator.explain, effective_query, top_k=max(1, min(top_k, 20))
            )
            latency_ms = (time.perf_counter() - started) * 1000.0
            return _format_explain_report(report, latency_ms)
        except Exception:
            logger.exception("Error in POST /memory/explain")
            return JSONResponse(
                status_code=500,
                content={"detail": "Failed to generate retrieval explanation."},
            )

    # ------------------------------------------------------------------
    # Git branch scoping: listing + speculative merge promotion
    # ------------------------------------------------------------------

    def _list_branches_sync(repo_identifier: str | None) -> dict[str, Any]:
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

    @app.get("/memory/branches")
    async def memory_branches(repo_identifier: str | None = None) -> dict[str, Any]:
        """List active Git branches with per-branch fact/episode counts."""
        return await asyncio.to_thread(_list_branches_sync, repo_identifier)

    @app.post("/memory/branch/merge", response_model=dict[str, Any])
    async def memory_branch_merge(request: BranchMergeRequest) -> dict[str, Any] | JSONResponse:
        """Promote validated feature-branch memories into the target (trunk) branch."""
        source = request.source_branch.strip()
        target = (request.target_branch or "main").strip()
        repo = (request.repo_identifier or ctx.engine.git_context.repo_identifier).strip()
        if not source:
            return JSONResponse(
                status_code=422, content={"detail": "Field 'source_branch' is required."}
            )
        try:
            stats = await asyncio.to_thread(ctx.merge_branch_memories, source, target, repo)
        except Exception:
            logger.exception("Error in /memory/branch/merge from %s to %s", source, target)
            return JSONResponse(
                status_code=500, content={"detail": "Branch memory merge failed."}
            )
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
        return {
            "ok": True,
            "status": "merged",
            "source_branch": source,
            "target_branch": target,
            **stats,
        }

    return app


def _collect_time_travel_snapshots(ctx: CoreNGNServerContext, limit: int = 25) -> dict[str, Any]:
    """Return active sessions, completed session runs, and recent reasoning journal steps."""
    from agent_bridge.memory.journal import ReasoningJournalStore

    journal = ReasoningJournalStore(ctx.engine)
    thoughts = [t.model_dump() for t in journal.list_recent_thoughts(limit=max(1, min(int(limit), 100)))]
    checkpoints = ctx.engine.list_working_checkpoints(limit=max(1, min(int(limit), 100)))
    return {
        "active_sessions": list(ctx.active_sessions.values()),
        "completed_sessions": list(ctx.completed_sessions),
        "reasoning_journal": thoughts,
        "checkpoints": checkpoints,
    }
