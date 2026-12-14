"""corengn/server/hindsight_native.py — Native Hindsight API compatibility router.

Implements the Vectorize Hindsight API routes mounted at `/v1/default/banks`:
- PUT /{bank_id}: upsert memory bank metadata.
- GET /: list memory banks.
- GET /{bank_id}: get bank metadata.
- DELETE /{bank_id}: delete bank and its mental models.
- GET /{bank_id}/mental-models: list mental models for a bank.
- POST /{bank_id}/mental-models: create / upsert mental model.
- GET /{bank_id}/mental-models/{model_id}: fetch single mental model.
- POST /{bank_id}/mental-models/{model_id}/refresh: refresh mental model content.
- DELETE /{bank_id}/mental-models/{model_id}: delete mental model.
- GET /{bank_id}/mental-models/{model_id}/history: fetch mental model history.
- POST /{bank_id}/memories: retain conversation turns / documents into CoreNGN memory.
- POST /{bank_id}/memories/recall and POST /{bank_id}/recall: recall memories for bank.
- GET /{bank_id}/memories/list: inspect retained memories.
- POST /{bank_id}/reflect: synthesize / reflect on memories.
- Document CRUD: GET/PATCH/DELETE /{bank_id}/documents/...

Persistence: local SQLite engine via CoreNGN WAL pool.
"""

from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field

from agent_bridge.memory.git_context import resolve_git_context
from corengn.api.schemas import (
    ConversationTurn,
    MemoryRetainRequest,
    MentalModelType,
)
from corengn.safety.sensitive import REASON_KEY_AMBIGUOUS, REASON_SENSITIVE
from corengn.server.hindsight_adapter import (
    RECALL_TOKEN_CEILING,
    CoreNGNServerContext,
)

router = APIRouter(prefix="/v1/default/banks", tags=["hindsight-native"])


# ---------------------------------------------------------------------------
# Database Schema Initialization
# ---------------------------------------------------------------------------


def _migrate_legacy_bank(conn: sqlite3.Connection) -> None:
    """Move legacy facts, documents and bank metadata to the global scope once."""
    conn.execute("CREATE TABLE IF NOT EXISTS hindsight_migrations (name TEXT PRIMARY KEY)")
    marker = conn.execute("INSERT OR IGNORE INTO hindsight_migrations (name) VALUES ('global-bank-scope')")
    if not marker.rowcount:
        return

    # This identifier is needed only to find rows written by older releases.
    legacy_bank = "omp"
    for table, scope, key, partition in (
        (
            "declarative_facts",
            "repo_identifier",
            "key",
            "AND target.git_branch = source.git_branch AND target.category = source.category",
        ),
        ("hindsight_documents", "bank_id", "id", ""),
    ):
        # Keep existing global identities and preserve both payloads on a collision.
        rows = conn.execute(
            f"SELECT rowid, {key} FROM {table} WHERE {scope} = ? ORDER BY rowid",  # noqa: S608 - fixed identifiers
            (legacy_bank,),
        ).fetchall()
        for row_id, old_key in rows:
            new_key = old_key
            suffix = 0
            # Identifiers and the partition clause come only from the fixed migration tuple above.
            while conn.execute(
                f"SELECT 1 FROM {table} AS target, {table} AS source "  # noqa: S608 - fixed identifiers and clause
                f"WHERE source.rowid = ? AND target.{key} = ? {partition} "
                f"AND (target.{scope} = 'global' OR (target.{scope} = ? AND target.rowid != source.rowid))",
                (row_id, new_key, legacy_bank),
            ).fetchone():
                suffix += 1
                new_key = f"{old_key}-migrated-{suffix}"
            conn.execute(
                f"UPDATE {table} SET {scope} = 'global', {key} = ? WHERE rowid = ?",  # noqa: S608 - fixed identifiers
                (new_key, row_id),
            )

    conn.execute(
        "DELETE FROM hindsight_banks WHERE bank_id = ? "
        "AND EXISTS (SELECT 1 FROM hindsight_banks WHERE bank_id = 'global')",
        (legacy_bank,),
    )
    conn.execute("UPDATE hindsight_banks SET bank_id = 'global' WHERE bank_id = ?", (legacy_bank,))


def ensure_hindsight_tables(engine: Any) -> None:
    """Initialize Hindsight tables and run data migrations in the CoreNGN SQLite WAL store."""
    with engine.connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hindsight_banks (
                bank_id TEXT PRIMARY KEY,
                reflect_mission TEXT,
                retain_mission TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hindsight_mental_models (
                id TEXT NOT NULL,
                bank_id TEXT NOT NULL,
                name TEXT NOT NULL,
                source_query TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                max_tokens INTEGER,
                trigger_json TEXT NOT NULL DEFAULT '{}',
                content TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_refreshed_at TEXT,
                PRIMARY KEY (bank_id, id)
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_hindsight_mm_bank_name
                ON hindsight_mental_models (bank_id, name);
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hindsight_documents (
                id TEXT NOT NULL,
                bank_id TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                content TEXT NOT NULL DEFAULT '',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (bank_id, id)
            );
            """
        )
        _migrate_legacy_bank(conn)


def get_ctx(request: Request) -> CoreNGNServerContext:
    """FastAPI dependency to extract CoreNGNServerContext from app.state."""
    ctx: CoreNGNServerContext | None = getattr(request.app.state, "corengn", None)
    if ctx is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="CoreNGN server context is not initialized on app.state.",
        )
    return ctx


# ---------------------------------------------------------------------------
# Request & Response Schemas
# ---------------------------------------------------------------------------


class BankUpsertRequest(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    reflect_mission: str | None = Field(None, alias="reflectMission")
    retain_mission: str | None = Field(None, alias="retainMission")


class BankResponse(BaseModel):
    bank_id: str
    reflect_mission: str | None = None
    retain_mission: str | None = None
    created_at: str
    updated_at: str


class MentalModelCreateRequest(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    id: str | None = None
    name: str
    source_query: str = Field(..., alias="sourceQuery")
    tags: list[str] = Field(default_factory=list)
    max_tokens: int | None = Field(None, alias="maxTokens")
    trigger: dict[str, Any] | None = None


class MentalModelResponse(BaseModel):
    id: str
    bank_id: str
    name: str
    source_query: str
    tags: list[str]
    max_tokens: int | None = None
    trigger: dict[str, Any] | None = None
    content: str = ""
    created_at: str
    updated_at: str
    last_refreshed_at: str | None = None


class RecallRequestBody(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    query: str | None = None
    q: str | None = None
    types: list[str] | None = None
    max_tokens: int | None = Field(None, alias="maxTokens")
    budget: str | None = None
    tags: list[str] | None = None
    tags_match: str | None = Field(None, alias="tagsMatch")
    limit: int | None = 10


class ReflectRequestBody(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)

    query: str | None = None
    context: str | None = None
    budget: str | None = "low"
    tags: list[str] | None = None
    tags_match: str | None = Field(None, alias="tagsMatch")


# ---------------------------------------------------------------------------
# Helper: Synthesize Mental Model Content
# ---------------------------------------------------------------------------


def _synthesize_mental_model_content(
    ctx: CoreNGNServerContext,
    bank_id: str,
    source_query: str,
    tags: list[str],
) -> str:
    """Synthesize bullet-point facts matching a mental model from CoreNGN memory tiers."""
    try:
        resp = ctx.recall(
            query=source_query,
            repo_identifier=bank_id,
            limit=10,
            max_tokens=600,
        )
        items = resp.items
        if not items and bank_id != ctx.engine.git_context.repo_identifier:
            resp_fallback = ctx.recall(
                query=source_query,
                repo_identifier=ctx.engine.git_context.repo_identifier,
                limit=10,
                max_tokens=600,
            )
            items = resp_fallback.items

        if not items:
            return ""

        bullet_lines: list[str] = []
        seen: set[str] = set()
        for item in items:
            text = str(item.content).strip()
            if text and text not in seen:
                seen.add(text)
                bullet_lines.append(f"- {text}")
        return "\n".join(bullet_lines)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Bank Endpoints
# ---------------------------------------------------------------------------


@router.put("/{bank_id}", response_model=BankResponse)
async def upsert_bank(
    bank_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> BankResponse:
    """Upsert memory bank metadata idempotently."""
    try:
        body_raw = await request.json()
    except Exception:
        body_raw = {}
    if not isinstance(body_raw, dict):
        body_raw = {}

    reflect_mission = body_raw.get("reflect_mission") or body_raw.get("reflectMission")
    retain_mission = body_raw.get("retain_mission") or body_raw.get("retainMission")
    now_iso = datetime.now(timezone.utc).isoformat()

    with ctx.engine.connection() as conn:
        conn.execute(
            """
            INSERT INTO hindsight_banks (bank_id, reflect_mission, retain_mission, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(bank_id) DO UPDATE SET
                reflect_mission = coalesce(excluded.reflect_mission, hindsight_banks.reflect_mission),
                retain_mission = coalesce(excluded.retain_mission, hindsight_banks.retain_mission),
                updated_at = excluded.updated_at;
            """,
            (bank_id, reflect_mission, retain_mission, now_iso, now_iso),
        )
        row = conn.execute(
            "SELECT bank_id, reflect_mission, retain_mission, created_at, updated_at "
            "FROM hindsight_banks WHERE bank_id = ?;",
            (bank_id,),
        ).fetchone()

    return BankResponse(
        bank_id=str(row["bank_id"]),
        reflect_mission=row["reflect_mission"],
        retain_mission=row["retain_mission"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


@router.get("", response_model=dict[str, Any])
@router.get("/", response_model=dict[str, Any])
async def list_banks(
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """List all configured memory banks."""
    with ctx.engine.connection() as conn:
        rows = conn.execute(
            "SELECT bank_id, reflect_mission, retain_mission, created_at, updated_at "
            "FROM hindsight_banks ORDER BY bank_id ASC;"
        ).fetchall()

    banks = [
        {
            "bank_id": str(r["bank_id"]),
            "reflect_mission": r["reflect_mission"],
            "retain_mission": r["retain_mission"],
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]
    return {"banks": banks, "items": banks, "total": len(banks)}


@router.get("/{bank_id}", response_model=BankResponse)
async def get_bank(
    bank_id: str,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> BankResponse:
    """Fetch bank metadata by bank_id."""
    with ctx.engine.connection() as conn:
        row = conn.execute(
            "SELECT bank_id, reflect_mission, retain_mission, created_at, updated_at "
            "FROM hindsight_banks WHERE bank_id = ?;",
            (bank_id,),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Bank '{bank_id}' not found.",
        )

    return BankResponse(
        bank_id=str(row["bank_id"]),
        reflect_mission=row["reflect_mission"],
        retain_mission=row["retain_mission"],
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


@router.delete("/{bank_id}")
async def delete_bank(
    bank_id: str,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Delete a memory bank and all its associated mental models & documents."""
    with ctx.engine.connection() as conn:
        conn.execute("DELETE FROM hindsight_banks WHERE bank_id = ?;", (bank_id,))
        conn.execute("DELETE FROM hindsight_mental_models WHERE bank_id = ?;", (bank_id,))
        conn.execute("DELETE FROM hindsight_documents WHERE bank_id = ?;", (bank_id,))
    return {"ok": True, "deleted": True, "bank_id": bank_id}


# ---------------------------------------------------------------------------
# Mental Models Endpoints
# ---------------------------------------------------------------------------


@router.get("/{bank_id}/mental-models")
async def list_mental_models(
    bank_id: str,
    detail: str = Query("content", description="Detail level: 'content' or 'metadata'"),
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """List mental models for a bank, supporting pagination and detail projection."""
    with ctx.engine.connection() as conn:
        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM hindsight_mental_models WHERE bank_id = ?;",
            (bank_id,),
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            """
            SELECT id, bank_id, name, source_query, tags_json, max_tokens,
                   trigger_json, content, created_at, updated_at, last_refreshed_at
            FROM hindsight_mental_models
            WHERE bank_id = ?
            ORDER BY name ASC
            LIMIT ? OFFSET ?;
            """,
            (bank_id, limit, offset),
        ).fetchall()

    items: list[dict[str, Any]] = []
    for r in rows:
        tags = json.loads(r["tags_json"] or "[]")
        trigger = json.loads(r["trigger_json"] or "{}")
        content_val = str(r["content"]) if detail != "metadata" else ""
        items.append(
            {
                "id": str(r["id"]),
                "bank_id": str(r["bank_id"]),
                "name": str(r["name"]),
                "source_query": str(r["source_query"]),
                "tags": tags,
                "max_tokens": r["max_tokens"],
                "trigger": trigger,
                "content": content_val,
                "created_at": str(r["created_at"]),
                "updated_at": str(r["updated_at"]),
                "last_refreshed_at": r["last_refreshed_at"],
            }
        )

    return {"items": items, "total": total}


@router.post("/{bank_id}/mental-models", status_code=status.HTTP_201_CREATED)
async def create_mental_model(
    bank_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Create or upsert a mental model for a bank."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    name = str(body.get("name") or "").strip()
    if not name:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Field 'name' is required.",
        )
    source_query = str(body.get("source_query") or body.get("sourceQuery") or "").strip()
    if not source_query:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Field 'source_query' is required.",
        )

    model_id = str(body.get("id") or "").strip()
    if not model_id:
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
        model_id = slug or str(uuid.uuid4())[:8]

    tags_val = body.get("tags") or []
    if not isinstance(tags_val, list):
        tags_val = [str(tags_val)]
    tags_json = json.dumps(tags_val)

    max_tokens = body.get("max_tokens") or body.get("maxTokens")
    max_tokens_int = int(max_tokens) if max_tokens is not None else None

    trigger_val = body.get("trigger") or {}
    if not isinstance(trigger_val, dict):
        trigger_val = {}
    trigger_json = json.dumps(trigger_val)

    # Ensure bank row exists
    now_iso = datetime.now(timezone.utc).isoformat()
    with ctx.engine.connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO hindsight_banks (bank_id, reflect_mission, retain_mission, created_at, updated_at)
            VALUES (?, NULL, NULL, ?, ?);
            """,
            (bank_id, now_iso, now_iso),
        )

    # Synthesize initial content if available
    initial_content = _synthesize_mental_model_content(ctx, bank_id, source_query, tags_val)

    with ctx.engine.connection() as conn:
        conn.execute(
            """
            INSERT INTO hindsight_mental_models (
                id, bank_id, name, source_query, tags_json, max_tokens,
                trigger_json, content, created_at, updated_at, last_refreshed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(bank_id, id) DO UPDATE SET
                name = excluded.name,
                source_query = excluded.source_query,
                tags_json = excluded.tags_json,
                max_tokens = excluded.max_tokens,
                trigger_json = excluded.trigger_json,
                content = CASE WHEN excluded.content != ''
                    THEN excluded.content ELSE hindsight_mental_models.content END,
                updated_at = excluded.updated_at,
                last_refreshed_at = CASE WHEN excluded.content != ''
                    THEN excluded.last_refreshed_at ELSE hindsight_mental_models.last_refreshed_at END;
            """,
            (
                model_id,
                bank_id,
                name,
                source_query,
                tags_json,
                max_tokens_int,
                trigger_json,
                initial_content,
                now_iso,
                now_iso,
                now_iso if initial_content else None,
            ),
        )
        row = conn.execute(
            """
            SELECT id, bank_id, name, source_query, tags_json, max_tokens,
                   trigger_json, content, created_at, updated_at, last_refreshed_at
            FROM hindsight_mental_models
            WHERE bank_id = ? AND id = ?;
            """,
            (bank_id, model_id),
        ).fetchone()

    return {
        "id": str(row["id"]),
        "bank_id": str(row["bank_id"]),
        "name": str(row["name"]),
        "source_query": str(row["source_query"]),
        "tags": json.loads(row["tags_json"] or "[]"),
        "max_tokens": row["max_tokens"],
        "trigger": json.loads(row["trigger_json"] or "{}"),
        "content": str(row["content"]),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "last_refreshed_at": row["last_refreshed_at"],
    }


@router.get("/{bank_id}/mental-models/{model_id}")
async def get_mental_model(
    bank_id: str,
    model_id: str,
    detail: str = Query("content", description="Detail level: 'content' or 'metadata'"),
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Fetch a single mental model by id."""
    with ctx.engine.connection() as conn:
        row = conn.execute(
            """
            SELECT id, bank_id, name, source_query, tags_json, max_tokens,
                   trigger_json, content, created_at, updated_at, last_refreshed_at
            FROM hindsight_mental_models
            WHERE bank_id = ? AND id = ?;
            """,
            (bank_id, model_id),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Mental model '{model_id}' not found in bank '{bank_id}'.",
        )

    content_val = str(row["content"]) if detail != "metadata" else ""
    return {
        "id": str(row["id"]),
        "bank_id": str(row["bank_id"]),
        "name": str(row["name"]),
        "source_query": str(row["source_query"]),
        "tags": json.loads(row["tags_json"] or "[]"),
        "max_tokens": row["max_tokens"],
        "trigger": json.loads(row["trigger_json"] or "{}"),
        "content": content_val,
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
        "last_refreshed_at": row["last_refreshed_at"],
    }


@router.post("/{bank_id}/mental-models/{model_id}/refresh")
async def refresh_mental_model(
    bank_id: str,
    model_id: str,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Re-synthesize content for a mental model from current memory facts."""
    with ctx.engine.connection() as conn:
        row = conn.execute(
            """
            SELECT id, bank_id, name, source_query, tags_json, max_tokens,
                   trigger_json, content, created_at, updated_at, last_refreshed_at
            FROM hindsight_mental_models
            WHERE bank_id = ? AND id = ?;
            """,
            (bank_id, model_id),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Mental model '{model_id}' not found in bank '{bank_id}'.",
        )

    source_query = str(row["source_query"])
    tags = json.loads(row["tags_json"] or "[]")
    refreshed_content = _synthesize_mental_model_content(ctx, bank_id, source_query, tags)
    now_iso = datetime.now(timezone.utc).isoformat()

    with ctx.engine.connection() as conn:
        conn.execute(
            """
            UPDATE hindsight_mental_models
            SET content = ?, updated_at = ?, last_refreshed_at = ?
            WHERE bank_id = ? AND id = ?;
            """,
            (refreshed_content, now_iso, now_iso, bank_id, model_id),
        )

    return {
        "id": str(row["id"]),
        "bank_id": str(row["bank_id"]),
        "name": str(row["name"]),
        "source_query": source_query,
        "tags": tags,
        "max_tokens": row["max_tokens"],
        "trigger": json.loads(row["trigger_json"] or "{}"),
        "content": refreshed_content,
        "created_at": str(row["created_at"]),
        "updated_at": now_iso,
        "last_refreshed_at": now_iso,
    }


@router.delete("/{bank_id}/mental-models/{model_id}")
async def delete_mental_model(
    bank_id: str,
    model_id: str,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Delete a mental model."""
    with ctx.engine.connection() as conn:
        cur = conn.execute(
            "DELETE FROM hindsight_mental_models WHERE bank_id = ? AND id = ?;",
            (bank_id, model_id),
        )
        deleted = cur.rowcount > 0

    return {"ok": True, "deleted": deleted, "id": model_id, "bank_id": bank_id}


@router.get("/{bank_id}/mental-models/{model_id}/history")
async def get_mental_model_history(
    bank_id: str,
    model_id: str,
) -> dict[str, Any]:
    """Return version history for a mental model."""
    return {"items": [], "total": 0}


# ---------------------------------------------------------------------------
# Memories Retain & Recall Endpoints
# ---------------------------------------------------------------------------


def _project_for_bank(request: Request, bank_id: str) -> dict | None:
    """Use the reserved exact project ID form; ordinary bank names are literal."""
    if re.fullmatch(r"project:[0-9a-f]{32}", bank_id) is None:
        return None
    project = request.app.state.project_registry.get_by_id(bank_id)
    if project is None:
        raise HTTPException(404, "Unknown project ID.")
    if not project["available"] or not project["memory_scope"]:
        raise HTTPException(409, "Project root or memory scope is unavailable.")
    return project


def _memory_target(request: Request, bank_id: str, body: dict) -> tuple[str, str | None, dict | None]:
    project = _project_for_bank(request, bank_id)
    if project is None:
        return bank_id, None, None
    branch = body.get("git_branch")
    if branch is None:
        branch = resolve_git_context(project["root"]).git_branch
    elif not isinstance(branch, str) or not branch.strip():
        raise HTTPException(422, "git_branch must be a non-empty string.")
    return project["memory_scope"], branch.strip(), project


def _sensitive_retain_record(reason: str | None, categories: list[str] | tuple[str, ...]) -> dict[str, Any]:
    return {"retained": False, "reason": reason or REASON_SENSITIVE, "categories": list(categories)}


def _upsert_retained_document(
    ctx: CoreNGNServerContext,
    doc_id: Any,
    memory_scope: str,
    tags: list[Any],
    content: str,
    metadata: Any,
    now_iso: str,
) -> None:
    with ctx.engine.connection() as conn:
        conn.execute(
            """
            INSERT INTO hindsight_documents
                (id, bank_id, tags_json, content, metadata_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(bank_id, id) DO UPDATE SET
                tags_json = excluded.tags_json,
                content = excluded.content,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at;
            """,
            (
                str(doc_id),
                memory_scope,
                json.dumps(tags),
                content,
                json.dumps(metadata) if isinstance(metadata, dict) else "{}",
                now_iso,
                now_iso,
            ),
        )


@router.post("/{bank_id}/memories", status_code=status.HTTP_200_OK)
async def retain_memories(
    bank_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Ingest items / conversation turns / documents into CoreNGN memory tiers under bank scope."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    sensitive = ctx.sensitive
    if sensitive.enabled:
        for identity in (bank_id, body.get("git_branch")):
            verdict = sensitive.sanitize(identity, identity=True)
            if verdict.rejected:
                return {
                    "ok": False,
                    "status": "rejected",
                    "retained_count": 0,
                    "items": [_sensitive_retain_record(verdict.reason, verdict.categories)],
                }
    memory_scope, branch, project = _memory_target(request, bank_id, body)
    if sensitive.enabled:
        for identity in (memory_scope, branch):
            verdict = sensitive.sanitize(identity, identity=True)
            if verdict.rejected:
                return {
                    "ok": False,
                    "status": "rejected",
                    "retained_count": 0,
                    "items": [_sensitive_retain_record(verdict.reason, verdict.categories)],
                }

    items_raw = body.get("items")
    if items_raw is None:
        items_raw = [body] if "content" in body or "text" in body or "turns" in body else []
    elif not isinstance(items_raw, list):
        items_raw = [items_raw]

    document_tags = body.get("document_tags") or []
    if not isinstance(document_tags, list):
        document_tags = [str(document_tags)]

    retained_records: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    # Ensure bank exists
    with ctx.engine.connection() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO hindsight_banks (bank_id, reflect_mission, retain_mission, created_at, updated_at)
            VALUES (?, NULL, NULL, ?, ?);
            """,
            (memory_scope, now_iso, now_iso),
        )

    for item in items_raw:
        if isinstance(item, str):
            content = item.strip()
            item_tags = list(document_tags)
            doc_id = None
            metadata = {}
        elif isinstance(item, dict):
            content = str(item.get("content") or item.get("text") or item.get("task") or "").strip()
            item_tags = list(item.get("tags") or document_tags)
            doc_id = item.get("documentId") or item.get("document_id")
            metadata = item.get("metadata") or {}
        else:
            continue

        if not content:
            continue

        if sensitive.enabled:
            fields = (
                (str(doc_id) if doc_id else None, True),
                (content, False),
                (item_tags, False),
                (metadata, False),
            )
            results = [sensitive.sanitize(value, identity=identity) for value, identity in fields]
            rejected = next((result for result in results if result.rejected), None)
            if rejected is not None:
                retained_records.append(_sensitive_retain_record(rejected.reason, rejected.categories))
                continue
            _, content, item_tags, metadata = (result.value for result in results)
        elif doc_id:
            # Preserve the legacy write order when the filter is off.
            _upsert_retained_document(ctx, doc_id, memory_scope, item_tags, content, metadata, now_iso)

        # Ingest into CoreNGN via ctx.retain
        try:
            retain_req = MemoryRetainRequest(
                turns=[
                    ConversationTurn(
                        role="user",
                        content=content,
                        metadata=metadata if isinstance(metadata, dict) else {},
                    )
                ],
                task=content[:200],
                repo_identifier=memory_scope,
                git_branch=branch,
                tags=item_tags,
                auto_retain=True,
            )
            resp = ctx.retain(
                retain_req,
                exact_graph_scope=project is not None,
                graph_scope=project["graph_scope"] if project is not None else None,
            )
        except Exception:
            retained_records.append(
                {
                    "retained": False,
                    "error": "retention_failed",
                    **({"document_id": doc_id} if not sensitive.enabled else {}),
                }
            )
            continue
        if resp.reason in (REASON_SENSITIVE, REASON_KEY_AMBIGUOUS):
            retained_records.append(_sensitive_retain_record(resp.reason, resp.categories or []))
            continue
        record = {
            "retained": resp.retained,
            "record_id": resp.record_id,
            "tier": resp.tier,
            "mental_model": resp.mental_model.value,
            "document_id": doc_id,
        }
        if doc_id and sensitive.enabled:
            try:
                _upsert_retained_document(ctx, doc_id, memory_scope, item_tags, content, metadata, now_iso)
            except Exception:
                record.pop("document_id")
                record["document_error"] = "document_write_failed"
        retained_records.append(record)

    count = len(retained_records)
    batch_ok, batch_status = True, "retained"
    if sensitive.enabled:
        count = sum(item["retained"] is True for item in retained_records)
        batch_ok = bool(count)
        if not retained_records:
            batch_status = "empty"
        elif not count:
            batch_status = "rejected"
        elif count < len(retained_records) or any("document_error" in item for item in retained_records):
            batch_status = "partial"
    return {
        "ok": batch_ok,
        "status": batch_status,
        **({"bank_id": bank_id} if not any("categories" in item for item in retained_records) else {}),
        "retained_count": count,
        "items": retained_records,
    }


@router.post("/{bank_id}/memories/recall")
@router.post("/{bank_id}/recall")
async def recall_memories(
    bank_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Recall memories mapped to Hindsight results shape under bank scope."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}
    memory_scope, branch, project = _memory_target(request, bank_id, body)

    query = str(body.get("query") or body.get("q") or "").strip()
    if not query:
        return {"results": [], "memories": [], "total": 0, "bank_id": bank_id}

    max_tokens_val = body.get("max_tokens") or body.get("maxTokens") or RECALL_TOKEN_CEILING
    max_tokens = min(int(max_tokens_val), RECALL_TOKEN_CEILING)
    limit = max(1, int(body.get("limit") or 10))

    types_val = body.get("types")
    mm_filter: MentalModelType | None = None
    if isinstance(types_val, list):
        for t in types_val:
            tl = str(t).lower()
            if "pref" in tl:
                mm_filter = MentalModelType.USER_PREFERENCES
                break
            elif "conv" in tl or "rule" in tl:
                mm_filter = MentalModelType.PROJECT_CONVENTIONS
                break
            elif "dec" in tl or "fact" in tl:
                mm_filter = MentalModelType.PROJECT_DECISIONS
                break

    raw_icc = body.get("include_code_context", False)
    include_code_context = (
        raw_icc if isinstance(raw_icc, bool) else str(raw_icc).strip().lower() in {"1", "true", "yes"}
    )
    repo_hint = str(body.get("repo_identifier") or body.get("repo_hint") or "").strip() or None

    resp = ctx.recall(
        query=query,
        repo_identifier=memory_scope,
        git_branch=branch,
        mental_model_filter=mm_filter,
        max_tokens=max_tokens,
        limit=limit,
        include_code_context=include_code_context and (project is None or bool(project["graph_scope"])),
        code_context_repo=repo_hint if project is None else project["graph_scope"],
        exact_memory_scope=project is not None,
        require_query_evidence=True,
    )

    if (
        project is None
        and not resp.items
        and not resp.context_payload
        and bank_id != ctx.engine.git_context.repo_identifier
    ):
        resp_fallback = ctx.recall(
            query=query,
            repo_identifier=ctx.engine.git_context.repo_identifier,
            mental_model_filter=mm_filter,
            max_tokens=max_tokens,
            limit=limit,
            include_code_context=include_code_context,
            code_context_repo=repo_hint,
            require_query_evidence=True,
        )
        if resp_fallback.items:
            resp = resp_fallback

    results: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    for item in resp.items:
        mem_type = "fact"
        if item.mental_model == MentalModelType.USER_PREFERENCES:
            mem_type = "preference"
        elif item.mental_model == MentalModelType.PROJECT_CONVENTIONS:
            mem_type = "rule"
        elif item.mental_model == MentalModelType.PROJECT_DECISIONS:
            mem_type = "decision"

        # Defensive bound: ensure individual recalled memory never floods context
        text_val = str(item.content)
        if len(text_val) > 1200:
            text_val = text_val[:1197] + "..."

        results.append(
            {
                "id": str(item.id),
                "text": text_val,
                "type": mem_type,
                "score": round(item.score, 4),
                "mentioned_at": now_iso,
                "metadata": {
                    "tier": item.tier,
                    "pinned": item.pinned,
                    "key": item.key_or_task,
                    "mental_model": item.mental_model.value,
                },
            }
        )

    payload_out: dict[str, Any] = {
        "results": results,
        "memories": results,
        "total": len(results),
        "query": query,
        "bank_id": bank_id,
    }
    if include_code_context:
        payload_out["code_context"] = list(resp.code_context[:5])
    return payload_out


@router.get("/{bank_id}/memories/list")
async def list_memories(
    bank_id: str,
    type: str | None = Query(None),
    q: str | None = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Inspect retained memories stored under bank scope."""
    with ctx.engine.connection() as conn:
        count_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM declarative_facts WHERE repo_identifier = ?;",
            (bank_id,),
        ).fetchone()
        total = int(count_row["cnt"]) if count_row else 0

        rows = conn.execute(
            """
            SELECT id, repo_identifier, git_branch, category, key, value_json,
                   memory_type, pinned, updated_at
            FROM declarative_facts
            WHERE repo_identifier = ?
            ORDER BY updated_at DESC, id DESC
            LIMIT ? OFFSET ?;
            """,
            (bank_id, limit, offset),
        ).fetchall()

    items = [
        {
            "id": str(r["id"]),
            "text": f"{r['key']}: {r['value_json']}",
            "type": str(r["memory_type"]).lower(),
            "category": str(r["category"]),
            "pinned": bool(r["pinned"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]
    return {"items": items, "total": total}


@router.post("/{bank_id}/reflect")
async def reflect(
    bank_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Synthesize memories matching query / context into reflection text."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    query = str(body.get("query") or body.get("context") or "").strip()
    if not query:
        return {"text": "No relevant information found to reflect on.", "summary": "", "bank_id": bank_id}

    resp = ctx.recall(
        query=query,
        repo_identifier=bank_id,
        limit=8,
        max_tokens=600,
    )
    if not resp.items and bank_id != ctx.engine.git_context.repo_identifier:
        resp = ctx.recall(
            query=query,
            repo_identifier=ctx.engine.git_context.repo_identifier,
            limit=8,
            max_tokens=600,
        )

    bullet_lines: list[str] = []
    seen: set[str] = set()
    for item in resp.items:
        text = str(item.content).strip()
        if text and text not in seen:
            seen.add(text)
            bullet_lines.append(f"- {text}")

    synthesis = "\n".join(bullet_lines) if bullet_lines else "No relevant information found to reflect on."
    return {
        "text": synthesis,
        "summary": synthesis,
        "bank_id": bank_id,
    }


# ---------------------------------------------------------------------------
# Document CRUD Endpoints
# ---------------------------------------------------------------------------


@router.get("/{bank_id}/documents")
async def list_documents(
    bank_id: str,
    request: Request,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """List retained documents under bank scope."""
    project = _project_for_bank(request, bank_id)
    scope = project["memory_scope"] if project is not None else bank_id
    with ctx.engine.connection() as conn:
        total_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM hindsight_documents WHERE bank_id = ?;",
            (scope,),
        ).fetchone()
        total = int(total_row["cnt"]) if total_row else 0

        rows = conn.execute(
            """
            SELECT id, bank_id, tags_json, content, metadata_json, created_at, updated_at
            FROM hindsight_documents
            WHERE bank_id = ?
            ORDER BY updated_at DESC
            LIMIT ? OFFSET ?;
            """,
            (scope, limit, offset),
        ).fetchall()

    items = [
        {
            "id": str(r["id"]),
            "bank_id": bank_id,
            "tags": json.loads(r["tags_json"] or "[]"),
            "content": str(r["content"]),
            "metadata": json.loads(r["metadata_json"] or "{}"),
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]
    return {"items": items, "total": total}


@router.get("/{bank_id}/documents/{doc_id}")
async def get_document(
    bank_id: str,
    doc_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Fetch a document by id."""
    project = _project_for_bank(request, bank_id)
    scope = project["memory_scope"] if project is not None else bank_id
    with ctx.engine.connection() as conn:
        row = conn.execute(
            """
            SELECT id, bank_id, tags_json, content, metadata_json, created_at, updated_at
            FROM hindsight_documents
            WHERE bank_id = ? AND id = ?;
            """,
            (scope, doc_id),
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{doc_id}' not found in bank '{bank_id}'.",
        )

    return {
        "id": str(row["id"]),
        "bank_id": bank_id,
        "tags": json.loads(row["tags_json"] or "[]"),
        "content": str(row["content"]),
        "metadata": json.loads(row["metadata_json"] or "{}"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


@router.patch("/{bank_id}/documents/{doc_id}")
async def update_document(
    bank_id: str,
    doc_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Update document tags, filtering new input before any database write."""
    sensitive = ctx.sensitive
    if sensitive.enabled:
        for identity in (bank_id, doc_id):
            verdict = sensitive.sanitize(identity, identity=True)
            if verdict.rejected:
                raise HTTPException(422, _sensitive_retain_record(verdict.reason, verdict.categories))
    try:
        body = await request.json()
    except Exception:
        body = {}
    if not isinstance(body, dict):
        body = {}

    tags = body.get("tags")
    if sensitive.enabled and isinstance(tags, list):
        verdict = sensitive.sanitize(tags)
        if verdict.rejected:
            raise HTTPException(422, _sensitive_retain_record(verdict.reason, verdict.categories))
        tags = verdict.value
    now_iso = datetime.now(timezone.utc).isoformat()
    project = _project_for_bank(request, bank_id)
    scope = project["memory_scope"] if project is not None else bank_id
    if sensitive.enabled and project is not None:
        verdict = sensitive.sanitize(scope, identity=True)
        if verdict.rejected:
            raise HTTPException(422, _sensitive_retain_record(verdict.reason, verdict.categories))
    with ctx.engine.connection() as conn:
        row = conn.execute(
            "SELECT id, tags_json FROM hindsight_documents WHERE bank_id = ? AND id = ?;",
            (scope, doc_id),
        ).fetchone()
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{doc_id}' not found.",
            )
        new_tags = tags if isinstance(tags, list) else json.loads(row["tags_json"] or "[]")
        conn.execute(
            "UPDATE hindsight_documents SET tags_json = ?, updated_at = ? WHERE bank_id = ? AND id = ?;",
            (json.dumps(new_tags), now_iso, scope, doc_id),
        )

    return {"ok": True, "id": doc_id, "bank_id": bank_id, "tags": new_tags}


@router.delete("/{bank_id}/documents/{doc_id}")
async def delete_document(
    bank_id: str,
    doc_id: str,
    request: Request,
    ctx: CoreNGNServerContext = Depends(get_ctx),
) -> dict[str, Any]:
    """Delete a document."""
    project = _project_for_bank(request, bank_id)
    scope = project["memory_scope"] if project is not None else bank_id
    with ctx.engine.connection() as conn:
        cur = conn.execute(
            "DELETE FROM hindsight_documents WHERE bank_id = ? AND id = ?;",
            (scope, doc_id),
        )
        deleted = cur.rowcount > 0

    return {"ok": True, "deleted": deleted, "id": doc_id, "bank_id": bank_id}
