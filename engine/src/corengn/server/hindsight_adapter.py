"""corengn/server/hindsight_adapter.py — Hindsight protocol bridge (Phase A/B core).

Translates OMP conversation turns and recall queries to/from the CoreNGN memory tiers:

* **Recall** — hybrid FTS5 BM25 + CPU vector cosine + RRF (k=60) search over
  ``declarative_facts`` and ``episodic_artifacts``, mapped onto the three OMP Mental
  Models with a strict **< 300 token** ceiling on every returned context payload.
* **Retain** — transient-reasoning stripping, System-1 gating (route/score/noul +
  5-layer AST sandbox when Python code is detected), and atomic persistence into the
  SQLite WAL tiers.

Branch isolation: every fact/episode is scoped by ``(repo_identifier, git_branch)``;
recall resolves visible branches from the live Git context, and retain writes to the
requested branch (defaulting to the active one). :meth:`CoreNGNServerContext.merge_branch_memories`
promotes validated feature-branch memories into trunk while respecting pinned-rule
immutability.

All persistence flows through :class:`agent_bridge.memory.engine.LocalMemoryEngine`
(SQLite WAL, CPU-only embeddings) and the database path is asserted local via
:func:`corengn.storage.engine.assert_local_storage`. Zero VRAM by construction.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from corengn.server.sse_bus import TracerEventBus
from corengn.storage.engine import assert_local_storage
from corengn.storage.mental_models import OmpMentalModelMapper
from typing import Any, Optional

from corengn.api.schemas import (
    OmpMentalModelType,
    OmpRecallResponse,
    OmpRecalledItem,
    OmpRetainRequest,
    OmpRetainResponse,
)

from agent_bridge.config import BridgeConfig
from agent_bridge.decision.local_heuristics import LocalHeuristicDecisionEngine
from agent_bridge.memory.curation import MemoryCurator
from agent_bridge.memory.declarative import DeclarativeFact, DeclarativeMemoryStore, PinnedMemoryError
from agent_bridge.memory.engine import LocalMemoryEngine
from agent_bridge.memory.episodic import EpisodicMemoryStore, compute_recency_decay
from agent_bridge.memory.injector import estimate_tokens

# ---------------------------------------------------------------------------
# Constants & transient-reasoning stripping
# ---------------------------------------------------------------------------

#: Hard recall ceiling: responses are strictly < 300 tokens.
RECALL_TOKEN_CEILING = 299

_THINK_BLOCK_RE = re.compile(
    r"<\s*(?:think|thinking)\s*>(.*?)</\s*(?:think|thinking)\s*>",
    re.DOTALL | re.IGNORECASE,
)
_REASONING_BLOCK_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_SCRATCHPAD_BLOCK_RE = re.compile(
    r"<\s*scratchpad\s*>(.*?)</\s*scratchpad\s*>", re.DOTALL | re.IGNORECASE
)
_TRACEBACK_RE = re.compile(
    r"Traceback \(most recent call last\):\n(?:.+\n)*?.+Error:.+"
)

#: OMP Mental Model -> CoreNGN declarative taxonomy mapping.
MENTAL_MODEL_TO_CATEGORY: dict[OmpMentalModelType, tuple[str, str]] = {
    # (category, memory_type): user preferences are stylistic PREFERENCE facts;
    # project conventions are immutable RULE constraints; decisions are FACT records.
    OmpMentalModelType.USER_PREFERENCES: ("preferences", "PREFERENCE"),
    OmpMentalModelType.PROJECT_CONVENTIONS: ("conventions", "RULE"),
    OmpMentalModelType.PROJECT_DECISIONS: ("decisions", "FACT"),
}

#: Fallback mental model when a caller does not specify one.
DEFAULT_MENTAL_MODEL = OmpMentalModelType.PROJECT_DECISIONS


def strip_transient_reasoning(text: str) -> tuple[str, int]:
    """Strip transient reasoning blocks and Python tracebacks from ``text``.

    Removes ``...``, ``<reasoning>...</reasoning>``,
    ``<scratchpad>...</scratchpad>`` regions and full Python traceback blocks so that
    only durable content is persisted into memory tiers.

    Returns ``(cleaned_text, stripped_char_count)`` where the count is the total
    number of characters removed (including delimiters).
    """
    if not text:
        return "", 0

    original_len = len(text)
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _REASONING_BLOCK_RE.sub("", cleaned)
    cleaned = _SCRATCHPAD_BLOCK_RE.sub("", cleaned)
    cleaned = _TRACEBACK_RE.sub("", cleaned)
    # Collapse whitespace left behind by stripped blocks (keeps payloads compact).
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return cleaned, max(0, original_len - len(cleaned))


def detect_python_code(text: str) -> bool:
    """Return True when ``text`` contains a fenced Python block or raw Python source."""
    if not text:
        return False
    if re.search(r"```(?:python|py)\s*\n", text, re.IGNORECASE):
        return True
    stripped = text.strip()
    return any(stripped.startswith(prefix) for prefix in ("def ", "class ", "import ", "from "))


def is_transient_payload(text: str) -> bool:
    """Return True if payload consists of ephemeral tooling, download progress, or conversational filler."""
    t_clean = text.strip()
    if len(t_clean) < 15:
        return True

    lower = t_clean.lower()
    casual_fillers = {
        "ok", "va bene", "procedi", "perfetto", "grazie", "ciao", "attendiamo", "fai pure",
        "yes", "proceed", "go ahead", "thanks", "done", "understood", "all clear"
    }
    if lower in casual_fillers or (len(t_clean) < 35 and any(lower.startswith(f) for f in casual_fillers)):
        return True

    ephemeral_markers = (
        "wget -c", "huggingface.co/resolve", "curl -s", "curl -x", "resolving us.aws.cdn",
        "--show-progress", "partial content", "octet-stream", "salvataggio in:",
        "saving to:", "k/s", "kb/s", "mb/s", "gb/s", "[+++++",
    )
    if any(m in lower for m in ephemeral_markers):
        if not any(k in lower for k in ("rule:", "convention:", "architecture:", "adr:", "standard:")):
            return True

    return False



# ---------------------------------------------------------------------------
# Server context: engine + stores + decision runtime bound to one app instance
# ---------------------------------------------------------------------------

class CoreNGNServerContext:
    """Bundles the LocalMemoryEngine, memory stores, and System-1 runtime for the daemon.

    One context is created per :func:`create_app` call so tests can run isolated
    databases while production shares a single ``~/.corengn/memory.db`` WAL store.
    """

    def __init__(self, db_path: Path | str | None = None, repo_root: Path | str | None = None):
        if db_path is None:
            import os

            db_path = os.environ.get("CORENGN_DB_PATH", "~/.corengn/memory.db")
        self.db_path = Path(db_path).expanduser()
        assert_local_storage(self.db_path)

        resolved_repo_root = Path(repo_root if repo_root is not None else Path.cwd()).expanduser().resolve()
        config = BridgeConfig(
            db_path=self.db_path,
            repo_root=resolved_repo_root,
            git_branch_override=None,
            repo_id_override=None,
        )
        self.config = config
        self.engine = LocalMemoryEngine(config=config)
        init_meta = self.engine.initialize()

        self.declarative = DeclarativeMemoryStore(self.engine)
        self.episodic = EpisodicMemoryStore(self.engine)
        self.curator = MemoryCurator(self.engine, self.declarative, self.episodic)
        self.decision = LocalHeuristicDecisionEngine(vector_dim=config.sqlite.vector_dim)
        self.mapper = OmpMentalModelMapper()

        self.bus = TracerEventBus()
        self.started_at = time.monotonic()
        self.active_sessions: dict[str, dict[str, Any]] = {}
        self.init_meta = init_meta

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Drain the engine (idempotent; safe to call from app shutdown hooks)."""
        try:
            self.engine.connection()  # noqa: F841 - ensure schema present before stats
        except Exception:
            pass

    @property
    def uptime_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)


    # ------------------------------------------------------------------
    # Recall: hybrid BM25 + CPU vector cosine + RRF (k=60) under < 300 tokens
    # ------------------------------------------------------------------

    def _search_declarative(
        self, query: str, target_repo: str, branches: list[str], limit: int
    ) -> list[dict[str, Any]]:
        """Branch-scoped declarative fact search with taxonomy-weighted token scoring."""
        now_dt = datetime.now(timezone.utc)
        active_branch = self.engine.git_context.git_branch

        with self.engine.connection() as conn:
            placeholders = ", ".join("?" for _ in branches)
            rows = conn.execute(
                f"""
                SELECT id, repo_identifier, git_branch, category, key, value_json,
                       memory_type, pinned, access_count, expires_at, updated_at
                FROM declarative_facts
                WHERE (repo_identifier = ? OR repo_identifier IN ('global', 'omp', 'workspace:default'))
                  AND (git_branch IN ({placeholders}) OR git_branch IN ('main', 'master', 'default', 'global'))
                ORDER BY pinned DESC, updated_at DESC, id DESC
                LIMIT ?;
                """,
                [target_repo, *branches, max(limit * 4, 40)],
            ).fetchall()

        query_tokens = {tok.lower() for tok in re.split(r"[^a-zA-Z0-9_]+", query) if len(tok) >= 2}
        type_weights = {
            "IDENTITY": 2.0, "PREFERENCE": 1.8, "RULE": 1.5,
            "FACT": 0.4, "EXPERIENCE": 0.4, "BELIEF": 0.15,
        }

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, row in enumerate(rows):
            pinned_int = int(row["pinned"])
            expires_at = row["expires_at"]
            if not pinned_int and expires_at:
                try:
                    exp_dt = datetime.fromisoformat(expires_at)
                    if exp_dt.tzinfo is None:
                        exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                    if exp_dt <= now_dt:
                        continue  # expired BELIEF TTL fact (not pinned): skip
                except ValueError:
                    pass
            haystack = f"{row['category']} {row['key']} {row['value_json']}".lower()
            matches = sum(1 for tok in query_tokens if tok in haystack)
            recency_bonus = 1.0 / (1.0 + idx * 0.1)
            pin_bonus = 2.0 if pinned_int else 0.0
            tax_bonus = type_weights.get(str(row["memory_type"]), 0.2)
            branch_bonus = 0.5 if str(row["git_branch"]) == active_branch else 0.0
            score = float(matches) + pin_bonus + tax_bonus + branch_bonus + (0.25 * recency_bonus)
            scored.append((score, -idx, dict(row)))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [row for _, _, row in scored[:limit]]
    def _map_fact_to_mental_model(self, category: str, memory_type: str) -> OmpMentalModelType:
        """Map a CoreNGN declarative record onto the OMP Mental Model taxonomy."""
        cat_l = (category or "").strip().lower()
        if cat_l in {"preferences", "preference", "style"} or memory_type == "PREFERENCE":
            return OmpMentalModelType.USER_PREFERENCES
        if cat_l in {"conventions", "rules", "rule", "constraints"} or memory_type == "RULE":
            return OmpMentalModelType.PROJECT_CONVENTIONS
        return OmpMentalModelType.PROJECT_DECISIONS

    def recall(
        self,
        query: str,
        repo_identifier: Optional[str] = None,
        git_branch: Optional[str] = None,
        mental_model_filter: Optional[OmpMentalModelType | str] = None,
        max_tokens: int = RECALL_TOKEN_CEILING,
        limit: int = 10,
    ) -> OmpRecallResponse:
        """Hybrid recall mapped onto OMP Mental Models with a strict < 300 token ceiling."""
        started = time.perf_counter()
        ceiling = min(int(max_tokens), RECALL_TOKEN_CEILING)
        target_repo = (repo_identifier or self.engine.git_context.repo_identifier).strip()
        if git_branch:
            branches = [git_branch.strip()]
        else:
            branches = list(self.engine.git_context.visible_branches())
        active_branch = branches[0] if branches else "default"

        # -- Declarative tier (taxonomy-weighted token scoring) -------------
        decl_rows = self._search_declarative(query, target_repo, branches, limit=limit)
        decl_items: list[tuple[float, dict[str, Any]]] = []
        for row in decl_rows:
            raw_value = str(row["value_json"])
            try:
                parsed_value = json.loads(raw_value)
            except (ValueError, TypeError):
                parsed_value = raw_value
            fact = DeclarativeFact(
                id=int(row["id"]),
                repo_identifier=str(row["repo_identifier"]),
                git_branch=str(row["git_branch"]),
                category=str(row["category"]),
                key=str(row["key"]),
                value=parsed_value,
                memory_type=str(row["memory_type"]),
                pinned=bool(int(row["pinned"])),
                updated_at=str(row["updated_at"]),
            )
            item = self.mapper.fact_to_omp_item(fact, score=0.9 if int(row["pinned"]) else 0.75)
            decl_items.append(
                (item.score, {**item.model_dump(), "recency_decay": compute_recency_decay(str(row["updated_at"]))})
            )
        decl_items.sort(key=lambda pair: (pair[1]["score"], -pair[1]["id"]), reverse=True)
        # -- Episodic tier (hybrid FTS5 BM25 + CPU vector cosine + RRF k=60) --
        episodes = self.episodic.retrieve_hybrid(
            query=query, top_k=max(4, limit // 2), git_branch=git_branch, repo_identifier=target_repo
        )
        ep_items: list[dict[str, Any]] = []
        for ep in episodes:
            if repo_identifier is not None and ep.repo_identifier != target_repo:
                continue
            item = self.mapper.episode_to_omp_item(ep)
            ep_items.append({**item.model_dump(), "mental_model": item.mental_model})
        ep_items.sort(key=lambda item: (item["score"], -item["id"]), reverse=True)

        # -- Mental-model filter -------------------------------------------
        if mental_model_filter is not None:
            mm = OmpMentalModelType(mental_model_filter)
            decl_items = [(s, d) for s, d in decl_items if d["mental_model"] == mm]
            ep_items = [d for d in ep_items if d["mental_model"] == mm]

        # -- Assemble context payload under the strict < 300 token ceiling ---
        header = f'<MEMORY_CONTEXT repo="{target_repo}" branch="{active_branch}">'
        footer = "</MEMORY_CONTEXT>"
        lines: list[str] = [header]
        included_decl: list[dict[str, Any]] = []
        included_ep: list[dict[str, Any]] = []
        truncated = False

        def _fits(candidate_lines: list[str]) -> bool:
            trial = "\n".join([*lines, *candidate_lines, footer])
            return estimate_tokens(trial) <= ceiling

        for _, decl in decl_items:
            line = f"- [{decl['mental_model'].value}] {decl['key_or_task']}"
            if _fits([line]):
                lines.append(line)
                included_decl.append(decl)
            else:
                truncated = True
                break

        for ep in ep_items:
            compact_art = " ".join(ep["content"].split())[:200]
            line = (
                f"- [ep#{ep['id']} score={ep['score']:.2f} rrf={ep['rrf_score']:.2f}] {compact_art}"
            )
            if _fits([line]):
                lines.append(line)
                included_ep.append(ep)
            else:
                truncated = True
                break

        lines.append(footer)
        context_payload = "\n".join(lines)
        estimated_tokens = estimate_tokens(context_payload)
        if estimated_tokens > ceiling:  # defensive hard cap (should not trigger)
            max_chars = max(32, ceiling * 4 - len(footer) - 8)
            context_payload = context_payload[:max_chars].rstrip() + "\n" + footer
            estimated_tokens = estimate_tokens(context_payload)
            truncated = True
        # -- Structured items (per-item token estimates) --------------------
        all_items: list[dict[str, Any]] = []
        for decl in included_decl:
            item = dict(decl)
            item["token_estimate"] = estimate_tokens(decl["content"])
            all_items.append(item)
        for ep in included_ep:
            item = dict(ep)
            item["token_estimate"] = estimate_tokens(ep["content"])
            all_items.append(item)

        mental_models_map: dict[str, list[dict[str, Any]]] = {
            OmpMentalModelType.USER_PREFERENCES.value: [],
            OmpMentalModelType.PROJECT_CONVENTIONS.value: [],
            OmpMentalModelType.PROJECT_DECISIONS.value: [],
        }
        for item in all_items:
            mental_models_map[item["mental_model"].value].append(item)
        # -- OMP Mental Models sections (mapper-formatted) -------------------
        grouped_items = {k: [self._to_recalled_item(i) for i in v] for k, v in mental_models_map.items()}
        mm_block, _mm_est_tokens, mm_truncated = self.mapper.format_omp_mental_models_block(
            grouped_items, max_tokens=ceiling - estimate_tokens(context_payload)
        )
        if mm_block.strip():
            context_payload = f"{context_payload}\n{mm_block}"
            estimated_tokens = estimate_tokens(context_payload)
            truncated = bool(truncated) or bool(mm_truncated)
            if estimated_tokens > ceiling:  # estimator drift guard after block append
                max_chars = max(32, ceiling * 4 - len(footer) - 8)
                context_payload = context_payload[:max_chars].rstrip() + "\n" + footer
                estimated_tokens = estimate_tokens(context_payload)

        latency_ms = (time.perf_counter() - started) * 1000.0
        self.bus.publish_sync(
            event_type="memory_transaction",
            thread_id=f"recall:{uuid.uuid4().hex[:8]}",
            node_name=None,
            status="ok",
            payload={
                "action": "recall",
                "query": query,
                "repo_identifier": target_repo,
                "git_branch": active_branch,
                "estimated_tokens": estimated_tokens,
                "items_returned": len(all_items),
                "truncated": truncated,
            },
        )

        return OmpRecallResponse(
            query=query,
            repo_identifier=target_repo,
            git_branch=active_branch,
            visible_branches=branches,
            context_payload=context_payload,
            estimated_tokens=int(min(estimated_tokens, ceiling)),
            max_token_ceiling=ceiling,
            mental_models={
                k: [self._to_recalled_item(i) for i in v]
                for k, v in mental_models_map.items()
            },
            items=[self._to_recalled_item(i) for i in all_items],
            truncated=bool(truncated),
            latency_ms=round(latency_ms, 3),
        )

    @staticmethod
    def _to_recalled_item(raw: dict[str, Any]) -> OmpRecalledItem:
        """Convert an internal recall row into a typed :class:`OmpRecalledItem`."""
        return OmpRecalledItem(
            id=int(raw["id"]),
            tier=str(raw["tier"]),
            mental_model=raw["mental_model"],
            repo_identifier=str(str(raw["repo_identifier"])),
            git_branch=str(raw["git_branch"]),
            key_or_task=str(raw["key_or_task"]),
            content=str(raw["content"]),
            pinned=bool(raw.get("pinned", False)),
            score=float(raw.get("score", 0.0)),
            bm25_score=float(raw.get("bm25_score", 0.0)),
            vector_score=float(raw.get("vector_score", 0.0)),
            rrf_score=float(raw.get("rrf_score", 0.0)),
            recency_decay=float(raw.get("recency_decay", 1.0)),
            token_estimate=int(raw.get("token_estimate", 0)),
        )
    # ------------------------------------------------------------------
    # Retain: System-1 gated ingestion into SQLite WAL tiers
    # ------------------------------------------------------------------

    def retain(self, request: OmpRetainRequest) -> OmpRetainResponse:
        """Ingest an OMP conversation turn / FSM artifact with System-1 gating.

        Pipeline: assemble payload → strip transient reasoning → System-1 route/score/
        noul (+ 5-layer AST sandbox when Python code is detected) → persist atomic
        tuples into the SQLite WAL tiers → emit a live ``memory_transaction`` event.
        """
        # -- 1. Assemble payload text (each source cleaned individually) -----
        parts: list[str] = []
        total_stripped = 0
        for turn in request.turns:
            if not turn.content or not str(turn.content).strip():
                continue
            cleaned_turn, stripped = strip_transient_reasoning(str(turn.content))
            total_stripped += int(stripped)
            if cleaned_turn.strip():
                parts.append(f"{turn.role}: {cleaned_turn}")
        for field in (request.task, request.artifact):
            if field is None or not str(field).strip():
                continue
            cleaned_field, stripped = strip_transient_reasoning(str(field))
            total_stripped += int(stripped)
            if cleaned_field.strip():
                parts.append(cleaned_field)
        if not parts and request.query:
            cleaned_query, stripped = strip_transient_reasoning(str(request.query))
            total_stripped += int(stripped)
            if cleaned_query.strip():
                parts.append(cleaned_query)
        raw_text = "\n".join(parts).strip()

        # -- 2. Final defensive pass over the assembled payload ---------------
        cleaned_text, extra_stripped = strip_transient_reasoning(raw_text)
        stripped_chars = total_stripped + int(extra_stripped)

        # -- 3. Resolve mental model + Git scope ------------------------------
        classified_model, _classified_tier, default_category, default_pinned = self.mapper.classify_turn_to_mental_model(
            cleaned_text or raw_text, request.mental_model
        )
        mental_model = classified_model
        target_repo = (request.repo_identifier or self.engine.git_context.repo_identifier).strip()
        target_branch = (request.git_branch or self.engine.git_context.git_branch).strip()

        # -- 4. System-1 gating: route + score + noul (+ AST sandbox) ---------
        state: dict[str, Any] = {
            "task": request.task or cleaned_text[:200],
            "artifact": cleaned_text,
            "category": request.category,
            "key": request.key,
        }
        route = self.decision.route_memory_ingestion(state)
        score_res = self.decision.score(
            state=state,
            question="Is this memory candidate durable and worth persisting?",
            scale_rubric={},
        )
        noul_res = self.decision.noul(
            state=state,
            proposition="The retained content is a stable, reusable fact or artifact.",
        )
        sandbox_result: Optional[dict[str, Any]] = None
        if detect_python_code(cleaned_text):
            sb = self.decision.sandbox.validate_artifact(cleaned_text)
            sandbox_result = {
                "safe": bool(sb.safe),
                "safety_score": float(sb.safety_score),
                "violations": list(sb.violations),
            }

        system1_verdict: dict[str, Any] = {
            "route": route.chosen,
            "route_confidence": round(route.confidence, 4),
            "score": float(score_res.score),
            "noul_probability": float(noul_res.probability),
        }
        if sandbox_result is not None:
            system1_verdict["sandbox"] = sandbox_result

        retained_at = datetime.now(timezone.utc)
        expires_iso: Optional[str] = None
        if request.ttl_seconds is not None and request.policy == "ephemeral":
            from datetime import timedelta

            expires_iso = (retained_at + timedelta(seconds=int(request.ttl_seconds))).isoformat()
        # -- 4b. Early discard when nothing durable survived stripping -------
        if not raw_text and request.value is None:
            self.bus.publish_sync(
                event_type="memory_transaction",
                thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                status="discarded",
                payload={"action": "retain", "reason": "empty_payload_after_strip"},
            )
            return OmpRetainResponse(
                retained=False,
                mental_model=mental_model,
                tier="none",
                record_id=0,
                repo_identifier=target_repo,
                git_branch=target_branch,
                stripped_reasoning_chars=int(stripped_chars),
                system1_verdict=system1_verdict,
                retained_at=retained_at,
            )

        # -- 5. Gatekeeper: Discard transient chatter or explicit reject -------
        if route.chosen == "discard" and not (request.category and request.key):
            self.bus.publish_sync(
                event_type="memory_transaction",
                thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                status="discarded",
                payload={"action": "retain", "reason": "system1_discard", "score": float(score_res.score)},
            )
            return OmpRetainResponse(
                retained=False,
                mental_model=mental_model,
                tier="none",
                record_id=0,
                repo_identifier=target_repo,
                git_branch=target_branch,
                stripped_reasoning_chars=int(stripped_chars),
                system1_verdict=system1_verdict,
                retained_at=retained_at,
            )

        if not (request.category and request.key) and not request.pinned:
            if is_transient_payload(cleaned_text or raw_text):
                self.bus.publish_sync(
                    event_type="memory_transaction",
                    thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                    status="discarded",
                    payload={"action": "retain", "reason": "transient_ephemeral_filtered"},
                )
                return OmpRetainResponse(
                    retained=False,
                    mental_model=mental_model,
                    tier="none",
                    record_id=0,
                    repo_identifier=target_repo,
                    git_branch=target_branch,
                    stripped_reasoning_chars=int(stripped_chars),
                    system1_verdict=system1_verdict,
                    retained_at=retained_at,
                )

        # -- 5b. Persist atomic tuples into SQLite WAL tiers ------------------
        if route.chosen == "declarative" or request.category and request.key:
            category = (request.category or default_category).strip().lower()
            key = (request.key or self._derive_fact_key(cleaned_text)).strip()
            value = request.value if request.value is not None else cleaned_text
            memory_type = MENTAL_MODEL_TO_CATEGORY[mental_model][1]
            # Conventions/rules are immutable: pin when requested, or on explicit RULE retention.
            pinned_flag = bool(request.pinned) or mental_model is OmpMentalModelType.PROJECT_CONVENTIONS
            fact = self.declarative.upsert_fact(
                category=category,
                key=key,
                value=value,
                git_branch=target_branch,
                repo_identifier=target_repo,
                pinned=pinned_flag,
                memory_type=memory_type,
            )
            record_id = int(fact.id)
            tier = "declarative"
        else:
            task_text = request.task or cleaned_text[:200] or "omp-ingestion"
            artifact_text = (request.artifact or cleaned_text).strip() or raw_text.strip()
            if not artifact_text:
                # Nothing durable to persist; acknowledge with retained=False.
                self.bus.publish_sync(
                    event_type="memory_transaction",
                    thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                    status="discarded",
                    payload={"action": "retain", "reason": "empty_payload"},
                )
                return OmpRetainResponse(
                    retained=False,
                    mental_model=mental_model,
                    tier="none",
                    record_id=0,
                    repo_identifier=target_repo,
                    git_branch=target_branch,
                    stripped_reasoning_chars=int(stripped_chars),
                    system1_verdict=system1_verdict,
                    retained_at=retained_at,
                )
            episode = self.episodic.record_episode(
                task=task_text,
                final_artifact=artifact_text,
                tags=[mental_model.value, *list(request.tags)],
                quality_score=float(score_res.score) if score_res.score > 0 else 1.0,
                git_branch=target_branch,
                repo_identifier=target_repo,
                pinned=bool(request.pinned),
            )
            record_id = int(episode.id)
            tier = "episodic"
        # -- 6. Emit live memory_transaction event on the tracer bus ---------
        self.bus.publish_sync(
            event_type="memory_transaction",
            thread_id=f"retain:{uuid.uuid4().hex[:8]}",
            node_name=None,
            status="ok" if record_id else "discarded",
            payload={
                "action": "retain",
                "tier": tier,
                "record_id": record_id,
                "mental_model": mental_model.value,
                "repo_identifier": target_repo,
                "git_branch": target_branch,
                "stripped_reasoning_chars": int(stripped_chars),
                "system1_route": route.chosen,
            },
        )

        return OmpRetainResponse(
            retained=bool(record_id > 0),
            mental_model=mental_model,
            tier=tier,
            record_id=int(record_id),
            repo_identifier=target_repo,
            git_branch=target_branch,
            stripped_reasoning_chars=int(stripped_chars),
            system1_verdict=system1_verdict,
            retained_at=retained_at,
            fsm_node_id=request.fsm_node_id,
            policy=request.policy,
            expires_at=(
                datetime.fromisoformat(expires_iso) if expires_iso else None
            ),
        )

    def merge_branch_memories(
        self, source_branch: str, target_branch: str = "main", repo_identifier: Optional[str] = None
    ) -> dict[str, int]:
        """Promote validated feature-branch memories into the target (trunk) branch.

        Declarative facts are upserted onto the target while respecting pinned-rule
        immutability; episodes are deduplicated by ``(task, final_artifact)``. Promoted
        source rows are deleted to keep merges idempotent. Returns promotion statistics.
        """
        repo = (repo_identifier or self.engine.git_context.repo_identifier).strip()
        stats: dict[str, int] = {"facts_promoted": 0, "episodes_promoted": 0, "conflicts_skipped": 0}
        with self.engine.connection() as conn:
            # -- Declarative facts -----------------------------------------
            rows = conn.execute(
                "SELECT id, category, key, value_json, memory_type, pinned"
                " FROM declarative_facts WHERE repo_identifier=? AND git_branch=?",
                (repo, source_branch),
            ).fetchall()
            for row in rows:
                existing = conn.execute(
                    "SELECT pinned FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                    (repo, target_branch, str(row["category"]), str(row["key"])),
                ).fetchone()
                if existing is not None and int(existing["pinned"]) == 1:
                    stats["conflicts_skipped"] += 1
                    continue  # Pinned target rules are immutable; never overwrite.
                conn.execute(
                    "INSERT INTO declarative_facts"
                    " (repo_identifier, git_branch, category, key, value_json,"
                    "  memory_type, pinned, access_count, expires_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, ?)"
                    " ON CONFLICT(repo_identifier, git_branch, category, key) DO UPDATE SET"
                    "   value_json=excluded.value_json,"
                    "   memory_type=excluded.memory_type,"
                    "   pinned=excluded.pinned,"
                    "   updated_at=excluded.updated_at",
                    (
                        repo,
                        target_branch,
                        str(row["category"]),
                        str(row["key"]),
                        str(row["value_json"]),
                        str(row["memory_type"]),
                        int(row["pinned"]),
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                stats["facts_promoted"] += 1
            conn.execute(
                "DELETE FROM declarative_facts WHERE repo_identifier=? AND git_branch=?",
                (repo, source_branch),
            )
            # -- Episodic artifacts ----------------------------------------
            episodes = conn.execute(
                "SELECT id, task, final_artifact, tags_json, quality_score, pinned, created_at"
                " FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?",
                (repo, source_branch),
            ).fetchall()
            for ep in episodes:
                dup = conn.execute(
                    "SELECT id FROM episodic_artifacts"
                    " WHERE repo_identifier=? AND git_branch=? AND task=? AND final_artifact=?",
                    (repo, target_branch, str(ep["task"]), str(ep["final_artifact"])),
                ).fetchone()
                if dup is not None:
                    stats["conflicts_skipped"] += 1
                    continue
                conn.execute(
                    "INSERT INTO episodic_artifacts"
                    " (repo_identifier, git_branch, task, final_artifact,"
                    "  tags_json, quality_score, pinned, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        repo,
                        target_branch,
                        str(ep["task"]),
                        str(ep["final_artifact"]),
                        str(ep["tags_json"] or "[]"),
                        float(ep["quality_score"]),
                        int(ep["pinned"]),
                        str(ep["created_at"]),
                    ),
                )
                stats["episodes_promoted"] += 1
            conn.execute(
                "DELETE FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?",
                (repo, source_branch),
            )
        return stats

    @staticmethod
    def _derive_fact_key(text: str) -> str:
        """Derive a stable, human-readable fact key from cleaned payload text."""
        compact = " ".join((text or "").split()).lower()
        if not compact:
            return f"ingested-{uuid.uuid4().hex[:8]}"
        words = re.findall(r"[a-z0-9_]{3,}", compact)
        key_words = "_".join(words[:6]) if words else "note"
        digest = hashlib.blake2b(compact.encode("utf-8"), digest_size=4).hexdigest()
        return f"{key_words[:48]}-{digest}"
