"""corengn/server/hindsight_adapter.py — Hindsight protocol bridge (Phase A/B core).

Translates agent conversation turns and recall queries to/from the CoreNGN memory tiers:

* **Recall** — hybrid FTS5 BM25 + `vec_episodic` (`vec0` + CPU cosine fallback) + RRF (k=60)
  search over ``declarative_facts`` and ``episodic_artifacts``, mapped onto the three
  Mental Models with a strict **< 300 token** ceiling on every returned context payload.
* **Retain** — transient-reasoning stripping, System-1 gating (route/score/noul +
  5-layer AST sandboxblocking unsafe code), and atomic persistence into the SQLite WAL tiers.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_bridge.config import BridgeConfig
from agent_bridge.decision.local_heuristics import LocalHeuristicDecisionEngine
from agent_bridge.memory.curation import MemoryCurator
from agent_bridge.memory.declarative import (
    DeclarativeFact,
    DeclarativeMemoryStore,
)
from agent_bridge.memory.engine import LocalMemoryEngine
from agent_bridge.memory.episodic import EpisodicMemoryStore, compute_recency_decay, manual_recall_tokens
from agent_bridge.memory.injector import estimate_tokens
from corengn.api.schemas import (
    MemoryRetainRequest,
    MemoryRetainResponse,
    MentalModelType,
    RecalledItem,
    RecallResponse,
)
from corengn.safety.sensitive import REASON_KEY_AMBIGUOUS, SensitiveDataFilter
from corengn.server.sse_bus import TracerEventBus
from corengn.storage.engine import assert_local_storage
from corengn.storage.mental_models import MentalModelMapper

# ---------------------------------------------------------------------------
# Constants & transient-reasoning stripping
# ---------------------------------------------------------------------------

#: Hard recall ceiling: responses are strictly < 300 tokens.
RECALL_TOKEN_CEILING = 299


def _minimum_query_matches(terms: set[str]) -> int:
    # A single shared word is weak evidence for a longer, multi-topic query.
    return 2 if len(terms) >= 4 else 1


def _query_match_count(terms: set[str], text: str) -> int:
    return len(terms & set(manual_recall_tokens(text)))


def _unique_content(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    unique: dict[str, dict[str, Any]] = {}
    for item in items:
        key = " ".join(item["content"].split())
        unique.setdefault(key, item)
        if len(unique) >= limit:
            break
    return list(unique.values())


_THINK_BLOCK_RE = re.compile(
    r"<\s*(?:think|thinking)\s*>(.*?)</\s*(?:think|thinking)\s*>",
    re.DOTALL | re.IGNORECASE,
)
_REASONING_BLOCK_RE = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_SCRATCHPAD_BLOCK_RE = re.compile(r"<\s*scratchpad\s*>(.*?)</\s*scratchpad\s*>", re.DOTALL | re.IGNORECASE)
_TRACEBACK_RE = re.compile(r"Traceback \(most recent call last\):\n(?:.+\n)*?.+Error:.+")

#: Mental model -> CoreNGN declarative taxonomy mapping.
MENTAL_MODEL_TO_CATEGORY: dict[MentalModelType, tuple[str, str]] = {
    MentalModelType.USER_PREFERENCES: ("preferences", "PREFERENCE"),
    MentalModelType.PROJECT_CONVENTIONS: ("conventions", "RULE"),
    MentalModelType.PROJECT_DECISIONS: ("decisions", "FACT"),
}

#: Fallback mental model when a caller does not specify one.
DEFAULT_MENTAL_MODEL = MentalModelType.PROJECT_DECISIONS


def strip_transient_reasoning(text: str) -> tuple[str, int]:
    """Strip transient reasoning blocks and Python tracebacks from ``text``."""
    if not text:
        return "", 0

    original_len = len(text)
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _REASONING_BLOCK_RE.sub("", cleaned)
    cleaned = _SCRATCHPAD_BLOCK_RE.sub("", cleaned)
    cleaned = _TRACEBACK_RE.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    return cleaned, max(0, original_len - len(cleaned))


def detect_python_code(text: str) -> bool:
    """Return True when ``text`` contains a fenced code block or Python statements/expressions."""
    if not text:
        return False
    if re.search(r"```(?:[a-zA-Z0-9_+-]*)?\s*\n", text, re.IGNORECASE):
        return True
    stripped = text.strip()
    if any(stripped.startswith(prefix) for prefix in ("def ", "class ", "import ", "from ", "async def ", "@")):
        return True
    # Also detect inline Python imports, dangerous calls, or dunder access
    return bool(
        re.search(
            r"\b(?:import\s+[a-zA-Z_]|from\s+[a-zA-Z_.]+\s+import|eval\s*\(|exec\s*\(|compile\s*\(|__import__\s*\(|open\s*\(|getattr\s*\(|setattr\s*\(|delattr\s*\(|globals\s*\(|locals\s*\(|vars\s*\(|breakpoint\s*\(|input\s*\(|__builtins__|__subclasses__|__globals__|__code__|__class__|__bases__|__mro__)\b",
            text,
        )
    )


def is_transient_payload(text: str) -> bool:
    """Return True if payload consists of ephemeral tooling, download progress, or conversational filler."""
    t_clean = text.strip()
    if len(t_clean) < 15:
        return True

    lower = t_clean.lower()
    casual_fillers = {
        "ok",
        "va bene",
        "procedi",
        "perfetto",
        "grazie",
        "ciao",
        "attendiamo",
        "fai pure",
        "yes",
        "proceed",
        "go ahead",
        "thanks",
        "done",
        "understood",
        "all clear",
    }
    if lower in casual_fillers or (len(t_clean) < 35 and any(lower.startswith(f) for f in casual_fillers)):
        return True

    ephemeral_markers = (
        "wget -c",
        "huggingface.co/resolve",
        "curl -s",
        "curl -x",
        "resolving us.aws.cdn",
        "--show-progress",
        "partial content",
        "octet-stream",
        "salvataggio in:",
        "saving to:",
        "k/s",
        "kb/s",
        "mb/s",
        "gb/s",
        "[+++++",
    )
    return any(m in lower for m in ephemeral_markers) and not any(
        k in lower for k in ("rule:", "convention:", "architecture:", "adr:", "standard:")
    )


# ---------------------------------------------------------------------------
# Server context: engine + stores + decision runtime + live telemetry state
# ---------------------------------------------------------------------------


class CoreNGNServerContext:
    """Bundles the LocalMemoryEngine, memory stores, System-1 runtime, and live telemetry state."""

    def __init__(self, db_path: Path | str | None = None, repo_root: Path | str | None = None):
        config = BridgeConfig.from_env(db_path=db_path, repo_root=repo_root)
        self.sensitive = SensitiveDataFilter.from_env()
        self.db_path = config.db_path
        assert_local_storage(self.db_path)

        self.config = config
        self.engine = LocalMemoryEngine(config=config)
        init_meta = self.engine.initialize()

        self.declarative = DeclarativeMemoryStore(self.engine)
        self.episodic = EpisodicMemoryStore(self.engine)
        self.curator = MemoryCurator(self.engine, self.declarative, self.episodic)
        self.decision = LocalHeuristicDecisionEngine(vector_dim=config.sqlite.vector_dim)
        self.mapper = MentalModelMapper()

        self.bus = TracerEventBus()
        self.graph_service: Any | None = None
        self.started_at = time.monotonic()
        self.active_sessions: dict[str, dict[str, Any]] = {}
        self.completed_sessions: deque[dict[str, Any]] = deque(maxlen=50)
        self.init_meta = init_meta

        # Real runtime telemetry state
        self._telemetry_lock = threading.Lock()
        self._recall_latencies_ms: deque[float] = deque(maxlen=200)
        self._fsm_transition_times: deque[float] = deque(maxlen=500)
        self._total_ops: int = 0
        self._error_ops: int = 0
        self._last_cpu_time: float = time.process_time()
        self._last_wall_time: float = time.monotonic()
        self._telemetry_seq: int = 0
        self.telemetry_ring: deque[dict[str, Any]] = deque(maxlen=100)

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        """Close the engine connection pool and optional graph service cleanly (idempotent)."""
        if self.graph_service is not None:
            with contextlib.suppress(Exception):
                self.graph_service.close()
        with contextlib.suppress(Exception):
            self.engine.close()

    @property
    def uptime_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.started_at)

    # -- real runtime telemetry collection -----------------------------------

    def record_recall_latency(self, latency_ms: float) -> None:
        with self._telemetry_lock:
            self._recall_latencies_ms.append(max(0.0, float(latency_ms)))
            self._total_ops += 1

    def record_fsm_transition(self, *, is_error: bool = False) -> None:
        now_m = time.monotonic()
        with self._telemetry_lock:
            self._fsm_transition_times.append(now_m)
            self._total_ops += 1
            if is_error:
                self._error_ops += 1

    def record_operation(self, *, is_error: bool = False) -> None:
        with self._telemetry_lock:
            self._total_ops += 1
            if is_error:
                self._error_ops += 1

    def _read_process_memory_bytes(self) -> int:
        """Return real process RSS bytes (falling back to DB size if procfs unavailable)."""
        try:
            with open("/proc/self/statm", encoding="utf-8") as fh:
                parts = fh.read().split()
                if len(parts) >= 2:
                    rss_pages = int(parts[1])
                    page_size = os.sysconf("SC_PAGE_SIZE")
                    return max(0, rss_pages * page_size)
        except Exception:  # noqa: S110 - unsupported procfs falls back to the database size
            pass
        try:
            return int(self.engine.db_path.stat().st_size) if self.engine.db_path.exists() else 0
        except Exception:
            return 0

    def sample_telemetry_frame(self) -> dict[str, Any]:
        """Compute a real runtime telemetry snapshot and store it in the telemetry ring."""
        now_wall = time.monotonic()
        now_cpu = time.process_time()
        cutoff = now_wall - 60.0

        with self._telemetry_lock:
            wall_delta = max(1e-6, now_wall - self._last_wall_time)
            cpu_delta = max(0.0, now_cpu - self._last_cpu_time)
            self._last_wall_time = now_wall
            self._last_cpu_time = now_cpu

            cpu_pct = round(min(100.0, max(0.0, (cpu_delta / wall_delta) * 100.0)), 2)

            while self._fsm_transition_times and self._fsm_transition_times[0] < cutoff:
                self._fsm_transition_times.popleft()
            window_s = min(60.0, max(1.0, now_wall - self.started_at))
            transitions_per_sec = round(len(self._fsm_transition_times) / window_s, 3)

            if self._recall_latencies_ms:
                sorted_lat = sorted(self._recall_latencies_ms)
                n = len(sorted_lat)
                p50 = round(sorted_lat[min(n - 1, int(0.50 * (n - 1)))], 3)
                p99 = round(sorted_lat[min(n - 1, int(0.99 * (n - 1)))], 3)
            else:
                p50 = 0.0
                p99 = 0.0

            err_rate = round(self._error_ops / self._total_ops, 4) if self._total_ops > 0 else 0.0
            seq = self._telemetry_seq
            self._telemetry_seq += 1

        metrics = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cpu_percent": cpu_pct,
            "memory_bytes": self._read_process_memory_bytes(),
            "db_size_bytes": int(self.engine.db_path.stat().st_size) if self.engine.db_path.exists() else 0,
            "fsm_transitions_per_sec": transitions_per_sec,
            "recall_latency_ms_p50": p50,
            "recall_latency_ms_p99": p99,
            "active_sessions": len(self.active_sessions),
            "error_rate": min(1.0, max(0.0, err_rate)),
        }
        frame = {
            "seq": seq,
            "event": "telemetry",
            "metrics": metrics,
            "data": metrics,
        }
        with self._telemetry_lock:
            self.telemetry_ring.append(frame)
        return frame

    def replay_telemetry(self, since_seq: int | None = None) -> list[dict[str, Any]]:
        with self._telemetry_lock:
            if since_seq is None:
                return list(self.telemetry_ring)
            cutoff = int(since_seq)
            return [f for f in self.telemetry_ring if int(f["seq"]) > cutoff]

    # ------------------------------------------------------------------
    # Recall: hybrid BM25 + CPU vector cosine + RRF (k=60) under < 300 tokens
    # ------------------------------------------------------------------

    def _search_declarative(
        self,
        query: str,
        target_repo: str,
        branches: list[str],
        limit: int,
        *,
        evidence_terms: set[str] | None = None,
        exact_memory_scope: bool = False,
    ) -> list[dict[str, Any]]:
        """Branch-scoped declarative fact search with taxonomy-weighted token scoring."""
        now_dt = datetime.now(timezone.utc)
        active_branch = self.engine.git_context.git_branch

        with self.engine.connection() as conn:
            placeholders = ", ".join("?" for _ in branches)
            repo_fallback = "" if exact_memory_scope else " OR repo_identifier IN ('global', 'workspace:default')"
            branch_fallback = "" if exact_memory_scope else " OR git_branch IN ('main', 'master', 'default', 'global')"
            rows = conn.execute(
                f"""
                SELECT id, repo_identifier, git_branch, category, key, value_json,
                       memory_type, pinned, access_count, expires_at, updated_at
                FROM declarative_facts
                WHERE (repo_identifier = ?{repo_fallback})
                  AND (git_branch IN ({placeholders}){branch_fallback})
                ORDER BY pinned DESC, updated_at DESC, id DESC
                LIMIT ?;
                """,  # noqa: S608 - branch placeholders and fixed fallback clauses only
                [target_repo, *branches, -1 if evidence_terms is not None else max(limit * 4, 40)],
            ).fetchall()

        query_tokens = {tok.lower() for tok in re.split(r"[^a-zA-Z0-9_]+", query) if len(tok) >= 2}
        type_weights = {
            "IDENTITY": 2.0,
            "PREFERENCE": 1.8,
            "RULE": 1.5,
            "FACT": 0.4,
            "EXPERIENCE": 0.4,
            "BELIEF": 0.15,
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
                        continue
                except ValueError:
                    pass
            haystack = f"{row['category']} {row['key']} {row['value_json']}".lower()
            if evidence_terms is not None:
                matches = _query_match_count(evidence_terms, haystack)
                if matches < _minimum_query_matches(evidence_terms):
                    continue
            else:
                matches = sum(1 for tok in query_tokens if tok in haystack)
            recency_bonus = 1.0 / (1.0 + idx * 0.1)
            pin_bonus = 2.0 if pinned_int else 0.0
            tax_bonus = type_weights.get(str(row["memory_type"]), 0.2)
            branch_bonus = 0.5 if str(row["git_branch"]) == active_branch else 0.0
            score = float(matches) + pin_bonus + tax_bonus + branch_bonus + (0.25 * recency_bonus)
            scored.append((score, -idx, dict(row)))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [row for _, _, row in (scored if evidence_terms is not None else scored[:limit])]

    def _map_fact_to_mental_model(self, category: str, memory_type: str) -> MentalModelType:
        """Map a CoreNGN declarative record onto the mental-model taxonomy."""
        cat_l = (category or "").strip().lower()
        if cat_l in {"preferences", "preference", "style"} or memory_type == "PREFERENCE":
            return MentalModelType.USER_PREFERENCES
        if cat_l in {"conventions", "rules", "rule", "constraints"} or memory_type == "RULE":
            return MentalModelType.PROJECT_CONVENTIONS
        return MentalModelType.PROJECT_DECISIONS

    def recall(
        self,
        query: str,
        repo_identifier: str | None = None,
        git_branch: str | None = None,
        mental_model_filter: MentalModelType | str | None = None,
        max_tokens: int = RECALL_TOKEN_CEILING,
        limit: int = 10,
        include_code_context: bool = False,
        code_context_repo: str | None = None,
        *,
        require_query_evidence: bool = False,
        exact_memory_scope: bool = False,
    ) -> RecallResponse:
        """Hybrid recall mapped onto mental models with a strict < 300 token ceiling."""
        started = time.perf_counter()
        ceiling = min(int(max_tokens), RECALL_TOKEN_CEILING)
        target_repo = (repo_identifier or self.engine.git_context.repo_identifier).strip()
        branches = [git_branch.strip()] if git_branch else list(self.engine.git_context.visible_branches())
        active_branch = branches[0] if branches else "default"

        # -- Declarative tier (taxonomy-weighted token scoring) -------------
        terms = set(manual_recall_tokens(query)) if require_query_evidence else None
        decl_rows = self._search_declarative(
            query,
            target_repo,
            branches,
            limit=limit,
            evidence_terms=terms,
            exact_memory_scope=exact_memory_scope,
        )
        decl_items: list[tuple[float, dict[str, Any]]] = []
        for row in decl_rows:
            raw_value = str(row["value_json"])
            try:
                parsed_value = json.loads(raw_value)
            except (ValueError, TypeError):
                parsed_value = raw_value
            fact = DeclarativeFact.model_validate(
                {
                    "id": int(row["id"]),
                    "repo_identifier": str(row["repo_identifier"]),
                    "git_branch": str(row["git_branch"]),
                    "category": str(row["category"]),
                    "key": str(row["key"]),
                    "value": parsed_value,
                    "memory_type": str(row["memory_type"]),
                    "pinned": bool(int(row["pinned"])),
                    "updated_at": str(row["updated_at"]),
                }
            )
            item = self.mapper.fact_to_mental_model_item(fact, score=0.9 if int(row["pinned"]) else 0.75)
            decl_items.append(
                (item.score, {**item.model_dump(), "recency_decay": compute_recency_decay(str(row["updated_at"]))})
            )
        decl_items.sort(key=lambda pair: (pair[1]["score"], -pair[1]["id"]), reverse=True)

        # -- Episodic tier (hybrid FTS5 BM25 + vec_episodic + RRF k=60) --
        episode_limit = max(4, limit // 2)
        episodes = self.episodic.retrieve_hybrid(
            query=query,
            top_k=episode_limit,
            git_branch=git_branch,
            repo_identifier=target_repo,
            query_evidence=(lambda text: _query_match_count(terms, text) >= _minimum_query_matches(terms))
            if terms is not None
            else None,
        )
        ep_items: list[dict[str, Any]] = []
        for ep in episodes:
            if repo_identifier is not None and ep.repo_identifier != target_repo:
                continue
            item = self.mapper.episode_to_mental_model_item(ep)
            ep_items.append({**item.model_dump(), "mental_model": item.mental_model})
        ep_items.sort(key=lambda item: (item["score"], -item["id"]), reverse=True)

        # -- Mental-model filter -------------------------------------------
        if mental_model_filter is not None:
            mm = MentalModelType(mental_model_filter)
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

        declarations = [decl for _, decl in decl_items]
        if require_query_evidence:
            declarations = _unique_content(declarations, limit)

        for decl in declarations:
            line = f"- [{decl['mental_model'].value}] {decl['key_or_task']}"
            if _fits([line]):
                lines.append(line)
                included_decl.append(decl)
            else:
                truncated = True
                break

        for ep in ep_items:
            compact_art = " ".join(ep["content"].split())[:200]
            line = f"- [ep#{ep['id']} score={ep['score']:.2f} rrf={ep['rrf_score']:.2f}] {compact_art}"
            if _fits([line]):
                lines.append(line)
                included_ep.append(ep)
            else:
                truncated = True
                break

        lines.append(footer)
        context_payload = "\n".join(lines)
        estimated_tokens = estimate_tokens(context_payload)
        if estimated_tokens > ceiling:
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
            MentalModelType.USER_PREFERENCES.value: [],
            MentalModelType.PROJECT_CONVENTIONS.value: [],
            MentalModelType.PROJECT_DECISIONS.value: [],
        }
        for item in all_items:
            mental_models_map[item["mental_model"].value].append(item)

        # -- mental models sections (mapper-formatted) -------------------
        grouped_items = {k: [self._to_recalled_item(i) for i in v] for k, v in mental_models_map.items()}
        mm_block, _mm_est_tokens, mm_truncated = self.mapper.format_mental_models_block(
            grouped_items, max_tokens=ceiling - estimate_tokens(context_payload)
        )
        if mm_block.strip():
            context_payload = f"{context_payload}\n{mm_block}"
            estimated_tokens = estimate_tokens(context_payload)
            truncated = bool(truncated) or bool(mm_truncated)
            if estimated_tokens > ceiling:
                max_chars = max(32, ceiling * 4 - len(footer) - 8)
                context_payload = context_payload[:max_chars].rstrip() + "\n" + footer
                estimated_tokens = estimate_tokens(context_payload)

        latency_ms = (time.perf_counter() - started) * 1000.0
        self.record_recall_latency(latency_ms)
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

        code_context: list[dict[str, Any]] = []
        if include_code_context and self.graph_service is not None:
            try:
                code_context = self.graph_service.resolve_code_context(
                    [(int(item["id"]), str(item["tier"])) for item in all_items],
                    repo_hint=code_context_repo or target_repo,
                    query=query,
                    limit=20,
                    allow_fts_fallback=False,
                )
            except Exception:
                code_context = []

        return RecallResponse(
            query=query,
            repo_identifier=target_repo,
            git_branch=active_branch,
            visible_branches=branches,
            context_payload=context_payload,
            estimated_tokens=int(min(estimated_tokens, ceiling)),
            max_token_ceiling=ceiling,
            mental_models={k: [self._to_recalled_item(i) for i in v] for k, v in mental_models_map.items()},
            items=[self._to_recalled_item(i) for i in all_items],
            code_context=code_context,
            truncated=bool(truncated),
            latency_ms=round(latency_ms, 3),
        )

    @staticmethod
    def _to_recalled_item(raw: dict[str, Any]) -> RecalledItem:
        """Convert an internal recall row into a typed :class:`RecalledItem`."""
        return RecalledItem(
            id=int(raw["id"]),
            tier=str(raw["tier"]),
            mental_model=raw["mental_model"],
            repo_identifier=str(raw["repo_identifier"]),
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

    def _sensitive_rejection(
        self, request: MemoryRetainRequest, categories: tuple[str, ...], reason: str | None
    ) -> MemoryRetainResponse:
        self.record_operation(is_error=True)
        return MemoryRetainResponse(
            retained=False,
            reason="sensitive_key_ambiguous" if reason == REASON_KEY_AMBIGUOUS else "sensitive_data_rejected",
            categories=list(categories),
            mental_model=request.mental_model or MentalModelType.PROJECT_DECISIONS,
            tier="none",
            record_id=0,
            repo_identifier="",
            git_branch="",
            retained_at=datetime.now(timezone.utc),
        )

    def _sanitize_retain(self, request: MemoryRetainRequest) -> MemoryRetainRequest | MemoryRetainResponse:
        if not self.sensitive.enabled:
            return request
        updates: dict[str, Any] = {}
        for field in ("category", "key", "repo_identifier", "git_branch", "fsm_node_id"):
            result = self.sensitive.sanitize(getattr(request, field), identity=True)
            if result.rejected:
                return self._sensitive_rejection(request, result.categories, result.reason)
        for field in ("query", "task", "artifact", "value", "tags", "payload"):
            result = self.sensitive.sanitize(getattr(request, field))
            if result.rejected:
                return self._sensitive_rejection(request, result.categories, result.reason)
            updates[field] = result.value
        turns = []
        for turn in request.turns:
            turn_updates: dict[str, Any] = {}
            for field in ("role", "content", "metadata"):
                result = self.sensitive.sanitize(getattr(turn, field))
                if result.rejected:
                    return self._sensitive_rejection(request, result.categories, result.reason)
                turn_updates[field] = result.value
            turns.append(turn.model_copy(update=turn_updates))
        return request.model_copy(update={**updates, "turns": turns})

    def retain(
        self,
        request: MemoryRetainRequest,
        *,
        exact_graph_scope: bool = False,
        graph_scope: str | None = None,
    ) -> MemoryRetainResponse:
        """Ingest an agent conversation turn / FSM artifact with System-1 gating & AST sandbox enforcement."""
        sanitized = self._sanitize_retain(request)
        if isinstance(sanitized, MemoryRetainResponse):
            return sanitized
        request = sanitized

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
        # A match newly formed by stripping or joining fields cannot be safely
        # mapped back to the original fields used for persistence.
        for text in (raw_text, cleaned_text):
            verdict = self.sensitive.inspect(text)
            if verdict.categories:
                return self._sensitive_rejection(request, verdict.categories, None)

        # -- 3. Resolve mental model + Git scope ------------------------------
        classified_model, _classified_tier, default_category, _default_pinned = (
            self.mapper.classify_turn_to_mental_model(cleaned_text or raw_text, request.mental_model)
        )
        mental_model = classified_model
        target_repo = (request.repo_identifier or self.engine.git_context.repo_identifier).strip()
        target_branch = (request.git_branch or self.engine.git_context.git_branch).strip()

        # -- 4. System-1 gating: route + score + noul (+ 5-layer AST sandbox) -
        fact_key = (request.key or "").strip()
        fact_category = request.category
        if fact_category is None and fact_key and request.value is not None:
            fact_category = "general"
        explicit_fact = bool(fact_key and (fact_category or "").strip())
        state: dict[str, Any] = {
            "task": request.task or cleaned_text[:200],
            "artifact": cleaned_text,
            "category": fact_category if explicit_fact else None,
            "key": fact_key,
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

        # Run 5-layer AST sandbox validation across cleaned_text and artifact/value
        code_to_validate = str(request.artifact or cleaned_text or "")
        sb = self.decision.sandbox.validate_artifact(code_to_validate)
        sandbox_result: dict[str, Any] | None = None
        if request.validate_code or detect_python_code(code_to_validate) or not sb.safe:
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
        expires_iso: str | None = None
        if request.ttl_seconds is not None and request.policy == "ephemeral":
            from datetime import timedelta

            expires_iso = (retained_at + timedelta(seconds=int(request.ttl_seconds))).isoformat()

        # -- 4a. Block retention when AST sandbox validation detects violations!
        if sandbox_result is not None and not sandbox_result["safe"]:
            self.record_operation(is_error=True)
            self.bus.publish_sync(
                event_type="memory_transaction",
                thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                status="rejected",
                payload={
                    "action": "retain",
                    "reason": "sandbox_violation",
                    "violations": sandbox_result["violations"],
                },
            )
            return MemoryRetainResponse(
                retained=False,
                reason="sandbox_violation",
                mental_model=mental_model,
                tier="none",
                record_id=0,
                repo_identifier=target_repo,
                git_branch=target_branch,
                stripped_reasoning_chars=int(stripped_chars),
                system1_verdict=system1_verdict,
                retained_at=retained_at,
            )

        # -- 4b. Handle empty text and incomplete explicit facts -------
        incomplete_fact = request.value is not None and not explicit_fact
        if not (cleaned_text or raw_text) and (request.value is None or incomplete_fact):
            reason = "incomplete_fact" if incomplete_fact else "empty_payload_after_strip"
            self.record_operation(is_error=incomplete_fact)
            self.bus.publish_sync(
                event_type="memory_transaction",
                thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                status="rejected" if incomplete_fact else "discarded",
                payload={"action": "retain", "reason": reason},
            )
            return MemoryRetainResponse(
                retained=False,
                reason=reason,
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
        if route.chosen == "discard" and not explicit_fact:
            self.record_operation()
            self.bus.publish_sync(
                event_type="memory_transaction",
                thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                status="discarded",
                payload={"action": "retain", "reason": "system1_discard", "score": float(score_res.score)},
            )
            return MemoryRetainResponse(
                retained=False,
                reason="system1_discard",
                mental_model=mental_model,
                tier="none",
                record_id=0,
                repo_identifier=target_repo,
                git_branch=target_branch,
                stripped_reasoning_chars=int(stripped_chars),
                system1_verdict=system1_verdict,
                retained_at=retained_at,
            )

        if not explicit_fact and not request.pinned and is_transient_payload(cleaned_text or raw_text):
            self.record_operation()
            self.bus.publish_sync(
                event_type="memory_transaction",
                thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                status="discarded",
                payload={"action": "retain", "reason": "transient_ephemeral_filtered"},
            )
            return MemoryRetainResponse(
                retained=False,
                reason="transient_ephemeral_filtered",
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
        if route.chosen == "declarative" or explicit_fact:
            category = ((fact_category or "").strip() or default_category).lower()
            key = fact_key or self._derive_fact_key(cleaned_text)
            value = request.value if request.value is not None else cleaned_text
            memory_type = MENTAL_MODEL_TO_CATEGORY[mental_model][1]
            pinned_flag = bool(request.pinned) or mental_model is MentalModelType.PROJECT_CONVENTIONS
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
            task_text = request.task or cleaned_text[:200] or "agent-ingestion"
            artifact_text = (request.artifact or cleaned_text).strip() or raw_text.strip()
            if not artifact_text:
                self.record_operation()
                self.bus.publish_sync(
                    event_type="memory_transaction",
                    thread_id=f"retain:{uuid.uuid4().hex[:8]}",
                    status="discarded",
                    payload={"action": "retain", "reason": "empty_payload"},
                )
                return MemoryRetainResponse(
                    retained=False,
                    reason="empty_payload",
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

        self.record_operation()
        if record_id > 0 and self.graph_service is not None and (not exact_graph_scope or graph_scope):
            try:
                link_source = cleaned_text or raw_text
                if tier == "declarative":
                    val_str = str(request.value) if request.value is not None else ""
                    if val_str and val_str not in link_source:
                        link_source = f"{request.key or ''} {val_str} {link_source}".strip()
                if link_source:
                    self.graph_service.link_memory_text(
                        int(record_id),
                        tier,
                        link_source,
                        repo_hint=graph_scope if exact_graph_scope else target_repo,
                        exact_scope=exact_graph_scope,
                    )
            except Exception:  # noqa: S110 - optional graph linking cannot fail a persisted retain
                pass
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

        return MemoryRetainResponse(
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
            expires_at=(datetime.fromisoformat(expires_iso) if expires_iso else None),
        )

    def merge_branch_memories(
        self, source_branch: str, target_branch: str = "main", repo_identifier: str | None = None
    ) -> dict[str, int]:
        """Promote validated feature-branch memories into the target (trunk) branch without data loss."""
        src = (source_branch or "").strip()
        dst = (target_branch or "main").strip()
        repo = (repo_identifier or self.engine.git_context.repo_identifier).strip()
        stats: dict[str, int] = {"facts_promoted": 0, "episodes_promoted": 0, "conflicts_skipped": 0}
        if not src or src == dst:
            return stats

        with self.engine.connection() as conn:
            # -- Declarative facts -----------------------------------------
            rows = conn.execute(
                "SELECT id, category, key, value_json, memory_type, pinned, access_count, expires_at"
                " FROM declarative_facts WHERE repo_identifier=? AND git_branch=?",
                (repo, src),
            ).fetchall()
            for row in rows:
                existing = conn.execute(
                    "SELECT pinned FROM declarative_facts"
                    " WHERE repo_identifier=? AND git_branch=? AND category=? AND key=?",
                    (repo, dst, str(row["category"]), str(row["key"])),
                ).fetchone()
                if existing is not None and int(existing["pinned"]) == 1:
                    stats["conflicts_skipped"] += 1
                    continue  # Pinned target rules are immutable; never overwrite.
                conn.execute(
                    "INSERT INTO declarative_facts"
                    " (repo_identifier, git_branch, category, key, value_json,"
                    "  memory_type, pinned, access_count, expires_at, updated_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
                    " ON CONFLICT(repo_identifier, git_branch, category, key) DO UPDATE SET"
                    "   value_json=excluded.value_json,"
                    "   memory_type=excluded.memory_type,"
                    "   pinned=excluded.pinned,"
                    "   expires_at=excluded.expires_at,"
                    "   updated_at=excluded.updated_at"
                    " WHERE declarative_facts.pinned = 0",
                    (
                        repo,
                        dst,
                        str(row["category"]),
                        str(row["key"]),
                        str(row["value_json"]),
                        str(row["memory_type"]),
                        int(row["pinned"]),
                        int(row["access_count"] or 0),
                        row["expires_at"],
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
                stats["facts_promoted"] += 1
            conn.execute(
                "DELETE FROM declarative_facts WHERE repo_identifier=? AND git_branch=?",
                (repo, src),
            )

            # -- Episodic artifacts (preserve embeddings + vec_episodic) ---
            episodes = conn.execute(
                "SELECT id, task, final_artifact, tags_json, quality_score, pinned, embedding, created_at"
                " FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?",
                (repo, src),
            ).fetchall()
            src_ep_ids: list[int] = []
            for ep in episodes:
                src_ep_ids.append(int(ep["id"]))
                dup = conn.execute(
                    "SELECT id, tags_json, quality_score, pinned FROM episodic_artifacts"
                    " WHERE repo_identifier=? AND git_branch=? AND task=? AND final_artifact=?",
                    (repo, dst, str(ep["task"]), str(ep["final_artifact"])),
                ).fetchone()
                if dup is not None:
                    try:
                        merged_tags = sorted(
                            set(json.loads(dup["tags_json"] or "[]")) | set(json.loads(ep["tags_json"] or "[]"))
                        )
                    except Exception:
                        merged_tags = []
                    conn.execute(
                        "UPDATE episodic_artifacts"
                        " SET tags_json=?, quality_score=MAX(quality_score, ?), pinned=MAX(pinned, ?)"
                        " WHERE id=?",
                        (
                            json.dumps(merged_tags, ensure_ascii=False),
                            float(ep["quality_score"]),
                            int(ep["pinned"]),
                            int(dup["id"]),
                        ),
                    )
                    stats["conflicts_skipped"] += 1
                    continue

                cur = conn.execute(
                    "INSERT INTO episodic_artifacts"
                    " (repo_identifier, git_branch, task, final_artifact,"
                    "  tags_json, quality_score, pinned, embedding, created_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        repo,
                        dst,
                        str(ep["task"]),
                        str(ep["final_artifact"]),
                        str(ep["tags_json"] or "[]"),
                        float(ep["quality_score"]),
                        int(ep["pinned"]),
                        ep["embedding"],
                        str(ep["created_at"]),
                    ),
                )
                new_id = int(cur.lastrowid or 0)
                if self.engine.sqlite_vec_enabled and ep["embedding"] is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO vec_episodic (artifact_id, embedding) VALUES (?, ?);",
                        (new_id, ep["embedding"]),
                    )
                stats["episodes_promoted"] += 1

            if self.engine.sqlite_vec_enabled and src_ep_ids:
                ph = ", ".join("?" for _ in src_ep_ids)
                conn.execute(
                    f"DELETE FROM vec_episodic WHERE artifact_id IN ({ph});",  # noqa: S608 - only placeholders
                    src_ep_ids,
                )
            conn.execute(
                "DELETE FROM episodic_artifacts WHERE repo_identifier=? AND git_branch=?",
                (repo, src),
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
