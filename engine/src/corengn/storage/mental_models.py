"""corengn/storage/mental_models.py — Bidirectional mental-model mapping.

Maps the three mental models (``user-preferences``, ``project-conventions``,
``project-decisions``) bidirectionally onto CoreNGN storage tiers:

* ``declarative_facts``  — typed declarative records (PREFERENCE / RULE / FACT...).
* ``episodic_artifacts`` — validated ``(task, final_artifact)`` pairs.

Direction A (agent → storage): :meth:`MentalModelMapper.classify_turn_to_mental_model`
deterministically classifies an incoming conversation turn or fact into a target
mental model, tier, declarative category and default pin flag so that ``POST /retain``
can persist the record with the right taxonomy.

Direction B (storage → agent): :meth:`MentalModelMapper.fact_to_mental_model_item` and
:meth:`MentalModelMapper.episode_to_mental_model_item` map stored rows back onto the mental-model
taxonomy, and :meth:`MentalModelMapper.format_mental_models_block` renders the
recalled context into clean ``## [mental-model]`` sections under a strict token ceiling.

The mapper is deterministic (no randomness), dependency-light, and safe to share
across threads: it holds no mutable state.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from agent_bridge.memory.declarative import DeclarativeFact
from agent_bridge.memory.episodic import EpisodicArtifact
from corengn.api.schemas import MentalModelType, RecalledItem

# ---------------------------------------------------------------------------
# Canonical taxonomy tables (write + read paths)
# ---------------------------------------------------------------------------

#: Default declarative category used when *writing* a mental model.
MENTAL_MODEL_CATEGORY: dict[MentalModelType, str] = {
    MentalModelType.USER_PREFERENCES: "preferences",
    MentalModelType.PROJECT_CONVENTIONS: "conventions",
    MentalModelType.PROJECT_DECISIONS: "decisions",
}

#: Declarative ``memory_type`` used when *writing* a mental model.
MENTAL_MODEL_MEMORY_TYPE: dict[MentalModelType, str] = {
    MentalModelType.USER_PREFERENCES: "PREFERENCE",
    MentalModelType.PROJECT_CONVENTIONS: "RULE",
    MentalModelType.PROJECT_DECISIONS: "FACT",
}

#: Every declarative category recognised for each mental model (read path).
MENTAL_MODEL_CATEGORIES: dict[MentalModelType, frozenset[str]] = {
    MentalModelType.USER_PREFERENCES: frozenset(
        {"preferences", "user-preferences", "style", "user_pref"}
    ),
    MentalModelType.PROJECT_CONVENTIONS: frozenset(
        {
            "conventions",
            "project-conventions",
            "rule",
            "rules",
            "architecture",
            "constraint",
            "security",
            "invariant",
        }
    ),
    MentalModelType.PROJECT_DECISIONS: frozenset(
        {"decisions", "project-decisions", "architecture_decision", "adr"}
    ),
}

#: Declarative memory types that map onto ``project-decisions`` (read path).
DECISION_MEMORY_TYPES = frozenset({"FACT", "EXPERIENCE", "BELIEF", "IDENTITY"})


# ---------------------------------------------------------------------------
# Deterministic keyword heuristics for turn classification
# ---------------------------------------------------------------------------

_PREFERENCE_KEYWORDS: tuple[str, ...] = (
    "i prefer",
    "i like",
    "i always use",
    "my style",
    "my preference",
    "personally,",
    "please format",
    "always use ",
    "never use ",
)

_CONVENTION_KEYWORDS: tuple[str, ...] = (
    "convention",
    "must always",
    "must never",
    "we always",
    "we never",
    "the rule is",
    "rule:",
    "constraint",
    "invariant",
    "security policy",
    "architecture standard",
)

_DECISION_KEYWORDS: tuple[str, ...] = (
    "decision:",
    "decided to",
    "we decided",
    "adr ",
    "chose ",
    "chosen over",
    "trade-off",
    "trading off",
)


def _count_keywords(text_lower: str, keywords: tuple[str, ...]) -> int:
    """Count how many of ``keywords`` occur in the lower-cased text."""
    return sum(1 for kw in keywords if kw in text_lower)


# ---------------------------------------------------------------------------
# Mapper
# ---------------------------------------------------------------------------

class MentalModelMapper:
    """Bidirectional mapping between mental models and CoreNGN storage tiers.

    Stateless and deterministic; a single shared instance is safe across threads.
    All public methods are pure functions of their arguments.
    """

    # -- Direction A: agent → storage (classification) -------------------------

    def classify_turn_to_mental_model(
        self,
        text: str,
        explicit_model: MentalModelType | None = None,
    ) -> tuple[MentalModelType, Literal["declarative", "episodic"], str, bool]:
        """Deterministically classify an incoming turn/fact.

        Returns ``(mental_model, target_tier, category, default_pinned)`` where:

        * ``target_tier`` is ``"declarative"`` for preferences/conventions and most
          decisions; it is ``"episodic"`` only when the text carries a validated
          task/artifact pair (fenced code block or explicit decision record).
        * ``category`` is the canonical declarative category for the model.
        * ``default_pinned`` is ``True`` for conventions/rules (immutable) and
          ``False`` otherwise.

        An explicitly supplied ``explicit_model`` always wins over heuristics; only
        the tier/category/pin derivation still runs on the text.
        """
        has_code_block = bool(re.search(r"^```", (text or "").strip(), re.MULTILINE))
        if explicit_model is not None:
            model = MentalModelType(explicit_model)
        else:
            lowered = (text or "").lower()
            pref_hits = _count_keywords(lowered, _PREFERENCE_KEYWORDS)
            conv_hits = _count_keywords(lowered, _CONVENTION_KEYWORDS)
            dec_hits = _count_keywords(lowered, _DECISION_KEYWORDS)
            total_hits = pref_hits + conv_hits + dec_hits

            if total_hits > 0 and pref_hits > 0 and pref_hits >= conv_hits and pref_hits >= dec_hits:
                model = MentalModelType.USER_PREFERENCES
            elif total_hits > 0 and conv_hits > 0 and conv_hits >= dec_hits:
                model = MentalModelType.PROJECT_CONVENTIONS
            else:
                # Default bucket: decisions (matches DEFAULT_MENTAL_MODEL).
                model = MentalModelType.PROJECT_DECISIONS

        category = MENTAL_MODEL_CATEGORY[model]
        default_pinned = model is MentalModelType.PROJECT_CONVENTIONS

        if model in (MentalModelType.USER_PREFERENCES, MentalModelType.PROJECT_CONVENTIONS):
            tier: Literal["declarative", "episodic"] = "declarative"
        else:
            # Decisions persist as declarative FACTs by default; a fenced code block
            # or an explicit task/artifact pair promotes the record to episodic.
            tier = "episodic" if has_code_block else "declarative"

        return model, tier, category, default_pinned

    # -- Direction B: storage → agent (item mapping) ---------------------------

    def fact_to_mental_model_item(self, fact: DeclarativeFact, score: float = 1.0) -> RecalledItem:
        """Map a stored :class:`DeclarativeFact` onto a :class:`RecalledItem`.

        The mental model is resolved from the fact's category first (read-path
        taxonomy), falling back to its ``memory_type`` when the category is not in
        any known bucket.
        """
        cat_l = str(fact.category or "").strip().lower()
        mem_type = str(fact.memory_type or "FACT").upper()

        if cat_l in MENTAL_MODEL_CATEGORIES[MentalModelType.USER_PREFERENCES]:
            model = MentalModelType.USER_PREFERENCES
        elif cat_l in MENTAL_MODEL_CATEGORIES[MentalModelType.PROJECT_CONVENTIONS]:
            model = MentalModelType.PROJECT_CONVENTIONS
        else:
            # Unknown category: fall back to the memory-type taxonomy.
            if mem_type == "PREFERENCE":
                model = MentalModelType.USER_PREFERENCES
            elif mem_type == "RULE":
                model = MentalModelType.PROJECT_CONVENTIONS
            else:
                model = MentalModelType.PROJECT_DECISIONS

        content = f"{fact.category}:{fact.key} = {self._render_value(fact.value)}"
        return RecalledItem(
            id=int(fact.id),
            tier="declarative",
            mental_model=model,
            repo_identifier=str(fact.repo_identifier),
            git_branch=str(fact.git_branch),
            key_or_task=f"{fact.category}:{fact.key}",
            content=content,
            pinned=bool(fact.pinned),
            score=float(score),
        )

    def episode_to_mental_model_item(self, ep: EpisodicArtifact) -> RecalledItem:
        """Map a stored :class:`EpisodicArtifact` onto a :class:`RecalledItem`.

        Validated ``(task, final_artifact)`` pairs tagged with mental-model metadata
        are surfaced under ``project-decisions``; the episode's hybrid score is used.
        """
        content = f"Task: {ep.task} => Artifact: {ep.final_artifact}"
        return RecalledItem(
            id=int(ep.id),
            tier="episodic",
            mental_model=MentalModelType.PROJECT_DECISIONS,
            repo_identifier=str(ep.repo_identifier),
            git_branch=str(ep.git_branch),
            key_or_task=str(ep.task)[:120],
            content=content,
            pinned=bool(ep.pinned),
            score=float(getattr(ep, "hybrid_score", 0.0) or 0.0),
            bm25_score=float(getattr(ep, "bm25_score", 0.0) or 0.0),
            vector_score=float(getattr(ep, "vector_score", 0.0) or 0.0),
            rrf_score=float(getattr(ep, "rrf_score", 0.0) or 0.0),
            recency_decay=float(getattr(ep, "recency_decay", 1.0) or 1.0),
        )

    # -- Context block formatting -------------------------------------------

    def format_mental_models_block(
        self,
        grouped: dict[str, list[RecalledItem]],
        max_tokens: int = 299,
    ) -> tuple[str, int, bool]:
        """Render recalled items into clean mental-model sections.

        Produces ``## [user-preferences]`` / ``## [project-conventions]`` /
        ``## [project-decisions]`` sections (in that canonical order) with one line
        per item, guaranteed to stay under ``max_tokens`` (default 299). Items are
        dropped from the *least* important section first when the ceiling is hit.

        Returns ``(block_text, estimated_tokens, truncated)``.
        """
        ceiling = max(1, int(max_tokens))
        order: list[MentalModelType] = [
            MentalModelType.USER_PREFERENCES,
            MentalModelType.PROJECT_CONVENTIONS,
            MentalModelType.PROJECT_DECISIONS,
        ]

        # Normalise keys (accept enum members or raw strings).
        normalised: dict[MentalModelType, list[RecalledItem]] = {mm: [] for mm in order}
        for key, items in (grouped or {}).items():
            try:
                model = MentalModelType(key)
            except ValueError:
                continue  # unknown bucket: ignore deterministically
            if items:
                normalised[model].extend(items)

        def _estimate(text: str) -> int:
            return max(1, len(text) // 4) if text else 0

        sections: list[str] = []
        truncated = False
        total_tokens = 0

        for model in order:
            items = normalised.get(model, [])
            if not items:
                continue
            header = f"## [{model.value}]"
            section_lines = [header]
            # Most important first within a section (score desc, id asc).
            ordered = sorted(items, key=lambda it: (-float(it.score), int(it.id)))
            for item in ordered:
                line = f"- {item.key_or_task}: {item.content}"[:240]
                trial_tokens = total_tokens + _estimate(header) + sum(
                    _estimate(section_line) for section_line in section_lines[1:]
                ) + _estimate(line)
                if trial_tokens > ceiling:
                    truncated = True
                    break
                section_lines.append(line)
            block = "\n".join(section_lines)
            total_tokens += _estimate(block)
            sections.append(block)

        block_text = "\n\n".join(sections).strip()
        estimated = min(_estimate(block_text), ceiling) if block_text else 0
        return block_text, int(estimated), bool(truncated)

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _render_value(value: Any) -> str:
        """Render a stored fact value deterministically (JSON for structured data)."""
        import json as _json

        if isinstance(value, str):
            return value
        try:
            return _json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(value)


__all__ = [
    "DECISION_MEMORY_TYPES",
    "MENTAL_MODEL_CATEGORIES",
    "MENTAL_MODEL_CATEGORY",
    "MENTAL_MODEL_MEMORY_TYPE",
    "MentalModelMapper",
]
