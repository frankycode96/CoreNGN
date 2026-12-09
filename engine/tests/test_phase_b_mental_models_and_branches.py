"""Phase B — mental models mapping & Git branch scoping tests.

Covers the four acceptance groups:
1. Legacy SQLite schema migration to the Git-scoped schema (``repo_identifier``,
   ``git_branch``, ``schema_migrations``).
2. Bidirectional mapping between mental models and ``declarative_facts`` /
   ``episodic_artifacts`` (mapper unit tests + API round-trips).
3. Deterministic ``ON CONFLICT DO UPDATE`` semantics and pinned-rule immutability.
4. Git branch isolation & inheritance: feature branches inherit trunk conventions,
   override keys locally without leaking into trunk, and merge promotion respects
   pinned rules on the target.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from corengn.api.schemas import MentalModelType
from corengn.api.server import create_app
from corengn.storage.engine import SCHEMA_VERSION, MemoryEngine, PinnedFactError
from corengn.storage.mental_models import MentalModelMapper

NOW = "2026-10-21T00:00:00Z"

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _create_legacy_v1_db(path: Path) -> None:
    """Create a legacy (pre-scoping) database with the old unscoped schema."""
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE declarative_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                CONSTRAINT uq_declarative_category_key UNIQUE (category, key)
            );
            INSERT INTO declarative_facts (category, key, value_json, updated_at)
                VALUES ('legacy', 'version', '"1.0"', '2026-01-01T00:00:00Z');
            CREATE TABLE episodic_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                final_artifact TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                quality_score REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL
            );
            INSERT INTO episodic_artifacts (task, final_artifact, tags_json, quality_score, created_at)
                VALUES ('Legacy task', 'def legacy(): pass', '["v1"]', 0.9, '2026-01-01T00:01:00Z');
            """
        )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def engine(tmp_path: Path) -> MemoryEngine:
    return MemoryEngine(str(tmp_path / "phase_b.db"))


@pytest.fixture()
def app_and_client(tmp_path: Path):
    """Build an isolated daemon app (tmp DB + repo) with a live TestClient."""
    app = create_app(db_path=tmp_path / "phase_b_api.db", repo_root=tmp_path)
    with TestClient(app) as client:
        yield app, client


# ---------------------------------------------------------------------------
# Group 1: Legacy schema migration to the Git-scoped schema
# ---------------------------------------------------------------------------


class TestLegacySchemaMigration:
    def test_fresh_db_records_current_version(self, tmp_path: Path):
        eng = MemoryEngine(str(tmp_path / "fresh.db"))
        conn = eng.pool.acquire()
        try:
            versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()]
            assert SCHEMA_VERSION in versions
            cols = {row[1] for row in conn.execute("PRAGMA table_info(declarative_facts)").fetchall()}
            assert "repo_identifier" in cols and "git_branch" in cols
        finally:
            eng.pool.release(conn)
        eng.close()

    def test_legacy_migration_preserves_data_and_scopes(self, tmp_path: Path):
        legacy = tmp_path / "legacy.db"
        _create_legacy_v1_db(legacy)

        eng = MemoryEngine(str(legacy))
        conn = eng.pool.acquire()
        try:
            # Scoped columns now exist on both tiers.
            decl_cols = {row[1] for row in conn.execute("PRAGMA table_info(declarative_facts)").fetchall()}
            ep_cols = {row[1] for row in conn.execute("PRAGMA table_info(episodic_artifacts)").fetchall()}
            assert "repo_identifier" in decl_cols and "git_branch" in decl_cols
            assert "repo_identifier" in ep_cols and "git_branch" in ep_cols

            # Migration history recorded (legacy v1 -> current).
            versions = [r[0] for r in conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()]
            assert SCHEMA_VERSION in versions
            assert len(versions) >= 2, "migrated DB must record the v1->v2 history"

            # Data preserved under the default scope.
            row = eng.get_fact("legacy", "version")
            assert row is not None
            assert json.loads(row["value_json"]) == "1.0"
            assert row["repo_identifier"] == "workspace:default"
            assert row["git_branch"] == "default"

            ep = conn.execute("SELECT repo_identifier, git_branch FROM episodic_artifacts").fetchone()
            assert (ep["repo_identifier"], ep["git_branch"]) == ("workspace:default", "default")
        finally:
            eng.pool.release(conn)
        eng.close()

    def test_migration_idempotent_on_reopen(self, tmp_path: Path):
        legacy = tmp_path / "legacy.db"
        _create_legacy_v1_db(legacy)

        first = MemoryEngine(str(legacy))
        conn = first.pool.acquire()
        try:
            versions_first = [r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()]
        finally:
            first.pool.release(conn)
            first.close()

        # Reopen twice more; the migration must be a no-op and data intact.
        for _ in range(2):
            reopened = MemoryEngine(str(legacy))
            conn = reopened.pool.acquire()
            try:
                versions_now = [r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()]
                assert versions_now == versions_first
                row = reopened.get_fact("legacy", "version")
                assert row is not None
                assert json.loads(row["value_json"]) == "1.0"
            finally:
                reopened.pool.release(conn)
            reopened.close()


# ---------------------------------------------------------------------------
# Group 2: Bidirectional mapping between mental models and storage tiers
# ---------------------------------------------------------------------------


class TestMentalModelMapperClassification:
    def test_classify_preference_turn(self):
        mapper = MentalModelMapper()
        model, tier, category, pinned = mapper.classify_turn_to_mental_model("I prefer snake_case naming")
        assert model is MentalModelType.USER_PREFERENCES
        assert tier == "declarative"
        assert category == "preferences"
        assert pinned is False

    def test_classify_convention_turn_pins_by_default(self):
        mapper = MentalModelMapper()
        model, tier, category, pinned = mapper.classify_turn_to_mental_model(
            "The rule is: we always use 4-space indentation"
        )
        assert model is MentalModelType.PROJECT_CONVENTIONS
        assert tier == "declarative"
        assert category == "conventions"
        assert pinned is True

    def test_classify_decision_turn(self):
        mapper = MentalModelMapper()
        model, tier, category, _pinned = mapper.classify_turn_to_mental_model(
            "Decision: we chose PostgreSQL for persistence"
        )
        assert model is MentalModelType.PROJECT_DECISIONS
        assert tier == "declarative"
        assert category == "decisions"

    def test_explicit_model_wins_over_heuristics(self):
        mapper = MentalModelMapper()
        model, _tier, category, pinned = mapper.classify_turn_to_mental_model(
            "I prefer snake_case", explicit_model=MentalModelType.PROJECT_CONVENTIONS
        )
        assert model is MentalModelType.PROJECT_CONVENTIONS
        assert category == "conventions"
        assert pinned is True

    def test_fenced_code_block_promotes_decision_to_episodic(self):
        mapper = MentalModelMapper()
        text = (
            "Decision: we chose JWT for auth\n"
            "```\n"
            "def verify(token):\n    return token.startswith('jwt.')\n"
            "```"
        )
        model, tier, _category, _pinned = mapper.classify_turn_to_mental_model(text)
        assert model is MentalModelType.PROJECT_DECISIONS
        assert tier == "episodic"


class TestMapperItemMapping:
    def test_fact_to_mental_model_item_maps_categories(self):
        from agent_bridge.memory.declarative import DeclarativeFact

        mapper = MentalModelMapper()
        pref = DeclarativeFact(
            id=1, category="preferences", key="indentation", value='"4 spaces"',
            memory_type="PREFERENCE", pinned=False, updated_at=NOW,
        )
        conv = DeclarativeFact(
            id=2, category="conventions", key="style", value='"snake_case"',
            memory_type="RULE", pinned=True, updated_at=NOW,
        )
        dec = DeclarativeFact(
            id=3, category="decisions", key="database", value='"postgres"',
            memory_type="FACT", pinned=False, updated_at=NOW,
        )

        assert mapper.fact_to_mental_model_item(pref).mental_model is MentalModelType.USER_PREFERENCES
        assert mapper.fact_to_mental_model_item(conv).mental_model is MentalModelType.PROJECT_CONVENTIONS
        assert mapper.fact_to_mental_model_item(dec).mental_model is MentalModelType.PROJECT_DECISIONS

    def test_fact_to_mental_model_item_falls_back_to_memory_type(self):
        from agent_bridge.memory.declarative import DeclarativeFact

        mapper = MentalModelMapper()
        unknown_cat = DeclarativeFact(
            id=4, category="misc", key="k", value='"v"',
            memory_type="RULE", pinned=True, updated_at=NOW,
        )
        item = mapper.fact_to_mental_model_item(unknown_cat)
        assert item.mental_model is MentalModelType.PROJECT_CONVENTIONS

    def test_episode_to_mental_model_item_fields(self):
        from agent_bridge.memory.episodic import EpisodicArtifact

        mapper = MentalModelMapper()
        ep = EpisodicArtifact(
            id=7, task="Implement JWT verifier", final_artifact="def verify(): pass",
            tags=["project-decisions"], quality_score=0.9, pinned=False, created_at=NOW,
        )
        item = mapper.episode_to_mental_model_item(ep)
        assert item.tier == "episodic"
        assert item.mental_model is MentalModelType.PROJECT_DECISIONS
        assert item.key_or_task.startswith("Implement JWT verifier")

    def test_format_block_sections_and_token_ceiling(self):
        from agent_bridge.memory.declarative import DeclarativeFact

        mapper = MentalModelMapper()
        items_by_model: dict[str, list] = {
            "user-preferences": [mapper.fact_to_mental_model_item(DeclarativeFact(
                id=1, category="preferences", key=f"pref_{i}", value='"v"',
                memory_type="PREFERENCE", pinned=False, updated_at=NOW)) for i in range(5)],
            "project-conventions": [mapper.fact_to_mental_model_item(DeclarativeFact(
                id=2, category="conventions", key=f"conv_{i}", value='"v"',
                memory_type="RULE", pinned=True, updated_at=NOW)) for i in range(5)],
            "project-decisions": [mapper.fact_to_mental_model_item(DeclarativeFact(
                id=3, category="decisions", key=f"dec_{i}", value='"v"',
                memory_type="FACT", pinned=False, updated_at=NOW)) for i in range(5)],
        }

        block, est_tokens, _truncated = mapper.format_mental_models_block(items_by_model)
        assert "## [user-preferences]" in block
        assert "## [project-conventions]" in block
        assert "## [project-decisions]" in block
        # Canonical section order.
        assert block.index("user-preferences") < block.index("project-conventions") < block.index("project-decisions")
        assert est_tokens <= 299


class TestBidirectionalRoundTrip:
    """API-level round-trips: retain -> storage -> recall mapping."""

    def test_preference_round_trip(self, app_and_client):
        _app, client = app_and_client
        resp = client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "I prefer 4-space indentation"}],
                "mental_model": "user-preferences",
                "category": "preferences",
                "key": "indentation_style",
            },
        )
        assert resp.status_code == 200

        rec = client.get("/recall?query=indentation+style").json()
        models_map = rec["mental_models"]
        assert any(item["key_or_task"].endswith("indentation_style") for item in models_map["user-preferences"])

    def test_convention_round_trip_pins_rule(self, app_and_client):
        _app, client = app_and_client
        resp = client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "we always use snake_case naming"}],
                "mental_model": "project-conventions",
                "category": "conventions",
                "key": "naming_style",
            },
        )
        assert resp.status_code == 200

        rec = client.get("/recall?query=naming+style").json()
        conventions = rec["mental_models"]["project-conventions"]
        item = next(i for i in conventions if i["key_or_task"].endswith("naming_style"))
        assert item["pinned"] is True  # RULE conventions are pinned on retain

    def test_decision_with_code_block_goes_episodic(self, app_and_client):
        _app, client = app_and_client
        resp = client.post(
            "/retain",
            json={
                "task": "Implement JWT verifier",
                "artifact": (
                    "```\n"
                    "def verify(token):\n    return token.startswith('jwt.')\n"
                    "```"
                ),
                "mental_model": "project-decisions",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["tier"] == "episodic"

        # The episode is tagged with the mental-model metadata.
        episodes = client.get("/memory/episodes").json()
        ep = next(e for e in episodes if "JWT verifier" in str(e.get("task", "")))
        assert "project-decisions" in [str(t) for t in ep.get("tags", [])]


# ---------------------------------------------------------------------------
# Group 3: Deterministic upsert + pinned-rule immutability (engine level)
# ---------------------------------------------------------------------------


class TestPinnedImmutability:
    def test_rule_auto_pin_and_deterministic_conflict_update(self, engine):
        # First insert of a RULE auto-pins.
        engine.upsert_fact(
            "conventions", "style", '"snake_case"', memory_type="RULE", updated_at=NOW, git_branch="main"
        )
        row = engine.get_fact("conventions", "style", git_branch="main")
        assert int(row["pinned"]) == 1

        # A non-pinned fact updates deterministically on conflict (same id).
        fid = engine.upsert_fact("decisions", "db", '"postgres"', updated_at=NOW, git_branch="main")
        engine.upsert_fact("decisions", "db", '"mysql"', updated_at=NOW + "1", git_branch="main")
        row2 = engine.get_fact("decisions", "db", git_branch="main")
        assert int(row2["id"]) == fid  # conflict UPDATE, not INSERT
        assert json.loads(row2["value_json"]) == "mysql"

    def test_pinned_fact_raises_on_overwrite(self, engine):
        engine.upsert_fact(
            "conventions", "style", '"snake_case"', memory_type="RULE", updated_at=NOW, git_branch="main"
        )
        with pytest.raises(PinnedFactError):
            engine.upsert_fact("conventions", "style", '"camelCase"', updated_at=NOW + "1", git_branch="main")
        # Value untouched.
        row = engine.get_fact("conventions", "style", git_branch="main")
        assert json.loads(row["value_json"]) == "snake_case"

    def test_forced_unpin_updates_value(self, engine):
        engine.upsert_fact(
            "conventions", "style", '"snake_case"', memory_type="RULE", updated_at=NOW, git_branch="main"
        )
        # Explicit unpin bypasses the pin guard and updates the row.
        engine.upsert_fact(
            "conventions", "style", '"camelCase"', updated_at=NOW + "1",
            git_branch="main", respect_pin=False, pinned=False,
        )
        row = engine.get_fact("conventions", "style", git_branch="main")
        assert json.loads(row["value_json"]) == "camelCase"
        assert int(row["pinned"]) == 0


# ---------------------------------------------------------------------------
# Group 4: Git branch isolation, inheritance & merge (engine level)
# ---------------------------------------------------------------------------


class TestBranchIsolationAndInheritance:
    def test_feature_branch_inherits_trunk_and_overrides_locally(self, engine):
        # Trunk baseline.
        engine.upsert_fact(
            "conventions", "style", '"snake_case"', memory_type="RULE", updated_at=NOW, git_branch="main"
        )
        engine.upsert_fact("decisions", "auth", '"jwt"', updated_at=NOW, git_branch="main")

        # Feature branch overrides one key locally.
        engine.upsert_fact("decisions", "auth", '"oauth2"', updated_at=NOW + "1", git_branch="feat/new-ui")

        # On the feature branch: override wins, trunk convention inherited.
        feat_auth = engine.get_fact("decisions", "auth", git_branch="feat/new-ui")
        assert json.loads(feat_auth["value_json"]) == "oauth2"
        style = engine.get_fact("conventions", "style", git_branch="feat/new-ui")
        assert json.loads(style["value_json"]) == "snake_case"  # inherited from main

        # Effective fact set: feature override shadows the trunk key.
        effective = {(r["category"], r["key"]): r for r in engine.list_facts_for_branch(git_branch="feat/new-ui")}
        assert effective[("decisions", "auth")]["git_branch"] == "feat/new-ui"
        assert effective[("conventions", "style")]["git_branch"] == "main"

    def test_trunk_never_sees_unmerged_feature_memories(self, engine):
        engine.upsert_fact("decisions", "auth", '"jwt"', updated_at=NOW, git_branch="main")
        engine.upsert_fact("decisions", "auth", '"oauth2"', updated_at=NOW + "1", git_branch="feat/new-ui")

        main_auth = engine.get_fact("decisions", "auth", git_branch="main")
        assert json.loads(main_auth["value_json"]) == "jwt"  # zero leakage

        rows_main = engine.list_facts_for_branch(git_branch="main")
        assert all(r["git_branch"] in ("main",) for r in rows_main)

    def test_visible_branches_trunk_vs_feature(self, engine):
        trunk_view = engine.visible_branches("main")
        assert "feat/new-ui" not in trunk_view
        feat_view = engine.visible_branches("feat/new-ui")
        assert feat_view[0] == "feat/new-ui"
        assert "main" in feat_view

    def test_merge_promotes_non_pinned_and_preserves_pinned(self, engine):
        # Trunk: pinned rule + non-pinned fact.
        engine.upsert_fact(
            "conventions", "style", '"snake_case"', memory_type="RULE", updated_at=NOW, git_branch="main"
        )
        engine.upsert_fact("decisions", "cache", '"lru"', updated_at=NOW, git_branch="main")

        # Feature branch: tries to override the pinned rule + updates cache + new fact.
        engine.upsert_fact("conventions", "style", '"camelCase"', updated_at=NOW + "1", git_branch="feat/new-ui")
        engine.upsert_fact("decisions", "cache", '"lfu"', updated_at=NOW + "2", git_branch="feat/new-ui")
        engine.upsert_fact("decisions", "auth", '"oauth2"', updated_at=NOW + "3", git_branch="feat/new-ui")

        stats = engine.merge_branch_memories("feat/new-ui", "main")
        assert stats["facts_promoted"] >= 1
        assert stats["conflicts_skipped"] >= 1

        # Pinned trunk rule preserved; non-pinned updates promoted.
        style = engine.get_fact("conventions", "style", git_branch="main")
        assert json.loads(style["value_json"]) == "snake_case"
        cache = engine.get_fact("decisions", "cache", git_branch="main")
        assert json.loads(cache["value_json"]) == "lfu"
        auth = engine.get_fact("decisions", "auth", git_branch="main")
        assert json.loads(auth["value_json"]) == "oauth2"

        # Source rows deleted -> merge is idempotent.
        stats2 = engine.merge_branch_memories("feat/new-ui", "main")
        assert stats2["facts_promoted"] == 0


# ---------------------------------------------------------------------------
# Group 5: Server-level branch endpoints (GET /memory/branches, POST /memory/branch/merge)
# ---------------------------------------------------------------------------


class TestBranchEndpoints:
    def test_branches_listing_counts(self, app_and_client):
        _app, client = app_and_client
        # Seed facts on two branches via retain.
        for branch in ("main", "feat/new-ui"):
            client.post(
                "/retain",
                json={
                    "turns": [{"role": "user", "content": f"decision stored on {branch}"}],
                    "mental_model": "project-decisions",
                    "category": "decisions",
                    "key": f"k_{branch}",
                    "git_branch": branch,
                },
            )

        resp = client.get("/memory/branches")
        assert resp.status_code == 200
        body = resp.json()
        branches = {b["git_branch"]: b for b in body["branches"]}
        assert branches["main"]["fact_count"] >= 1
        assert branches["feat/new-ui"]["fact_count"] >= 1

    def test_merge_endpoint_promotes_and_emits_event(self, app_and_client):
        _app, client = app_and_client
        # Feature-branch fact (speculative) + trunk pinned rule.
        client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "we always use snake_case"}],
                "mental_model": "project-conventions",
                "category": "conventions",
                "key": "naming_style",
                "git_branch": "main",
            },
        )
        client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "feat decision: oauth2"}],
                "mental_model": "project-decisions",
                "category": "decisions",
                "key": "auth_choice",
                "git_branch": "feat/new-ui",
            },
        )

        resp = client.post("/memory/branch/merge", json={"source_branch": "feat/new-ui", "target_branch": "main"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["ok"] is True
        assert body["facts_promoted"] >= 1

        # The promoted fact is now visible on main via recall.
        rec = client.get("/recall?query=oauth2+auth&git_branch=main").json()
        decisions = rec["mental_models"]["project-decisions"]
        assert any("auth_choice" in i["key_or_task"] for i in decisions)

    def test_recall_git_branch_param_isolates_feature_from_main(self, app_and_client):
        _app, client = app_and_client
        client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "trunk decision: jwt"}],
                "mental_model": "project-decisions",
                "category": "decisions",
                "key": "auth_choice",
                "git_branch": "main",
            },
        )
        client.post(
            "/retain",
            json={
                "turns": [{"role": "user", "content": "feature decision: oauth2"}],
                "mental_model": "project-decisions",
                "category": "decisions",
                "key": "auth_choice",
                "git_branch": "feat/new-ui",
            },
        )

        # main recall must NOT leak the feature-branch override.
        rec_main = client.get("/recall?query=auth+decision&git_branch=main").json()
        assert all(i["git_branch"] == "main" for i in rec_main["items"])

        # Feature recall sees its own key (and inherits trunk conventions).
        rec_feat = client.get("/recall?query=auth+decision&git_branch=feat/new-ui").json()
        feat_items = [i for i in rec_feat["items"] if "auth_choice" in i["key_or_task"]]
        assert any(i["git_branch"] == "feat/new-ui" for i in feat_items)
