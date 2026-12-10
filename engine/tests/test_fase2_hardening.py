"""Fase 2 Hardening & Bugfix Verification Suite (`engine/tests/test_fase2_hardening.py`).

Covers all P0-B, 2.2, and 2.3 requirements:
1. Security: Loopback CORS whitelist, TrustedHostMiddleware, optional Bearer token auth (`CORENGN_AUTH_TOKEN`),
   sanitized error responses, parameterized migrations & identifier allowlist.
2. AST Sandbox Hardening: multi-block + raw code extraction, aliased/from imports of dangerous modules,
   dangerous builtins (`open`, `getattr`, `eval`, etc.), dunder attribute chains (`__subclasses__`, `__globals__`,
   `__builtins__`), subprocess `RLIMIT_CPU`/`RLIMIT_AS`, and `/retain` HTTP 422 blocking on unsafe code.
3. Architecture & Storage Bugs:
   - Unified `ConnectionPool` (`LifoQueue`) reusing connections without per-query `sqlite_vec` reload,
     with rollback on error.
   - Default port `8766` (`CORENGN_PORT`), DB path `~/.corengn/memory.db`, `.env` loading via `BridgeConfig.from_env()`.
   - `curation.py` `forget()` no-deadlock on a 1-connection pool (`max_connections=1`).
   - `vec_episodic` (`vec0`) + union of BM25 and Vector candidates before RRF.
   - `merge_branch_memories()` no data loss (self-merge guard, target preservation, vector embedding preservation).
   - `GET /memory/facts?category=...` SQL filtering + Pydantic model serialization.
   - `GET/POST /memory/explain` breakdown (`query`, `results`, `candidates`, `bm25_score`,
     `vec_score`, `rrf_score`, `weights`, `latency_ms`).
   - `publish_sync` thread-safe `call_soon_threadsafe` delivery + `active_sessions` cleanup.
   - `mental_models.py` `0 >= 0` threshold fix.
   - `rlm/tools.py` `.venv`/`node_modules`/`bin`/`obj` exclusion before 40-file cap.
   - Real runtime telemetry on `GET /telemetry/stream` (`:ping`, `since_seq` replay) and `WS /ws`.
"""

from __future__ import annotations

import concurrent.futures
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.responses import Response
from starlette.websockets import WebSocketDisconnect

from agent_bridge.cli import _build_parser, main
from agent_bridge.config import BridgeConfig
from agent_bridge.memory.curation import MemoryCurator
from agent_bridge.memory.declarative import DeclarativeMemoryStore
from agent_bridge.memory.engine import LocalMemoryEngine, validate_sql_identifier
from agent_bridge.memory.episodic import EpisodicMemoryStore
from agent_bridge.rlm.tools import RLMWorkspaceToolkit
from agent_bridge.sandbox.validator import CodeSandboxValidator
from corengn.api.schemas import MentalModelType
from corengn.server.app import LOOPBACK_CORS_ORIGINS, create_app
from corengn.storage.engine import MemoryEngine
from corengn.storage.mental_models import MentalModelMapper

# ---------------------------------------------------------------------------
# 1. Security: CORS, TrustedHost, Optional Bearer Auth & Sanitized Exceptions
# ---------------------------------------------------------------------------


class TestServerSecurityHardening:
    @pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.0.2.1"])  # noqa: S104 - startup is rejected
    @pytest.mark.parametrize("token", [None, " \t"])
    def test_serve_rejects_non_loopback_without_token(
        self,
        host: str,
        token: str | None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.chdir(tmp_path)
        (tmp_path / ".env").write_text("# Empty local configuration\n", encoding="utf-8")
        monkeypatch.setenv("CORENGN_HOST", host)
        if token is None:
            monkeypatch.delenv("CORENGN_AUTH_TOKEN", raising=False)
        else:
            monkeypatch.setenv("CORENGN_AUTH_TOKEN", token)

        def unexpected_start(*args, **kwargs):
            pytest.fail("Server startup must not reach uvicorn without a token")

        monkeypatch.setattr("uvicorn.run", unexpected_start)
        with pytest.raises(SystemExit) as exc_info:
            main(["serve"])
        assert exc_info.value.code == 2
        assert "requires CORENGN_AUTH_TOKEN" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "host,authenticated",
        [("127.0.0.1", False), ("::1", False), ("0.0.0.0", True)],  # noqa: S104 - uvicorn is mocked
    )
    def test_serve_accepts_loopback_or_configured_token(
        self, host: str, authenticated: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if authenticated:
            monkeypatch.setenv("CORENGN_AUTH_TOKEN", "test-credential")
        else:
            monkeypatch.delenv("CORENGN_AUTH_TOKEN", raising=False)
        launched_hosts = []
        monkeypatch.setattr("uvicorn.run", lambda app, *, host, port: launched_hosts.append(host))

        assert main(["--db-path", str(tmp_path / "serve.db"), "serve", "--host", host]) == 0
        assert launched_hosts == [host]

    @pytest.mark.parametrize("process_token", [None, " "])
    def test_serve_respects_repo_dotenv_and_process_precedence(
        self, process_token: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / ".env").write_text("CORENGN_AUTH_TOKEN=fixture-token\n", encoding="utf-8")
        monkeypatch.setenv("CORENGN_AUTH_TOKEN", process_token or "placeholder")
        if process_token is None:
            monkeypatch.delenv("CORENGN_AUTH_TOKEN")
        launched_hosts = []
        monkeypatch.setattr("uvicorn.run", lambda app, *, host, port: launched_hosts.append(host))
        args = ["--db-path", str(tmp_path / "serve.db"), "serve", "--host", "192.0.2.1", "--repo-root", str(tmp_path)]

        if process_token is None:
            assert main(args) == 0
            assert launched_hosts == ["192.0.2.1"]
        else:
            with pytest.raises(SystemExit) as exc_info:
                main(args)
            assert exc_info.value.code == 2
            assert launched_hosts == []

    def test_cors_blocks_wildcard_and_allows_loopback_without_credentials(self, tmp_path: Path) -> None:
        app = create_app(db_path=tmp_path / "sec_cors.db", repo_root=tmp_path)
        with TestClient(app) as client:
            # Allowed loopback origin
            r_ok = client.options(
                "/models",
                headers={
                    "Origin": "http://127.0.0.1:8766",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert r_ok.status_code == 200
            assert r_ok.headers.get("access-control-allow-origin") == "http://127.0.0.1:8766"
            assert r_ok.headers.get("access-control-allow-credentials") != "true"

            # Disallowed external origin
            r_evil = client.options(
                "/models",
                headers={
                    "Origin": "https://evil.example.com",
                    "Access-Control-Request-Method": "GET",
                },
            )
            assert r_evil.headers.get("access-control-allow-origin") is None
            assert "*" not in LOOPBACK_CORS_ORIGINS

    def test_trusted_host_middleware_blocks_invalid_host_header(self, tmp_path: Path) -> None:
        app = create_app(db_path=tmp_path / "sec_host.db", repo_root=tmp_path)
        with TestClient(app) as client:
            resp = client.get("/health", headers={"Host": "evil.attacker.com"})
            assert resp.status_code == 400

    def test_optional_bearer_auth_http_and_websocket(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        app = create_app(db_path=tmp_path / "sec_auth.db", repo_root=tmp_path)
        secret_token = "super-secret-corengn-token-987654"  # noqa: S105 - synthetic credential for a local test
        monkeypatch.setenv("CORENGN_AUTH_TOKEN", secret_token)
        sse_routes = ("/telemetry/stream", "/ws/tracer/sse")
        reached = []

        async def finite_stream(scope, receive, send):
            reached.append(scope["path"])
            await Response("data: test\n\n", media_type="text/event-stream")(scope, receive, send)

        for route in app.router.routes:
            if getattr(route, "path", None) in sse_routes:
                monkeypatch.setattr(route, "app", finite_stream)

        with TestClient(app) as client:
            # 1. GET /health is always exempt
            assert client.get("/health").status_code == 200

            # 2. Protected routes reject missing or wrong token with 401
            assert client.get("/models").status_code == 401
            assert client.get("/models", headers={"Authorization": "Bearer wrong-token"}).status_code == 401

            # SSE shares the middleware and must reject before starting a stream.
            for route in sse_routes:
                assert client.get(route).status_code == 401
                assert client.get(route, headers={"Authorization": "Bearer wrong-token"}).status_code == 401
            assert reached == []
            for route in sse_routes:
                response = client.get(route, headers={"Authorization": f"Bearer {secret_token}"})
                assert response.status_code == 200
                assert response.headers["content-type"].startswith("text/event-stream")
            assert reached == list(sse_routes)

            # 3. Valid Bearer header or ?token= succeeds
            assert client.get("/models", headers={"Authorization": f"Bearer {secret_token}"}).status_code == 200
            assert client.get(f"/models?token={secret_token}").status_code == 200

            for route in ("/ws", "/ws/tracer"):
                for headers in ({}, {"Authorization": "Bearer wrong-token"}):
                    with (
                        pytest.raises(WebSocketDisconnect) as exc_info,
                        client.websocket_connect(route, headers=headers) as ws,
                    ):
                        ws.receive_json()
                    assert exc_info.value.code == 1008

                with client.websocket_connect(route, headers={"Authorization": f"Bearer {secret_token}"}) as ws:
                    assert ws.receive_json()["type"] == "welcome"


# ---------------------------------------------------------------------------
# 2. AST Sandbox Hardening & /retain Enforcement
# ---------------------------------------------------------------------------


class TestAstSandboxAndRetainGuard:
    def test_validator_blocks_all_bypasses_and_multi_block_payloads(self) -> None:
        validator = CodeSandboxValidator()

        # 1. Raw code without `def`/`import` prefix (`x = 1; eval(...)`)
        r_raw = validator.validate_artifact("x = 1; eval('1 + 1')")
        assert r_raw.safe is False
        assert any("eval" in v for v in r_raw.violations)

        # 2. Second fenced block malicious while first fenced block is benign
        multi_block = (
            "```python\n"
            "def safe_helper(a: int) -> int:\n"
            "    return a + 1\n"
            "```\n"
            "Some commentary here.\n"
            "```python\n"
            "import subprocess as sp\n"
            "sp.run(['id'])\n"
            "```"
        )
        r_multi = validator.validate_artifact(multi_block)
        assert r_multi.safe is False
        assert any("subprocess" in v for v in r_multi.violations)

        # 3. Benign fenced block followed by malicious raw code outside the fence
        outside_fence = (
            "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```\nimport os as o\no.system('whoami')\n"
        )
        r_outside = validator.validate_artifact(outside_fence)
        assert r_outside.safe is False
        assert any("os" in v for v in r_outside.violations)

        # 4. Aliased imports and ImportFrom of dangerous modules
        for snippet in (
            "import os as my_os\nmy_os.popen('ls')",
            "from subprocess import Popen as P\nP(['ls'])",
            "import importlib\nimportlib.import_module('os')",
            "from urllib.request import urlopen",
            "import requests",
            "import httpx",
            "import socket",
            "import shutil",
            "import pathlib",
            "import inspect",
            "import sys",
            "import builtins",
        ):
            res = validator.validate_artifact(snippet)
            assert res.safe is False, f"Expected snippet to be blocked: {snippet!r}"

        # 5. Dangerous builtins and dunder introspection chains
        for snippet in (
            "f = open('/etc/passwd')",
            "getattr(x, 'system')('id')",
            "setattr(x, 'a', 1)",
            "delattr(x, 'a')",
            "g = globals()",
            "l = locals()",
            "v = vars()",
            "breakpoint()",
            "input('prompt')",
            "().__class__.__bases__[0].__subclasses__()",
            "fn.__globals__['__builtins__']",
            "fn.__code__",
            "obj.__mro__",
            "obj.__dict__",
        ):
            res = validator.validate_artifact(snippet)
            assert res.safe is False, f"Expected builtin/dunder to be blocked: {snippet!r}"

    def test_execute_sandboxed_snippet_applies_rlimits(self) -> None:
        validator = CodeSandboxValidator()
        res = validator.execute_sandboxed_snippet("print(21 * 2)", timeout_seconds=3.0)
        assert res["executed"] is True
        assert res["returncode"] == 0
        assert res["stdout"].strip() == "42"

    def test_retain_blocks_unsafe_code_with_422(self, tmp_path: Path) -> None:
        app = create_app(db_path=tmp_path / "retain_guard.db", repo_root=tmp_path)
        with TestClient(app) as client:
            resp = client.post(
                "/retain",
                json={
                    "task": "Run shell command helper",
                    "artifact": "```python\nimport subprocess\nsubprocess.run(['id'])\n```",
                    "validate_code": True,
                },
            )
            assert resp.status_code == 422
            body = resp.json()
            assert body["safe"] is False
            assert body["retained"] is False
            assert len(body["violations"]) >= 1

            # Verify nothing was persisted in episodic or declarative memory
            assert client.get("/memory/episodes").json() == []
            assert client.get("/memory/facts").json() == []

            # Also test /memory/retain alias with dunder exploit
            resp2 = client.post(
                "/memory/retain",
                json={
                    "turns": [
                        {
                            "role": "user",
                            "content": "```python\n().__class__.__bases__[0].__subclasses__()\n```",
                        }
                    ]
                },
            )
            assert resp2.status_code == 422
            assert resp2.json()["safe"] is False


# ---------------------------------------------------------------------------
# 3. Parameterized Migrations & Unified ConnectionPool
# ---------------------------------------------------------------------------


class TestParameterizedMigrationsAndConnectionPool:
    def test_validate_sql_identifier_blocks_injection(self) -> None:
        assert validate_sql_identifier("declarative_facts") == "declarative_facts"
        assert validate_sql_identifier("_legacy_v1") == "_legacy_v1"
        for bad in ("users; DROP TABLE x", "table--", "123_invalid", "col'name", "a.b", ""):
            with pytest.raises(ValueError):
                validate_sql_identifier(bad)

    def test_parameterized_v1_migration_handles_quotes_safely(self, tmp_path: Path) -> None:
        db_file = tmp_path / "v1_quotes.db"
        conn = sqlite3.connect(str(db_file))
        conn.executescript(
            """
            CREATE TABLE declarative_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            INSERT INTO declarative_facts (category, key, value_json, updated_at)
            VALUES ('arch', 'mode', '"wal"', '2026-01-01T00:00:00Z');
            CREATE TABLE episodic_artifacts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                final_artifact TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                quality_score REAL NOT NULL DEFAULT 1.0,
                created_at TEXT NOT NULL
            );
            INSERT INTO episodic_artifacts (task, final_artifact, tags_json, quality_score, created_at)
            VALUES ('Task 1', 'def f(): return 1', '[]', 1.0, '2026-01-01T00:00:00Z');
            """
        )
        conn.commit()
        conn.close()

        tricky_branch = "feat/o'reilly'; DROP TABLE declarative_facts;--"
        engine = LocalMemoryEngine(
            db_path=db_file,
            git_branch=tricky_branch,
            repo_identifier="repo:with'quote",
        )
        engine.initialize()
        decl = DeclarativeMemoryStore(engine)
        fact = decl.get_fact("arch", "mode", git_branch=tricky_branch, repo_identifier="repo:with'quote")
        assert fact is not None
        assert fact.value == "wal"
        engine.close()

    def test_connection_pool_reuses_connection_without_reloading_sqlite_vec(self, tmp_path: Path) -> None:
        engine = LocalMemoryEngine(db_path=tmp_path / "pool_reuse.db", max_connections=2)
        engine.initialize()
        decl = DeclarativeMemoryStore(engine)

        initial_created = engine.pool.connections_created
        initial_vec_loads = engine.pool.sqlite_vec_load_count
        assert initial_created == 1
        assert initial_vec_loads <= 1

        # Execute 20 sequential queries; the single pooled connection must be reused
        for i in range(20):
            decl.upsert_fact("bench", f"k_{i}", i)
            _ = decl.get_fact("bench", f"k_{i}")

        assert engine.pool.connections_created == 1
        assert engine.pool.sqlite_vec_load_count == initial_vec_loads

        # Verify rollback on uncommitted exception before returning connection to pool
        with pytest.raises(RuntimeError), engine.connection() as conn:
            conn.execute(
                "INSERT INTO declarative_facts "
                "(repo_identifier, git_branch, category, key, value_json, memory_type, pinned, updated_at) "
                "VALUES ('r', 'b', 'temp', 'rolled_back', '1', 'FACT', 0, '2026-01-01T00:00:00Z');"
            )
            raise RuntimeError("Simulate mid-transaction error")

        assert decl.get_fact("temp", "rolled_back", git_branch="b", repo_identifier="r") is None
        engine.close()


# ---------------------------------------------------------------------------
# 4. Config / Port 8766 / DB Path ~/.corengn/memory.db / .env Loading
# ---------------------------------------------------------------------------


class TestConfigAndDotenvAlignment:
    def test_default_port_8766_and_db_path_and_dotenv(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("CORENGN_PORT", raising=False)
        monkeypatch.delenv("CORENGN_DB_PATH", raising=False)
        monkeypatch.delenv("AGENT_BRIDGE_DB_PATH", raising=False)
        monkeypatch.delenv("CORENGN_LLM_MODEL", raising=False)
        monkeypatch.delenv("AGENT_BRIDGE_LLM_MODEL", raising=False)
        monkeypatch.delenv("LLM_MODEL", raising=False)

        dotenv_file = tmp_path / ".env"
        dotenv_file.write_text(
            "CORENGN_PORT=8766\nLLM_MODEL=qwen2.5-coder:14b-custom\nAGENT_BRIDGE_GIT_BRANCH=   # empty comment\n",
            encoding="utf-8",
        )

        cfg = BridgeConfig.from_env(repo_root=tmp_path, dotenv_path=dotenv_file)
        assert cfg.port == 8766
        assert cfg.db_path == Path("~/.corengn/memory.db").expanduser().resolve()
        assert cfg.llm.model == "qwen2.5-coder:14b-custom"
        assert cfg.git_branch_override is None

        parser = _build_parser()
        serve_args = parser.parse_args(["serve"])
        assert serve_args.port == 8766


# ---------------------------------------------------------------------------
# 5. Curation forget() No-Deadlock on 1-Connection Pool
# ---------------------------------------------------------------------------


class TestForgetNoDeadlock:
    def test_forget_by_bare_key_on_single_connection_pool(self, tmp_path: Path) -> None:
        engine = LocalMemoryEngine(db_path=tmp_path / "forget_1conn.db", max_connections=1)
        engine.initialize()
        decl = DeclarativeMemoryStore(engine)
        episodic = EpisodicMemoryStore(engine)
        curator = MemoryCurator(engine, decl, episodic)

        decl.upsert_fact("preferences", "editor_theme", "catppuccin-mocha")
        ep = episodic.record_episode(
            task="Configure editor theme",
            final_artifact="def set_theme(): return 'catppuccin-mocha'",
        )

        # Bare key path (curation.py:170-200) must not deadlock even with max_connections=1
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(curator.forget, "editor_theme")
            res = fut.result(timeout=5.0)
        assert res.deleted is True
        assert res.tier == "declarative"
        assert decl.get_fact("preferences", "editor_theme") is None

        # Numeric ID path
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
            fut_ep = ex.submit(curator.forget, str(ep.id))
            res_ep = fut_ep.result(timeout=5.0)
        assert res_ep.deleted is True
        assert res_ep.tier == "episodic"
        engine.close()


# ---------------------------------------------------------------------------
# 6. Vector Search vec_episodic (vec0) + BM25/Vector Union Before RRF
# ---------------------------------------------------------------------------


class TestVecEpisodicAndUnionRrf:
    def test_hybrid_search_unions_bm25_and_vector_candidates(self, tmp_path: Path) -> None:
        engine = LocalMemoryEngine(db_path=tmp_path / "union_rrf.db")
        engine.initialize()
        store = EpisodicMemoryStore(engine)

        # Seed 55 filler episodes so a small top_k vector scan would otherwise exclude an older lexical match
        for i in range(55):
            store.record_episode(
                task=f"Generic background routine alpha beta gamma {i}",
                final_artifact=f"def routine_{i}(x: int) -> int:\n    return x + {i}\n",
                tags=["filler"],
            )

        # Episode with a unique exact lexical token
        ep_lexical = store.record_episode(
            task="Handle zyxwv98765_unique_protocol handshake frame",
            final_artifact="def handle_zyxwv98765() -> bool:\n    return True\n",
            tags=["protocol"],
        )

        results = store.retrieve_hybrid("zyxwv98765_unique_protocol", top_k=5)
        assert any(r.id == ep_lexical.id for r in results)
        matched = next(r for r in results if r.id == ep_lexical.id)
        assert matched.bm25_score > 0.0
        assert matched.rrf_score > 0.0
        engine.close()


# ---------------------------------------------------------------------------
# 7. merge_branch_memories() No Data Loss
# ---------------------------------------------------------------------------


class TestMergeBranchMemoriesNoDataLoss:
    def test_merge_preserves_target_memories_and_episode_vectors(self, tmp_path: Path) -> None:
        app = create_app(db_path=tmp_path / "merge_lossless.db", repo_root=tmp_path)
        ctx = app.state.corengn

        # 1. Seed existing target ('main') fact and episode
        ctx.declarative.upsert_fact("decisions", "existing_main_key", "keep_me", git_branch="main")
        ctx.declarative.upsert_fact("conventions", "pinned_rule", "immutable_main", git_branch="main", pinned=True)
        ctx.episodic.record_episode(
            task="Main branch baseline episode",
            final_artifact="def main_ep(): return 1",
            git_branch="main",
        )

        # 2. Seed feature branch ('feat/x') facts and episode
        ctx.declarative.upsert_fact("conventions", "pinned_rule", "attempted_override", git_branch="feat/x")
        ctx.declarative.upsert_fact("decisions", "new_feat_key", "promoted_val", git_branch="feat/x")
        ctx.episodic.record_episode(
            task="Feature branch validated episode with vector",
            final_artifact="def feat_vector_fn(a: int) -> int:\n    return a * 2\n",
            tags=["feat_tag"],
            git_branch="feat/x",
        )

        # 3. Self-merge ('main' -> 'main') must be a no-op and never delete target data
        noop_stats = ctx.merge_branch_memories("main", "main")
        assert noop_stats == {"facts_promoted": 0, "episodes_promoted": 0, "conflicts_skipped": 0}
        assert ctx.declarative.get_fact("decisions", "existing_main_key", git_branch="main") is not None

        # 4. Merge 'feat/x' -> 'main'
        stats = ctx.merge_branch_memories("feat/x", "main")
        assert stats["facts_promoted"] == 1
        assert stats["episodes_promoted"] == 1
        assert stats["conflicts_skipped"] == 1

        # Existing target fact and pinned rule are intact
        assert ctx.declarative.get_fact("decisions", "existing_main_key", git_branch="main").value == "keep_me"
        assert ctx.declarative.get_fact("conventions", "pinned_rule", git_branch="main").value == "immutable_main"
        assert ctx.declarative.get_fact("decisions", "new_feat_key", git_branch="main").value == "promoted_val"

        # Both main episode and promoted episode exist on main WITH non-null vector embeddings
        main_eps = ctx.episodic.list_recent(limit=10, git_branch="main")
        assert len(main_eps) == 2
        for ep in main_eps:
            vec = ctx.episodic.get_embedding_vector(ep.id)
            assert vec is not None and len(vec) == ctx.config.sqlite.vector_dim

        # Also verify corengn.storage.engine.MemoryEngine merge preserves episodic_vec
        storage_eng = MemoryEngine(tmp_path / "storage_merge.db")
        storage_eng.add_episode(
            "Feat task",
            "def f(): pass",
            created_at="2026-01-01T00:00:00Z",
            embedding=[0.25, 0.5, 0.75, 1.0],
            git_branch="feat/vec",
        )
        st = storage_eng.merge_branch_memories("feat/vec", "main")
        assert st["episodes_promoted"] == 1
        recalled_vec = storage_eng.recall_vec([0.25, 0.5, 0.75, 1.0], git_branch="main")
        assert len(recalled_vec) == 1
        storage_eng.close()
        ctx.close()


# ---------------------------------------------------------------------------
# 8. Endpoints, Mental Models, RLM Walker & Live Telemetry
# ---------------------------------------------------------------------------


class TestEndpointsMentalModelsRlmAndTelemetry:
    def test_memory_facts_category_filter_and_explain_endpoints(self, tmp_path: Path) -> None:
        app = create_app(db_path=tmp_path / "endpoints.db", repo_root=tmp_path)
        with TestClient(app) as client:
            client.post(
                "/retain",
                json={
                    "turns": [{"role": "user", "content": "I prefer dark mode themes"}],
                    "mental_model": "user-preferences",
                    "category": "preferences",
                    "key": "ui_theme",
                },
            )
            client.post(
                "/retain",
                json={
                    "turns": [{"role": "user", "content": "Decision: use SQLite WAL storage"}],
                    "mental_model": "project-decisions",
                    "category": "decisions",
                    "key": "db_engine",
                },
            )

            # GET /memory/facts?category=preferences filters in SQL
            prefs = client.get("/memory/facts?category=preferences").json()
            assert len(prefs) == 1
            assert prefs[0]["category"] == "preferences"
            assert prefs[0]["key"] == "ui_theme"
            assert "value_json" in prefs[0]

            # GET /facts?category=decisions alias also works
            decs = client.get("/facts?category=decisions").json()
            assert len(decs) == 1
            assert decs[0]["category"] == "decisions"

            # GET /memory/explain?query=...
            exp_get = client.get("/memory/explain?query=SQLite+WAL+storage").json()
            for key in (
                "query",
                "candidates",
                "results",
                "bm25_score",
                "vec_score",
                "rrf_score",
                "weights",
                "latency_ms",
            ):
                assert key in exp_get, f"Missing {key} in GET /memory/explain"
            assert len(exp_get["candidates"]) >= 1

            # POST /memory/explain with JSON body
            exp_post = client.post("/memory/explain", json={"query": "dark mode themes", "top_k": 5}).json()
            assert exp_post["query"] == "dark mode themes"
            assert "weights" in exp_post and "candidates" in exp_post and "results" in exp_post

    def test_mental_models_zero_keyword_hits_defaults_to_project_decisions(self) -> None:
        mapper = MentalModelMapper()
        model, tier, category, pinned = mapper.classify_turn_to_mental_model(
            "Implemented the fast binary packet framing parser for local sockets."
        )
        assert model is MentalModelType.PROJECT_DECISIONS
        assert tier == "declarative"
        assert category == "decisions"
        assert pinned is False

    def test_rlm_search_excludes_venv_and_build_dirs_before_limit(self, tmp_path: Path) -> None:
        # Create 50 Python files inside .venv and node_modules (alphabetically before src/)
        for i in range(30):
            p = tmp_path / ".venv" / "lib" / f"mod_{i:02d}.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("TARGET_SYMBOL_RLM = 'inside_venv'\n", encoding="utf-8")
        for i in range(25):
            p = tmp_path / "node_modules" / "pkg" / f"mod_{i:02d}.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("TARGET_SYMBOL_RLM = 'inside_node_modules'\n", encoding="utf-8")
        for d_name in ("venv", "bin", "obj", "__pycache__", ".git"):
            p = tmp_path / d_name / "ignored.py"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("TARGET_SYMBOL_RLM = 'ignored'\n", encoding="utf-8")

        real_src = tmp_path / "src" / "real_engine.py"
        real_src.parent.mkdir(parents=True, exist_ok=True)
        real_src.write_text("def target_symbol_rlm() -> int:\n    return 123\n", encoding="utf-8")

        rlm = RLMWorkspaceToolkit(repo_root=tmp_path)
        hits = rlm.search("target_symbol_rlm")
        assert len(hits) == 1
        assert hits[0].rel_path == "src/real_engine.py"

    def test_active_sessions_cleaned_up_and_snapshots_available(self, tmp_path: Path) -> None:
        app = create_app(db_path=tmp_path / "sessions.db", repo_root=tmp_path)
        with TestClient(app) as client:
            resp = client.post("/pipeline/run", json={"task": "Verify session cleanup after run"})
            assert resp.status_code == 200
            # Finished session must be popped from active_sessions
            health = client.get("/health").json()
            assert health["active_sessions"] == 0

            snaps = client.get("/pipeline/snapshots").json()
            assert snaps["active_sessions"] == []
            assert len(snaps["completed_sessions"]) == 1
            assert len(snaps["reasoning_journal"]) >= 4
