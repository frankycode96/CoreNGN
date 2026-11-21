"""Unit test suite for `corengn-kernel` shared infrastructure primitives."""

from __future__ import annotations

import ast
import asyncio
import socket
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import corengn_kernel
from corengn_kernel.llm import LocalLLMClient, clear_llm_probe_cache, probe_llm_reachable
from corengn_kernel.security import (
    SSRFError,
    configure_local_daemon_security,
    is_blocked_ip,
    require_json_content_type,
    validate_public_http_url,
)
from corengn_kernel.sse import RingEventBus, sse_comment_ping, sse_headers
from corengn_kernel.storage import (
    PoolExhaustedError,
    RemoteMountError,
    SQLiteWALPool,
    assert_local_storage,
    cosine_matrix_scores,
    pack_f32,
    rrf_fuse,
    unpack_f32,
    unpack_f32_list,
    validate_sql_identifier,
)


class TestDomainIsolation:
    def test_zero_domain_imports(self):
        """`corengn-kernel` must contain zero imports from corengn, agent_bridge, or ascore."""
        src_root = Path(corengn_kernel.__file__).resolve().parent
        forbidden = {"corengn", "agent_bridge", "ascore"}
        for py_file in src_root.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden, f"Forbidden import {alias.name} in {py_file}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {node.module} in {py_file}"


class TestStoragePrimitives:
    def test_validate_sql_identifier(self):
        assert validate_sql_identifier("WAL") == "WAL"
        assert validate_sql_identifier("academic_sources_1") == "academic_sources_1"
        with pytest.raises(ValueError):
            validate_sql_identifier("users; DROP TABLE x")
        with pytest.raises(ValueError):
            validate_sql_identifier("123invalid")

    def test_assert_local_storage_blocks_remote_mounts(self, monkeypatch, tmp_path):
        assert_local_storage(":memory:")
        assert_local_storage(tmp_path / "local.db")

        monkeypatch.setattr(
            "corengn_kernel.storage._mount_table",
            lambda: [("/mnt/nfs_share", "nfs4")],
        )
        with pytest.raises(RemoteMountError):
            assert_local_storage("/mnt/nfs_share/sub/memory.db")

    def test_sqlite_wal_pool_pragmas_init_hook_and_rollback(self, tmp_path):
        hook_calls: list[int] = []
        db_file = tmp_path / "pool.db"
        pool = SQLiteWALPool(
            db_file,
            max_connections=2,
            init_hook=lambda conn: hook_calls.append(1),
        )
        try:
            with pool.connection() as conn:
                mode = str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()
                fk = int(conn.execute("PRAGMA foreign_keys;").fetchone()[0])
                conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT);")
                conn.execute("INSERT INTO items (name) VALUES ('committed');")
            assert mode == "wal"
            assert fk == 1
            assert len(hook_calls) == 1

            # Uncommitted write on direct acquire/release must be rolled back.
            c1 = pool.acquire()
            c1.execute("INSERT INTO items (name) VALUES ('uncommitted');")
            assert c1.in_transaction
            pool.release(c1)

            with pool.connection() as conn:
                rows = conn.execute("SELECT name FROM items").fetchall()
                assert [r["name"] for r in rows] == ["committed"]

            # Pool exhaustion check.
            a = pool.acquire(timeout=0.1)
            b = pool.acquire(timeout=0.1)
            with pytest.raises(PoolExhaustedError):
                pool.acquire(timeout=0.05)
            pool.release(a)
            pool.release(b)
        finally:
            pool.close()

    def test_pack_unpack_and_vectorized_cosine(self):
        vec = np.array([3.0, 4.0, 0.0, 0.0], dtype=np.float32)
        blob = pack_f32(vec)
        unpacked = unpack_f32(blob)
        assert unpacked is not None
        assert np.allclose(unpacked, vec)
        assert unpack_f32_list(blob) == [3.0, 4.0, 0.0, 0.0]
        assert unpack_f32(None) is None
        assert unpack_f32(b"") is None

        matrix = np.array(
            [
                [3.0, 4.0, 0.0, 0.0],  # identical direction -> 1.0
                [0.0, 0.0, 5.0, 0.0],  # orthogonal -> 0.0
                [-3.0, -4.0, 0.0, 0.0],  # opposite -> -1.0
                [0.0, 0.0, 0.0, 0.0],  # zero vector -> 0.0
            ],
            dtype=np.float32,
        )
        scores = cosine_matrix_scores(matrix, vec)
        assert scores.shape == (4,)
        assert np.allclose(scores, np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32), atol=1e-5)

    def test_rrf_fuse(self):
        bm25 = [(10, 0.9), (20, 0.7), (30, 0.4)]
        vec = [(20, 0.95), (10, 0.80), (40, 0.5)]
        fused = rrf_fuse([bm25, vec], k=60)
        ids = [cid for cid, _ in fused]
        # Items 10 and 20 appear in top 2 of both rankings and tie at 1/61 + 1/62.
        assert set(ids[:2]) == {10, 20}
        assert 30 in ids and 40 in ids


class TestSSEEventBus:
    def test_ring_buffer_replay_and_threadsafe_publish(self):
        bus: RingEventBus = RingEventBus(max_events=4)
        for i in range(6):
            bus.publish_sync("step", payload={"i": i})

        assert bus.ring_size == 4
        replayed = bus.replay()
        assert [e["seq"] for e in replayed] == [3, 4, 5, 6]
        tail = bus.replay(since_seq=4)
        assert [e["seq"] for e in tail] == [5, 6]

        assert sse_comment_ping() == ":ping\n\n"
        assert sse_headers()["Cache-Control"] == "no-cache"

    def test_cross_thread_queue_delivery(self):
        async def _run():
            bus: RingEventBus = RingEventBus(max_events=10)
            q = bus.subscribe()

            def _worker():
                bus.publish_sync("from_thread", payload={"ok": True})

            t = threading.Thread(target=_worker)
            t.start()
            t.join(timeout=5)
            evt = await asyncio.wait_for(q.get(), timeout=2.0)
            bus.unsubscribe(q)
            assert evt["event_type"] == "from_thread"
            assert evt["payload"]["ok"] is True

        asyncio.run(_run())


class TestLocalLLMClient:
    def test_probe_reachable_ttl_cache_under_5ms(self, monkeypatch):
        clear_llm_probe_cache()
        calls = 0

        def fake_get(url: str, timeout: float = 1.5):
            nonlocal calls
            calls += 1
            req = httpx.Request("GET", url)
            return httpx.Response(200, json={"models": []}, request=req)

        monkeypatch.setattr(httpx, "get", fake_get)
        client = LocalLLMClient("http://127.0.0.1:11434", probe_ttl_seconds=5.0)
        assert client.probe_reachable() is True
        assert calls == 1

        t0 = time.perf_counter()
        assert client.probe_reachable() is True
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert calls == 1, "Second probe within TTL must hit cache"
        assert elapsed_ms < 5.0


class TestSecurityGuards:
    def test_ssrf_blocks_private_loopback_and_metadata_ips(self, monkeypatch):
        for bad_url in (
            "http://127.0.0.1:8775/api/health",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://172.16.5.4/secret",
            "http://192.168.1.1/router",
            "http://[::1]:8000/",
            "http://[fe80::1]/",
            "http://[fc00::1]/",
            "file:///etc/passwd",
            "ftp://example.com/file",
        ):
            with pytest.raises(SSRFError):
                validate_public_http_url(bad_url)

        assert is_blocked_ip("127.0.0.1") is True
        assert is_blocked_ip("169.254.169.254") is True
        assert is_blocked_ip("93.184.216.34") is False

        # Mock DNS resolving to public IP vs private IP
        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, type=0: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))
            ],
        )
        assert validate_public_http_url("https://example.org/paper") == "https://example.org/paper"

        monkeypatch.setattr(
            socket,
            "getaddrinfo",
            lambda host, port, type=0: [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port))
            ],
        )
        with pytest.raises(SSRFError):
            validate_public_http_url("https://rebind.attacker.example/paper")

    def test_daemon_security_middleware_and_csrf_guard(self, monkeypatch):
        monkeypatch.setenv("TEST_DAEMON_TOKEN", "secret-token-123")
        app = FastAPI()
        configure_local_daemon_security(
            app,
            bearer_token_env="TEST_DAEMON_TOKEN",
            json_csrf_paths=("/api/action",),
        )

        @app.get("/api/health")
        def health():
            return {"status": "ok"}

        @app.post("/api/action", dependencies=[Depends(require_json_content_type)])
        def action(payload: dict):
            return {"received": payload}

        client = TestClient(app)
        # Health is exempt from Bearer auth
        assert client.get("/api/health").status_code == 200
        # Missing Bearer token -> 401
        assert client.post("/api/action", json={"a": 1}).status_code == 401
        # Valid Bearer token but text/plain Content-Type (CSRF attempt) -> 415
        r_csrf = client.post(
            "/api/action",
            content='{"a": 1}',
            headers={
                "Authorization": "Bearer secret-token-123",
                "Content-Type": "text/plain",
            },
        )
        assert r_csrf.status_code == 415
        # Valid Bearer token + application/json -> 200
        r_ok = client.post(
            "/api/action",
            json={"a": 1},
            headers={"Authorization": "Bearer secret-token-123"},
        )
        assert r_ok.status_code == 200
        assert r_ok.json() == {"received": {"a": 1}}
