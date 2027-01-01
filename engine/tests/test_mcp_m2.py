"""Verify fixed MCP adapters against recorded calls and an isolated stdio subprocess."""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread

from adapters.mcp.mcp_tools import MAX_FANOUT_REPOS, MAX_RESULT_BYTES, TOOL_SPECS


class Transport:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []

    def request(self, method, path, **kwargs):
        self.calls.append((method, path, kwargs))
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


def invoke(tool, transport, **arguments):
    _, _, handler = TOOL_SPECS[f"corengn_{tool}"]
    result = handler(transport, arguments)
    text = result["content"][0]["text"]
    assert len(text.encode("utf-8")) <= MAX_RESULT_BYTES
    return result["isError"], json.loads(text)


def test_memory_tool_mappings_and_safe_rejection():
    transport = Transport([
        (200, {"context_payload": "caffè", "items": [], "mental_models": {"unused": []}}),
        (200, {"retained": True, "record_id": 5}),
        (422, {"retained": False, "reason": "sensitive_data_rejected", "categories": ["email address"],
               "detail": "mock leaked token", "system1_verdict": {"violations": ["mock leaked token"]}}),
    ])
    assert invoke("recall", transport, query="perché", max_tokens=50) == (
        False, {"context_payload": "caffè", "items": []},
    )
    assert invoke("retain", transport, text="regola", key="indent") == (False, {"retained": True, "record_id": 5})
    assert invoke("retain", transport, text="raw") == (True, {
        "retained": False, "reason": "sensitive_data_rejected", "categories": ["email address"],
        "error": "retain_failed",
    })
    assert transport.calls == [
        ("POST", "/recall", {"payload": {"query": "perché", "max_tokens": 50, "limit": 10}}),
        ("POST", "/retain", {"payload": {"artifact": "regola", "key": "indent", "value": "regola"}}),
        ("POST", "/retain", {"payload": {"artifact": "raw"}}),
    ]


def test_project_scopes_memory_tools():
    transport = Transport([
        (200, {"results": [{"id": "1", "text": "nota"}], "memories": [{"id": "1"}], "total": 1}),
        (200, {"retained": True, "record_id": 6}),
    ])
    assert invoke("recall", transport, query="coda", project="Forgia3D") == (
        False, {"results": [{"id": "1", "text": "nota"}], "total": 1},
    )
    assert invoke("retain", transport, text="nota", key="k", project="Forgia3D") == (
        False, {"retained": True, "record_id": 6},
    )
    assert invoke("recall", transport, query="coda", project="../admin")[0]
    assert transport.calls == [
        ("POST", "/v1/default/banks/Forgia3D/recall", {"payload": {"query": "coda", "max_tokens": 299, "limit": 10}}),
        ("POST", "/retain", {"payload": {
            "artifact": "nota", "key": "k", "value": "nota", "repo_identifier": "Forgia3D",
        }}),
    ]


def test_graph_mappings_and_bounded_cross_repo_search():
    scopes = [f"{index:012x}" for index in range(MAX_FANOUT_REPOS + 3)]
    status = {"repos": [{"scope": scope} for scope in scopes], "active_job": {"error": "private"}}
    transport = Transport([(200, status)] + [(200, {"nodes": [{"node_id": scope}]}) for scope in scopes])
    error, data = invoke("code_search", transport, query="handler", limit=2)
    assert not error
    assert data == {"nodes": [{"node_id": scope} for scope in scopes[:2]], "searched_repos": scopes[:MAX_FANOUT_REPOS],
                    "failed_repos": [], "truncated": True}
    assert transport.calls == [("GET", "/graph/status", {"query": {}})] + [
        ("GET", "/graph/search", {"query": {"repo": scope, "q": "handler", "limit": "2"}})
        for scope in scopes[:MAX_FANOUT_REPOS]
    ]
    transport = Transport([(200, status), (200, {"nodes": [1, 2]}), (200, {"target": "example"})])
    assert invoke("code_status", transport)[1]["repos"] == status["repos"]
    assert invoke("code_search", transport, query="name", repo=scopes[1], limit=1)[1]["nodes"] == [1]
    node = f"{scopes[0]}::example"
    assert invoke("code_impact", transport, node=node, depth=2) == (False, {"target": "example"})
    assert transport.calls[-1] == ("GET", "/graph/impact", {"query": {
        "repo": scopes[0], "node": node, "depth": "2", "limit": "20",
    }})


def test_cross_repo_search_skips_unindexed_scopes_and_reports_failures_safely():
    first, second, pending = (f"{index:012x}" for index in range(3))
    status = {"repos": [
        {"scope": pending, "indexed_at": None}, {"scope": first, "indexed_at": "recent"},
        {"scope": second, "indexed_at": "recent"},
    ]}
    transport = Transport([
        (200, status), RuntimeError("dummy secret"),
        (200, {"nodes": [{"node_id": f"{second}::example"}]}),
    ])
    error, result = invoke("code_search", transport, query="example")
    assert not error
    assert result["searched_repos"] == [first, second] and result["failed_repos"] == [first]
    assert result["nodes"] == [{"node_id": f"{second}::example"}]
    assert "dummy secret" not in json.dumps(result)
    empty = Transport([(200, {"repos": []})])
    assert invoke("code_search", empty, query="example")[1]["nodes"] == []
    assert len(empty.calls) == 1


def test_arguments_are_strict_and_errors_do_not_echo_daemon_body():
    transport = Transport([(500, {"detail": "dummy secret"}), (200, {"context_payload": "à" * MAX_RESULT_BYTES})])
    for tool, args in [("code_status", {"url": "http://other"}), ("code_search", {"query": "abc", "limit": True}),
                       ("retain", {"text": " "}), ("code_impact", {"node": "abc", "depth": 100})]:
        assert invoke(tool, transport, **args) == (True, {"error": "invalid_arguments"})
    assert not transport.calls
    assert invoke("recall", transport, query="safe") == (True, {"error": "daemon_request_failed"})
    error, body = invoke("recall", transport, query="safe")
    assert not error and body["truncated"] is True
    assert "à" in body["preview"]


def test_subprocess_stdio_lists_exact_tools_and_preserves_utf8(tmp_path):
    calls = []

    class LocalDaemonStub(BaseHTTPRequestHandler):
        def log_message(self, _format, *args):
            pass

        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((self.path, self.headers["Authorization"], json.loads(raw)))
            payload = '{"context_payload":"città","items":[]}'.encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    token = tmp_path / "token"
    token.write_text("mock-token\n", encoding="utf-8")
    script = Path(__file__).resolve().parents[2] / "adapters" / "mcp" / "corengn_mcp.py"
    with HTTPServer(("127.0.0.1", 0), LocalDaemonStub) as stub:
        worker = Thread(target=stub.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        worker.start()
        messages = [
            {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                                          "clientInfo": {"name": "fixture", "version": "1"}}},
            {"method": "notifications/initialized"}, {"id": 2, "method": "tools/list"},
            {"id": 3, "method": "tools/call", "params": {"name": "corengn_recall", "arguments": {"query": "perché"}}},
        ]
        data = "".join(json.dumps({"jsonrpc": "2.0", **message}, ensure_ascii=False) + "\n" for message in messages)
        try:
            result = subprocess.run(  # noqa: S603 - fixed adapter script with temporary loopback fixtures
                [sys.executable, str(script)], input=data.encode(), capture_output=True, check=True, timeout=10,
                env={**os.environ, "CORENGN_URL": f"http://127.0.0.1:{stub.server_port}",
                     "CORENGN_TOKEN_FILE": str(token), "PYTHONIOENCODING": "ascii"},
            )
        finally:
            stub.shutdown()
            worker.join(timeout=2)
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    assert [reply["id"] for reply in replies] == [1, 2, 3]
    assert {tool["name"] for tool in replies[1]["result"]["tools"]} == {
        "corengn_recall", "corengn_retain", "corengn_code_search", "corengn_code_status", "corengn_code_impact",
    }
    assert all(tool["inputSchema"]["additionalProperties"] is False for tool in replies[1]["result"]["tools"])
    assert json.loads(replies[2]["result"]["content"][0]["text"])["context_payload"] == "città"
    assert not result.stderr and b"mock-token" not in result.stdout
    assert calls == [("/recall", "Bearer mock-token", {"query": "perché", "max_tokens": 299, "limit": 10})]
