"""MCP M1: isolated loopback transport and UTF-8 stdio framing."""

import io
import json
import socket
import time

import pytest
from adapters.mcp import corengn_mcp as mcp


@pytest.mark.parametrize("url", [
    "https://127.0.0.1", "http://localhost", "http://127.1", "http://2130706433", "http://[127.0.0.1]",
    "http://[::ffff:127.0.0.1]", "http://[::1%25lo]", "http://0.0.0.0", "http://127.0.0.1:0",
    "http://127.0.0.1:65536", "http://127.0.0.1@8.8.8.8", "http://127.0.0.1/?", "http://127.0.0.1/#",
    "http://127.0.0.1/path", "http://127.0.0.1\n", "http://[::1",
])
def test_configuration_rejects_nonliteral_origins(url):
    with pytest.raises(ValueError):
        mcp.LocalTransport(url)


def test_ipv6_and_token_file_validation(tmp_path):
    transport = mcp.LocalTransport("http://[0:0:0:0:0:0:0:1]:8766/")
    assert (transport.host, transport.port) == ("::1", 8766)
    token = tmp_path / "token"
    for value in (b"", b"abc\r\nInjected: invalid", b"x" * (mcp.MAX_TOKEN_BYTES + 1)):
        token.write_bytes(value)
        with pytest.raises(ValueError):
            mcp.LocalTransport("http://127.0.0.1", token_file=str(token))
    with pytest.raises(ValueError):
        mcp.LocalTransport("http://127.0.0.1", token_file=str(tmp_path))


@pytest.fixture
def http_pair(monkeypatch):
    client, peer = socket.socketpair()
    setsockopt = socket.socket.setsockopt

    def set_option(sock, level, option, *args):
        if sock is client and level == socket.IPPROTO_TCP and option == socket.TCP_NODELAY:
            return  # The socketpair substitutes for TCP only in these tests.
        setsockopt(sock, level, option, *args)

    monkeypatch.setattr(socket.socket, "setsockopt", set_option)
    with client, peer:
        yield client, peer


def test_direct_http_sends_utf8_and_bearer_without_proxy(monkeypatch, tmp_path, http_pair):
    token = tmp_path / "token"
    token.write_bytes(b"mock-secret\n")
    monkeypatch.setenv("HTTP_PROXY", "http://not-a-proxy.invalid:80")
    client, peer = http_pair
    with client, peer:
        calls = []

        def connect(address, *args, **kwargs):
            calls.append(address)
            return client

        monkeypatch.setattr(socket, "create_connection", connect)
        content = '{"reply":"città"}'.encode()
        peer.sendall(f"HTTP/1.1 200 OK\r\nContent-Length: {len(content)}\r\n\r\n".encode() + content)
        transport = mcp.LocalTransport("http://127.0.0.1:8766", token_file=str(token))
        assert transport.request("POST", "/retain", payload={"value": "perché"}) == (200, {"reply": "città"})
        received = bytearray()
        while data := peer.recv(4096):
            received.extend(data)
        assert calls == [("127.0.0.1", 8766)]
        assert received.startswith(b"POST /retain HTTP/1.1\r\n")
        assert b"Authorization: Bearer mock-secret" in received
        assert received.endswith('{"value":"perché"}'.encode())


@pytest.mark.parametrize(("wire", "error"), [
    (b"HTTP/1.1 302 Found\r\nLocation: http://8.8.8.8/\r\nContent-Length: 0\r\n\r\n", "redirect"),
    (b"HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\n12345678901234567", "byte limit"),
    (b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\n\xff", "failed"),
])
def test_transport_rejects_redirect_or_invalid_body_without_retry(monkeypatch, wire, error, http_pair):
    monkeypatch.setattr(mcp, "MAX_HTTP_BYTES", 16)
    client, peer = http_pair
    with client, peer:
        calls = []

        def connect(*args, **kwargs):
            calls.append(args)
            return client

        monkeypatch.setattr(socket, "create_connection", connect)
        peer.sendall(wire)
        with pytest.raises(mcp.TransportError, match=error):
            mcp.LocalTransport("http://127.0.0.1").request("GET", "/recall")
        assert len(calls) == 1


def test_transport_deadline_interrupts_waiting_socket(monkeypatch, http_pair):
    client, peer = http_pair
    with client, peer:
        monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: client)
        started = time.monotonic()
        with pytest.raises(mcp.TransportError):
            mcp.LocalTransport("http://127.0.0.1", timeout=0.05).request("GET", "/recall")
        assert 0.04 <= time.monotonic() - started < 1


def test_waiting_read_ends_even_if_shutdown_does_not_wake_it(monkeypatch, http_pair):
    client, peer = http_pair
    with client, peer:
        client.settimeout(3)  # a regression fails after 3 s instead of hanging
        monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: client)
        monkeypatch.setattr(mcp, "_shutdown", lambda sock: None)
        started = time.monotonic()
        with pytest.raises(mcp.TransportError):
            mcp.LocalTransport("http://127.0.0.1", timeout=0.05).request("GET", "/recall")
        assert time.monotonic() - started < 1


def request(method, request_id=None, **params):
    frame = {"jsonrpc": "2.0", "method": method, "params": params}
    if request_id is not None:
        frame["id"] = request_id
    return json.dumps(frame, ensure_ascii=False).encode() + b"\n"


def test_stdio_lifecycle_and_injected_tool_registry():
    def echo(_, args):
        return {"content": [{"type": "text", "text": args["text"]}]}

    session = mcp.McpSession(mcp.LocalTransport("http://127.0.0.1"), {"fixture": mcp.Tool("fixture", {}, echo)})
    source = io.BytesIO(b"".join([
        request("tools/list", 1), request("notifications/initialized"),
        request("initialize", 2, protocolVersion="unrecognized", capabilities={}, clientInfo={}),
        request("tools/list", 3), request("notifications/initialized"), request("ping", 4),
        request("tools/list", 5), request("tools/call", 6, name="fixture", arguments={"text": "città\nperché"}),
        request("tools/call", 7, name="http_proxy"), request("unknown", 8), b"\xff\n",
    ]))
    sink = io.BytesIO()
    mcp.serve(source, sink, session)
    replies = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4, 5, 6, 7, 8, None]
    assert replies[0]["error"]["code"] == replies[2]["error"]["code"] == -32000
    assert replies[1]["result"]["protocolVersion"] == mcp.PROTOCOL_VERSION
    assert replies[3]["result"] == {}
    assert [tool["name"] for tool in replies[4]["result"]["tools"]] == ["fixture"]
    assert 'città\\nperché'.encode() in sink.getvalue()
    assert [r["error"]["code"] for r in replies[-3:]] == [-32602, -32601, -32700]


def test_stdio_input_and_output_caps_use_complete_error_frames(monkeypatch):
    monkeypatch.setattr(mcp, "MAX_FRAME_BYTES", 512)
    tool = mcp.Tool("fixture", {}, lambda *_: {"content": [{"type": "text", "text": "è" * 512}]})
    session = mcp.McpSession(mcp.LocalTransport("http://127.0.0.1"), {"fixture": tool})
    source = io.BytesIO(request("initialize", 1, protocolVersion=mcp.PROTOCOL_VERSION, capabilities={}, clientInfo={})
                        + request("notifications/initialized") + request("tools/call", 2, name="fixture")
                        + b"x" * 513 + b"\n" + request("ping", 3))
    sink = io.BytesIO()
    mcp.serve(source, sink, session)
    lines = sink.getvalue().splitlines(keepends=True)
    assert len(lines) == 3 and all(len(line) <= 512 and line.endswith(b"\n") for line in lines)
    assert json.loads(lines[1])["error"]["code"] == -32000
    assert json.loads(lines[2])["error"]["code"] == -32700
