"""Fixed, bounded CoreNGN MCP tool handlers; no caller-supplied HTTP endpoints."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any, Protocol

MAX_FANOUT_REPOS = 4
MAX_STATUS_REPOS = 20
MAX_RESULT_BYTES = 12_000
_SCOPE = re.compile(r"[0-9a-f]{12}")
_PROJECT = re.compile(r"[A-Za-z0-9_-]+")
_RETAIN_REASONS = frozenset({
    "sandbox_violation", "incomplete_fact", "empty_payload_after_strip", "system1_discard",
    "transient_ephemeral_filtered", "empty_payload", "sensitive_data_rejected", "sensitive_key_ambiguous",
})


class Transport(Protocol):
    def request(
        self, method: str, path: str, *, query: Mapping[str, str] | None = None, payload: Any = None
    ) -> tuple[int, Any]: ...


Handler = Callable[[Transport, dict[str, Any]], dict[str, Any]]


class ToolError(RuntimeError):
    """A static tool validation or upstream failure message."""


def _get(transport: Transport, path: str, **params: Any) -> dict[str, Any]:
    status, data = transport.request("GET", path, query={key: str(value) for key, value in params.items()})
    if not 200 <= status < 300 or not isinstance(data, dict):
        raise ToolError("CoreNGN did not return a successful graph response")
    return data


def _items(data: dict[str, Any], key: str) -> list[Any]:
    items = data.get(key)
    return items if isinstance(items, list) else []


def _project_recall(transport: Transport, args: dict[str, Any]) -> dict[str, Any]:
    """Recall from one project's bank, where the daemon drops memories unrelated to the query."""
    project = args["project"]
    if not _PROJECT.fullmatch(project):
        raise ToolError("Invalid project name")
    payload = {"max_tokens": 299, "limit": 10, **{key: value for key, value in args.items() if key != "project"}}
    status, data = transport.request("POST", f"/v1/default/banks/{project}/recall", payload=payload)
    if not 200 <= status < 300 or not isinstance(data, dict):
        raise ToolError("CoreNGN recall failed")
    return {key: data[key] for key in ("results", "total", "code_context") if key in data}


def _recall(transport: Transport, args: dict[str, Any]) -> dict[str, Any]:
    if "project" in args:
        return _project_recall(transport, args)
    status, data = transport.request("POST", "/recall", payload={"max_tokens": 299, "limit": 10, **args})
    if not 200 <= status < 300 or not isinstance(data, dict):
        raise ToolError("CoreNGN recall failed")
    return {key: data[key] for key in ("context_payload", "estimated_tokens", "items", "code_context", "truncated")
            if key in data}


def _retain(transport: Transport, args: dict[str, Any]) -> dict[str, Any]:
    payload = {key: value for key, value in args.items() if key not in ("text", "project")}
    if "project" in args:
        payload["repo_identifier"] = args["project"]
    payload["artifact"] = args["text"]
    if "key" in args:
        payload["value"] = args["text"]
    status, data = transport.request("POST", "/retain", payload=payload)
    if not isinstance(data, dict):
        raise ToolError("CoreNGN retain failed")
    http_ok = 200 <= status < 300
    result: dict[str, Any] = {"retained": http_ok and data.get("retained") is True}
    reason = data.get("reason")
    if isinstance(reason, str) and reason in _RETAIN_REASONS:
        result["reason"] = reason
    if reason in ("sensitive_data_rejected", "sensitive_key_ambiguous"):
        result["categories"] = [name for name in _items(data, "categories")[:16]
                                if isinstance(name, str) and 0 < len(name) <= 64 and name.isprintable()]
    if result["retained"] and type(data.get("record_id")) is int:
        result["record_id"] = data["record_id"]
    if not http_ok:
        result["error"] = "retain_failed"
    return result


def _repos(status: dict[str, Any]) -> list[dict[str, Any]]:
    return [row for row in _items(status, "repos") if isinstance(row, dict)
            and isinstance(row.get("scope"), str) and _SCOPE.fullmatch(row["scope"])]


def _status(transport: Transport, _args: dict[str, Any]) -> dict[str, Any]:
    repos = _repos(_get(transport, "/graph/status"))
    fields = ("scope", "root", "branch", "indexed_at", "files_count", "nodes_count", "edges_count")
    return {"repos": [{key: row[key] for key in fields if key in row} for row in repos[:MAX_STATUS_REPOS]],
            "total_repos": len(repos), "truncated": len(repos) > MAX_STATUS_REPOS}


def _search(transport: Transport, args: dict[str, Any]) -> dict[str, Any]:
    params = {"q": args["query"], "limit": args.get("limit", 10)}
    if "kind" in args:
        params["kind"] = args["kind"]
    if "repo" in args:
        data = _get(transport, "/graph/search", repo=args["repo"], **params)
        return {"scope": data.get("scope"), "nodes": _items(data, "nodes")[:params["limit"]]}
    repos = _repos(_get(transport, "/graph/status"))
    scopes = list(dict.fromkeys(row["scope"] for row in repos if row.get("indexed_at", True)))
    selected = scopes[:MAX_FANOUT_REPOS]
    buckets, failed = [], []
    for scope in selected:
        try:
            data = _get(transport, "/graph/search", repo=scope, **params)
            buckets.append(_items(data, "nodes")[:params["limit"]])
        except RuntimeError:
            failed.append(scope)
    if selected and len(failed) == len(selected):
        raise ToolError("CoreNGN search failed in every selected repository")
    # Interleave so the first repository cannot consume the global result budget.
    nodes = [bucket[i] for i in range(params["limit"]) for bucket in buckets if i < len(bucket)]
    return {"nodes": nodes[:params["limit"]], "searched_repos": selected, "failed_repos": failed,
            "truncated": len(scopes) > len(selected) or len(nodes) > params["limit"]}


def _impact(transport: Transport, args: dict[str, Any]) -> dict[str, Any]:
    params = {"depth": 4, "limit": 20, **args}
    scope, separator, _ = args["node"].partition("::")
    if "repo" not in args and separator and _SCOPE.fullmatch(scope):
        params["repo"] = scope
    return _get(transport, "/graph/impact", **params)


def _text(max_length: int = 1024) -> dict[str, Any]:
    return {"type": "string", "minLength": 1, "maxLength": max_length}


def _integer(maximum: int) -> dict[str, Any]:
    return {"type": "integer", "minimum": 1, "maximum": maximum}


def _encode(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _respond(data: dict[str, Any], *, is_error: bool = False) -> dict[str, Any]:
    text = _encode(data)
    raw = text.encode("utf-8")
    if len(raw) > MAX_RESULT_BYTES:
        preview = raw[:MAX_RESULT_BYTES // 4].decode("utf-8", errors="ignore")
        text = _encode({"truncated": True, "preview": preview})
    return {"isError": is_error, "content": [{"type": "text", "text": text}]}


def _spec(description: str, handler: Handler, required: tuple[str, ...] = (), **fields: Any) -> tuple:
    schema = {"type": "object", "properties": fields, "required": list(required), "additionalProperties": False}

    def invoke(transport: Transport, args: dict[str, Any]) -> dict[str, Any]:
        if set(args) - fields.keys() or not all(key in args for key in required):
            return _respond({"error": "invalid_arguments"}, is_error=True)
        for key, value in args.items():
            rule = fields[key]
            match rule["type"]:
                case "string":
                    valid = isinstance(value, str) and bool(value.strip()) and len(value) <= rule["maxLength"]
                case "integer":
                    valid = type(value) is int and 1 <= value <= rule["maximum"]
                case _:
                    valid = isinstance(value, bool)
            if not valid:
                return _respond({"error": "invalid_arguments"}, is_error=True)
        try:
            data = handler(transport, args)
        except RuntimeError:
            return _respond({"error": "daemon_request_failed"}, is_error=True)
        return _respond(data, is_error="error" in data)

    return description, schema, invoke


TOOL_SPECS = {
    "corengn_recall": _spec("Recall relevant CoreNGN memories. Pass project (the repository folder name) to get only "
                            "memories that match the query; without it, pinned memories come first",
                            _recall, ("query",), query=_text(4096), project=_text(128),
                            max_tokens=_integer(299), limit=_integer(20), include_code_context={"type": "boolean"},
                            repo_identifier=_text(), git_branch=_text()),
    "corengn_retain": _spec("Store text or an explicit key/value fact. Pass project (the repository folder name), "
                            "otherwise it is filed under the daemon's own repository",
                            _retain, ("text",), text=_text(8192), project=_text(128),
                            key=_text(256), category=_text(128), pinned={"type": "boolean"}),
    "corengn_code_search": _spec("Search indexed code symbols", _search, ("query",), query=_text(4096),
                                 repo=_text(), limit=_integer(20), kind=_text(64)),
    "corengn_code_impact": _spec("Inspect relationships and callers of an indexed node", _impact, ("node",),
                                 node=_text(), repo=_text(), depth=_integer(6), limit=_integer(50)),
    "corengn_code_status": _spec("List indexed repository status", _status),
}
