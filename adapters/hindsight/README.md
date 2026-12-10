# CoreNGN Hindsight Adapter

This directory contains the configuration template that links a **Hindsight-compatible agent orchestrator** to a local
**CoreNGN Exobrain** daemon. The daemon is a Hindsight-compatible, zero-VRAM REST/SSE/WS
server: it persists durable memory into SQLite WAL tiers and streams every transaction on a
real-time tracer bus.

## 1. Start the CoreNGN daemon

From the repository root (or with `corengn` installed from `engine/`):

```bash
# Bind to localhost only (default) — safe for single-machine development.
corengn serve --host 127.0.0.1 --port 8765

# For a non-loopback bind, first set CORENGN_AUTH_TOKEN securely in the environment.
# A token allows the listener to start; it does not change the allowed Host headers.
```

The daemon prints its bind address and the endpoint map:

```
CoreNGN Exobrain daemon starting on http://127.0.0.1:8765
Endpoints: /health  /models  /recall  /retain
Streams:   /ws/tracer (WS)  /ws/tracer/sse + /telemetry/stream (SSE)
```

Verify it is up before connecting your agent:

```bash
curl -s http://127.0.0.1:8765/health | python3 -m json.tool
# → { "status": "ok", "wal_status": "WAL", "vram_bytes_used": 0, ... }
```

## 2. Connect your agent to the daemon

Copy `config.sample.yml` into your agent’s configuration and adjust:

| Key | Meaning | Default |
| --- | ------- | ------- |
| `provider` | Memory backend identifier — must be `hindsight`. | `hindsight` |
| `endpoint` | Base URL of the running daemon. | `http://127.0.0.1:8765` |
| `auto_retain` | Automatically POST durable turns to `/retain`. | `true` |
| `retain_frequency_turns` | Retain at most once every N conversation turns (rate limit). | `3` |
| `token_ceiling` | Hard recall ceiling — responses are strictly `< 300` tokens. | `299` |
| `mental_models` | Which mental models to expose on `/recall`. | all three |

### Localhost (same machine)

```yaml
memory:
  provider: hindsight
  endpoint: http://127.0.0.1:8765
```

### Tailscale (remote / multi-machine)

Direct requests using a Tailscale IP or MagicDNS name are not supported by the default Host-header policy. For remote use, keep the daemon bound to loopback and use a trusted tunnel with a loopback endpoint on the client. If a token is configured, send it as a Bearer credential on protected requests. The daemon does not enable wildcard CORS.

## 3. Observe live memory transactions

Every retain/recall/merge is broadcast on the tracer bus. Three transports:

**WebSocket (richest — replay + commands):**

```bash
# Terminal with websocat, or any WS client:
websocat ws://127.0.0.1:8765/ws/tracer
```

On connect you receive a `welcome` frame containing the last 200 events (ring-buffer replay),
then live frames as they happen:

```json
{"type":"event","event_id":"…","seq":42,"timestamp":"2026-10-22T15:30:00+00:00",
 "event_type":"memory_transaction","thread_id":"retain:a1b2c3d4","status":"ok",
 "payload":{"action":"retain","tier":"declarative","record_id":7,
            "mental_model":"project-conventions","repo_identifier":"…","git_branch":"main"}}
```

**Server-Sent Events (simplest — great for `curl` / browser `<EventStream>`):**

```bash
# Live tracer frames:
curl -N http://127.0.0.1:8765/ws/tracer/sse

# Periodic telemetry metrics (CPU/memory/session counters):
curl -N http://127.0.0.1:8765/telemetry/stream
```

**Quick HTTP probes:**

```bash
# What does the daemon currently hold for a query? (< 300 token context payload)
curl -s 'http://127.0.0.1:8765/recall?query=deploy+conventions' | python3 -m json.tool

# Which Mental Models + runtimes are active?
curl -s http://127.0.0.1:8765/models | python3 -m json.tool

# Per-branch fact/episode counts (Git branch isolation):
curl -s http://127.0.0.1:8765/memory/branches | python3 -m json.tool
```

**Sending UTF-8 JSON from Windows:** Save the request body as a UTF-8 file (without a BOM), then send its bytes directly. In PowerShell, invoke `curl.exe` to avoid aliasing:

```powershell
curl.exe http://127.0.0.1:8765/retain -H "Content-Type: application/json" --data-binary "@retain.json"
```

A content-type header does not convert an already misencoded body. For programmatic clients, serialize JSON directly as UTF-8. Check `retained: true` before treating a successful HTTP response as confirmation of persistence.

## 4. Mental Models & branch isolation

The daemon maps the three mental models onto CoreNGN declarative tiers:

| Mental model | Category | Memory type | Semantics |
| ------------ | -------- | ----------- | --------- |
| `user-preferences` | `preferences` | `PREFERENCE` | Stylistic, mutable preferences. |
| `project-conventions` | `conventions` | `RULE` | Immutable constraints (auto-pinned). |
| `project-decisions` | `decisions` | `FACT` | Recorded architectural decisions & experiences. |

Every fact/episode is scoped by `(repo_identifier, git_branch)`. Recall resolves the visible
branches from the live Git context; retain writes to the requested branch (defaulting to the
active one). Feature-branch memories can be promoted into trunk via:

```bash
curl -s -X POST http://127.0.0.1:8765/memory/branch/merge \
  -H 'Content-Type: application/json' \
  -d '{"source_branch":"feature/x","target_branch":"main"}'
```

Promotion respects pinned-rule immutability on the target and emits a live `memory_transaction`
event with `action="branch_merge"`.

## 5. Troubleshooting

| Symptom | Check |
| ------- | ----- |
| `/health` unreachable from the agent | Confirm `--host` matches the interface the agent uses (localhost vs Tailscale IP). |
| Retains not appearing in recall | Ensure `auto_retain: true`, and that turns contain durable content (transient `<thinking>`/tracebacks are stripped before persist). |
| Recall payload looks truncated | Expected — every response is hard-capped at `< 300` tokens (`token_ceiling`). Raise the query specificity, not the ceiling. |
| `409 pinned_memory_conflict` on retain | A pinned rule already exists for that `(repo, branch, category, key)`; pass `pinned=false` to unpin first or use `/memory/pin`. |
