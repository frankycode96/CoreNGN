#!/usr/bin/env bash
# CoreNGN UI — Linux deployment launcher.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="$ROOT_DIR/artifacts/linux-x64/CoreNGN.UI.Desktop"

if [[ ! -x "$BIN" ]]; then
  echo "error: published binary not found at $BIN" >&2
  exit 1
fi

export CORENGN_DAEMON_URL="${CORENGN_DAEMON_URL:-http://127.0.0.1:8766}"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

if [[ -z "${WAYLAND_DISPLAY:-}" ]]; then
    ACTIVE_WAYLAND="$(find "$XDG_RUNTIME_DIR" -maxdepth 1 -name "wayland-*" -type s 2>/dev/null | head -n 1 | xargs -r basename || true)"
    if [[ -n "$ACTIVE_WAYLAND" ]]; then
        export WAYLAND_DISPLAY="$ACTIVE_WAYLAND"
    fi
fi

if [[ -z "${XAUTHORITY:-}" ]]; then
    ACTIVE_XAUTH="$(find "$XDG_RUNTIME_DIR" -maxdepth 1 -name "xauth_*" -type f 2>/dev/null | head -n 1 || true)"
    if [[ -n "$ACTIVE_XAUTH" ]]; then
        export XAUTHORITY="$ACTIVE_XAUTH"
    elif [[ -f "$HOME/.Xauthority" ]]; then
        export XAUTHORITY="$HOME/.Xauthority"
    fi
fi

export DISPLAY="${DISPLAY:-:1}"

exec "$BIN" "$@"
