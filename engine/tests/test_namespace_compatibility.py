"""Verify that orchestrator state remains compatible across import paths."""

import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "first,second",
    [
        ("agent_bridge.orchestrator.state", "corengn.orchestrator.state"),
        ("corengn.orchestrator.state", "agent_bridge.orchestrator.state"),
    ],
)
def test_orchestrator_state_import_order(first: str, second: str) -> None:
    script = """
import sys
from importlib import import_module
from typing import get_type_hints

first, second = map(import_module, sys.argv[1:])
shared = import_module("corengn._orchestrator_state")
for name in ("AuditEntry", "BridgeGraphState", "BridgeGraphUpdates"):
    assert getattr(first, name) is getattr(second, name) is getattr(shared, name)

assert shared.AuditEntry.__required_keys__ == {"node", "event", "details"}
assert shared.BridgeGraphUpdates.__required_keys__ == set()
assert shared.BridgeGraphState.__required_keys__ == {"task"}
assert shared.BridgeGraphState.__optional_keys__ == shared.BridgeGraphUpdates.__optional_keys__
assert get_type_hints(shared.BridgeGraphState)["audit_trail"] == list[shared.AuditEntry]
assert get_type_hints(shared.BridgeGraphState)["task"] is str
"""
    result = subprocess.run(
        [sys.executable, "-c", script, first, second],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
