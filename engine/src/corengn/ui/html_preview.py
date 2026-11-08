"""CoreNGN HTML dashboard preview (self-contained, zero-VRAM).

Renders a static, dependency-free HTML5 dashboard from the local memory engine:
declarative facts plus Repo Truth drift diffs. Mirrors the data sources of the
``rich`` snapshot renderer in :mod:`agent_bridge.ui.tui`.
"""

from __future__ import annotations

import html as _html
from typing import Any

from agent_bridge.memory.declarative import DeclarativeMemoryStore
from agent_bridge.memory.engine import LocalMemoryEngine


def render_html_dashboard(engine: LocalMemoryEngine, query: str = "") -> str:
    """Render a self-contained HTML5 dashboard page for the local memory engine."""
    from corengn.ui.tui import compute_repo_truth_diffs

    decl = DeclarativeMemoryStore(engine)
    facts = decl.list_facts(limit=100, all_branches=True)
    diffs = compute_repo_truth_diffs(engine)

    fact_rows = "\n".join(
        f"<tr><td>{_html.escape(str(f.key))}</td>"
        f"<td>{_html.escape(str(f.category))}</td>"
        f"<td class='val'>{_html.escape(_fact_text(f.value))}</td></tr>"
        for f in facts
    )
    diff_rows = "\n".join(
        "<tr><td>{}</td><td>{}</td></tr>".format(
            _html.escape(str(d.get("path", d))), _html.escape(str(d.get("status", "")))
        )
        for d in diffs
    )

    return (
        "<!DOCTYPE html>\n<html lang='en'><head><meta charset='utf-8'>\n"
        "<title>CoreNGN Dashboard</title>\n<style>"
        "body{font-family:system-ui,sans-serif;margin:2rem;color:#1a1a2e}"
        "h1,h2{color:#0f3460}table{border-collapse:collapse;width:100%}"
        "td,th{border:1px solid #ccc;padding:.4rem .6rem;text-align:left;font-size:.9rem}"
        ".val{max-width:48ch;overflow-wrap:anywhere}"
        "</style></head><body>\n"
        f"<h1>CoreNGN Dashboard</h1>\n<p>{_html.escape(query)}</p>\n"
        f"<h2>Declarative Facts ({len(facts)})</h2>\n"
        "<table><tr><th>Key</th><th>Category</th><th>Value</th></tr>"
        f"{fact_rows}</table>\n"
        f"<h2>Repo Truth Drift ({len(diffs)})</h2>\n"
        "<table><tr><th>Path</th><th>Status</th></tr>"
        f"{diff_rows}</table>\n</body></html>\n"
    )


def _fact_text(value: Any) -> str:
    """Serialize a fact value for display (dicts/lists as JSON)."""
    import json

    if isinstance(value, (dict, list)):
        return json.dumps(value, indent=2)
    return str(value)
