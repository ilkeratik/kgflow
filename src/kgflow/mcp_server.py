"""MCP server (stdio) exposing the hybrid knowledge graph in 5 compact tools.

Consolidates the surface from 10 tools (~1,185 tok/turn) down to 5 tools
(~550 tok/turn) to minimize always-on schema overhead across every agent turn.
Applying skill boosts is intentionally NOT exposed: humans run `kgflow boost apply`.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Literal

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from kgflow.engine import Engine
from kgflow.models import short_ref

INSTRUCTIONS = (
    "kgflow local Neo4j hybrid KG (code AST + Pandoc docs + rules + git + lessons). "
    "Loop: kg_context -> cited plan [ref: <id>] -> kg_verify(plan) -> "
    "kg_query(mode='impact') -> edit -> kg_ingest(paths) -> kg_verify(final) -> kg_learn."
)

mcp = _MCPServer("kgflow", instructions=INSTRUCTIONS)
_engine: Engine | None = None
MAX_MCP_CHARS = int(os.environ.get("KGFLOW_MAX_MCP_CHARS", "16000"))


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(os.environ.get("KGFLOW_PROJECT_ROOT") or os.getcwd(), log=lambda m: print(m, file=sys.stderr))
    return _engine


def _j(obj: Any) -> str:
    raw = json.dumps(obj, indent=1, default=str)
    if len(raw) <= MAX_MCP_CHARS:
        return raw
    return raw[:MAX_MCP_CHARS] + f"\n... [TRUNCATED: {len(raw)} > {MAX_MCP_CHARS} chars. Narrow query or lower k.]"


@mcp.tool()
def kg_context(task: str, token_budget: int = 3200, focus_paths: list[str] | None = None) -> str:
    """Return a token-budgeted, PPR-ranked context pack with short [ref: <id>] citations, rules, freshness, and blast radius."""
    return engine().retriever.build_context(task, token_budget=token_budget, focus_paths=focus_paths).to_prompt_markdown()


@mcp.tool()
def kg_query(
    query: str = "",
    mode: Literal["search", "symbol", "impact", "stats"] = "search",
    k: int = 10,
    types: list[str] | None = None,
) -> str:
    """Query the graph: mode='search' (hybrid RRF), 'symbol' (exact + callers/callees), 'impact' (2-hop dependents), or 'stats'."""
    e = engine()
    if mode == "stats":
        return _j(e.store.stats())
    if mode == "symbol":
        return _j(e.retriever.symbol_detail(query))
    if mode == "impact":
        ids = [r["id"] for r in e.store.exact_symbols([query])]
        return _j({"targets": [short_ref(i) for i in ids], "dependents": e.store.blast_radius(ids, limit=40)})
    hits = e.retriever.hybrid_search(query, k=k, labels=types)
    nodes = e.store.nodes_by_ids([h[0] for h in hits])
    from kgflow.retriever import save_ref_map

    save_ref_map(e.cfg, [h[0] for h in hits])
    return _j([
        {"ref": short_ref(nid), "id": nid, "score": score, "channels": ch,
         "title": (n := nodes.get(nid, {})).get("title"), "path": n.get("source_path"),
         "lines": [n.get("start_line"), n.get("end_line")] if n.get("start_line") else None}
        for nid, score, ch in hits
    ])


@mcp.tool()
def kg_verify(text: str, check_grounding: bool = True) -> str:
    """Verify citations (short/full), span freshness, file/symbol existence, arity, rules, [DEBUG-*] tags, and grounding."""
    return engine().verifier.verify(text, check_grounding=check_grounding).model_dump_json(indent=1)


@mcp.tool()
def kg_ingest(paths: list[str] | None = None, full: bool = False) -> str:
    """Incrementally index the repo; pass relative `paths` after editing files for fast refresh."""
    return _j(engine().ingestor.run(full=full, only_paths=paths or None, with_git=not paths).as_dict())


@mcp.tool()
def kg_learn(
    action: Literal["record", "propose", "audit"] = "record",
    insight: str = "",
    evidence_refs: list[str] | None = None,
    task_summary: str = "",
    anti_pattern: str = "",
    lesson_id: str = "",
    skill_name: str | None = None,
    platform: str = "kilocode",
) -> str:
    """Gated learning: action='record' (evidence-backed lesson), 'propose' (stage SKILL.md diff), or 'audit' (skill hygiene)."""
    b = engine().booster
    if action == "audit":
        return _j(b.audit_skills())
    if action == "propose":
        res = b.propose_boost(lesson_id, skill_name, platform)
        if isinstance(res, dict):
            return _j(res)
        return _j({"proposal_id": res.proposal_id, "target": res.target_path, "action": res.dedup_action,
                   "token_delta": res.token_delta, "diff": res.unified_diff,
                   "next_step": f"Human applies with: kgflow boost apply {res.proposal_id}"})
    return _j(b.record_lesson(task_summary or "task", insight, evidence_refs or [], anti_pattern))


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
