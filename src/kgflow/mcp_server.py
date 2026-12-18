"""MCP server (stdio) exposing the hybrid knowledge graph to any MCP-capable agent.

Works with Kilo Code, Claude Code/Desktop, Cursor, Windsurf, Cline/Roo, Codex,
Gemini CLI, Continue, Zed... Applying skill boosts is intentionally NOT exposed:
the human applies staged diffs via `kgflow boost apply`.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

try:
    from mcp.server.mcpserver import MCPServer as _MCPServer
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

from kgflow.engine import Engine

INSTRUCTIONS = """kgflow = local hybrid knowledge graph (code AST + Pandoc docs + rules/skills + git + verified lessons) in Neo4j.
Grounded loop for EVERY non-trivial task:
1. ORIENT: kg_context(task) -> use ONLY this pack (it's token-optimised); kg_symbol/kg_search for gaps. Don't bulk-read files.
2. PLAN with [ref: node_id] citations; run kg_verify(plan) and fix every error before editing.
3. ACT: before changing a symbol call kg_impact(name). After editing call kg_ingest(paths=[changed files]).
4. CHECK: kg_verify(final summary/diff). Unverifiable claims must be removed or marked NOT IN CONTEXT.
5. LEARN: if you discovered a non-obvious, evidence-backed project insight, kg_record_lesson then kg_propose_boost.
Never invent files/symbols/params. Cite node ids exactly."""

mcp = _MCPServer("kgflow", instructions=INSTRUCTIONS)
_engine: Engine | None = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(os.environ.get("KGFLOW_PROJECT_ROOT") or os.getcwd(), log=lambda m: print(m, file=sys.stderr))
    return _engine


MAX_MCP_CHARS = int(os.environ.get("KGFLOW_MAX_MCP_CHARS", "16000"))


def _j(obj: Any) -> str:
    raw = json.dumps(obj, indent=1, default=str)
    if len(raw) <= MAX_MCP_CHARS:
        return raw
    return raw[:MAX_MCP_CHARS] + f"\n... [TRUNCATED by kgflow observation-cap: {len(raw)} chars > {MAX_MCP_CHARS}. Narrow query or pass lower k.]"


@mcp.tool()
def kg_context(task: str, token_budget: int = 3200, focus_paths: list[str] | None = None) -> str:
    """Build a token-budgeted, citation-tagged context pack for a task: active rules/skills/lessons,
    the most relevant code symbols & doc sections (full), graph neighbours (signatures), and blast radius.
    Call this FIRST for any task instead of reading many files."""
    pack = engine().retriever.build_context(task, token_budget=token_budget, focus_paths=focus_paths)
    return pack.to_prompt_markdown()


@mcp.tool()
def kg_search(query: str, k: int = 10, types: list[str] | None = None) -> str:
    """Hybrid search (vector + BM25 + exact identifier) over Symbol, DocSection, Rule, Commit, Lesson nodes.
    types: optional subset of ["Symbol","DocSection","Rule","Commit","Lesson"]. Returns ids, scores, locations."""
    e = engine()
    hits = e.retriever.hybrid_search(query, k=k, labels=types)
    nodes = e.store.nodes_by_ids([h[0] for h in hits])
    out = []
    for nid, score, channels in hits:
        n = nodes.get(nid, {})
        out.append({"id": nid, "score": score, "channels": channels, "title": n.get("title"),
                    "path": n.get("source_path"), "lines": [n.get("start_line"), n.get("end_line")] if n.get("start_line") else None,
                    "signature": n.get("signature")})
    return _j(out)


@mcp.tool()
def kg_symbol(name: str) -> str:
    """Exact lookup of a code symbol (name or qualified name): full source, signature, callers, callees,
    docs mentioning it and rules governing it."""
    return _j(engine().retriever.symbol_detail(name))


@mcp.tool()
def kg_impact(symbol: str) -> str:
    """Blast radius before editing: transitive callers/subclasses (2 hops) of a symbol."""
    e = engine()
    ids = [r["id"] for r in e.store.exact_symbols([symbol])]
    return _j({"targets": ids, "dependents": e.store.blast_radius(ids, limit=40)})


@mcp.tool()
def kg_verify(text: str, check_grounding: bool = True) -> str:
    """Anti-hallucination check of a plan/answer/diff: citations exist & are fresh, files exist, symbols exist,
    call arity matches, project constraint rules respected, paragraphs semantically grounded.
    Returns passed, hallucination_risk and repair hints. Fix all errors before proceeding."""
    return engine().verifier.verify(text, check_grounding=check_grounding).model_dump_json(indent=1)


@mcp.tool()
def kg_ingest(paths: list[str] | None = None, full: bool = False) -> str:
    """Incrementally (re)index the project into the graph. Pass `paths` (relative) after editing files
    for a fast targeted refresh; omit to scan the whole project (only changed files are re-processed)."""
    rep = engine().ingestor.run(full=full, only_paths=paths or None, with_git=not paths)
    return _j(rep.as_dict())


@mcp.tool()
def kg_record_lesson(task_summary: str, insight: str, evidence_refs: list[str], anti_pattern: str = "",
                     confidence: float = 0.9) -> str:
    """Store a verified, non-obvious project insight. Requires >=1 evidence_refs that are real node ids
    (from kg_context/kg_search). Near-duplicates are reinforced instead of duplicated.
    Lessons are immediately used by future kg_context calls."""
    return _j(engine().booster.record_lesson(task_summary, insight, evidence_refs, anti_pattern, confidence))


@mcp.tool()
def kg_propose_boost(lesson_id: str, skill_name: str | None = None, platform: str = "kilocode") -> str:
    """Stage a reviewable diff that promotes a lesson into a SKILL.md (existing best match or a new skill).
    Nothing is written to skills until a human runs `kgflow boost apply <id>`."""
    res = engine().booster.propose_boost(lesson_id, skill_name, platform)
    if isinstance(res, dict):
        return _j(res)
    return _j({"proposal_id": res.proposal_id, "target": res.target_path, "action": res.dedup_action,
               "token_delta": res.token_delta, "diff": res.unified_diff,
               "next_step": f"Ask the user to review and run: kgflow boost apply {res.proposal_id}"})


@mcp.tool()
def kg_audit() -> str:
    """Audit skills & rules: weak descriptions, duplicates across platforms, oversized skills, always-on token cost."""
    return _j(engine().booster.audit_skills())


@mcp.tool()
def kg_stats() -> str:
    """Graph statistics (node and relationship counts) for the current project."""
    return _j(engine().store.stats())


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
