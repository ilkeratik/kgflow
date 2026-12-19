---
name: kgflow-grounded-loop
description: Use when planning, implementing, debugging, reviewing, or answering questions in a kgflow-enabled repository. Grounded, hallucination-free workflow backed by the local kgflow hybrid knowledge graph (Pandoc AST + code AST + rules/skills + git + verified lessons in Neo4j) to optimize context tokens, verify citations, trace blast radius, and stage gated skill boosts.
---
# kgflow Grounded Loop

Composes underneath `aligning-and-planning`, `orchestrating-agentic-workflows`, `diagnosing-systematically`, `implementing-with-tdd`, `verifying-and-reviewing`, and `retrospecting-and-authoring-skills`.

## When to Use vs. Skip
- **Use when**: Repository has `.kgflow/` or `kg_*` MCP tools (5-tool surface: `kg_context`, `kg_query`, `kg_verify`, `kg_ingest`, `kg_learn`).
- **When NOT to use**: Repos without `kgflow` / `kg_*` tools (fall back to `rg` + targeted slices), or trivial 1-line edits.

## 1. ORIENT (One Call)
- `kg_context(task, token_budget=3200)` → rules, glossary, PPR-ranked symbols/doc sections with compact `[ref: S-xxxxxxxx]` citations, freshness check, and blast radius.
- Gaps only: `kg_query(query, mode="symbol")` or `kg_query(query, mode="search")`. Read raw files only for lines you are about to edit.

## 2. PLAN / DIAGNOSE with Provenance
- Cite `[ref: <id>]` verbatim (and pair `[OBSERVED <file:line>]` in diagnostic ledgers). Unknowns: `[UNKNOWN — searched <scope>]` or `NOT IN CONTEXT`.
- Run `kg_verify(plan)` and fix every `error` before editing.

## 3. ACT Safely
- Before editing a public symbol: `kg_query(symbol, mode="impact")`.
- Follow `implementing-with-tdd` or `diagnosing-systematically`.
- After editing: `kg_ingest(paths=[...changed files])`.

## 4. CHECK
- Run `kg_verify(final_summary)` alongside tests / `scripts/verify-floor.sh` (`passed: true`, zero `[DEBUG-*]` tags, zero stale spans).

## 5. LEARN (Gated Skill Boosting)
- `kg_learn(action="record", insight=..., evidence_refs=[...], anti_pattern=...)` → `kg_learn(action="propose", lesson_id=...)`.
- Report the `proposal_id`; humans apply with `kgflow boost apply <id>`. **Never edit skills directly in a `.kgflow/` repo.**