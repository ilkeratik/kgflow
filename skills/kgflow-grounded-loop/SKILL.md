---
name: kgflow-grounded-loop
description: Grounded, hallucination-free workflow backed by the local kgflow hybrid knowledge graph (Pandoc AST + code AST + rules/skills + git + verified lessons in Neo4j). Use when planning, implementing, debugging, reviewing, or answering questions in a kgflow-enabled repository to optimize context tokens, verify citations, trace blast radius, and stage gated skill boosts.
license: Apache-2.0
---

# kgflow Grounded Loop

Composes with `aligning-and-planning`, `diagnosing-systematically`, and `implementing-with-tdd`: **kgflow** provides the token-budgeted project graph, provenance verifier, and gated skill-boosting memory underneath those workflows.

## 1. ORIENT (one call, not twenty file reads)
- Call `kg_context(task, token_budget=3200)` first -> returns `CONSTRAINTS.md`, `docs/GLOSSARY.md`, active rules & verified lessons, relevant symbols/doc sections (full), 1-2 hop neighbor signatures, and blast radius.
- Gaps only: `kg_symbol(name)` for exact source + callers/callees, `kg_search(query, types=[...])` for discovery.
- Read raw files only for lines you are about to edit.

## 2. PLAN / DIAGNOSE with Provenance
- Cite `[ref: <node_id>]` verbatim from tool output for claims about existing code, docs, rules, or history (and pair `[OBSERVED <file:line>]` in diagnostic evidence ledgers).
- Unknown? State `[UNKNOWN — searched <scope>]` or `NOT IN CONTEXT` and look it up — never guess.
- Run `kg_verify(plan)` (or `kg_verify(PLAN.md)`) and fix every `error` before editing.

## 3. ACT Safely
- Before editing a public symbol: call `kg_impact(symbol)` to map transitive dependents.
- After editing: call `kg_ingest(paths=[...changed files])` so the graph stays synchronized.

## 4. CHECK
- Run `kg_verify(final_summary)` alongside tests / `scripts/verify-floor.sh`; target `passed: true`, `hallucination_risk < 0.35`, zero leftover `[DEBUG-*]` tags, and zero `stale_span_hash` warnings.

## 5. LEARN (Gated Skill & Instruction Boosting)
- When a task reveals a non-obvious, reusable project insight backed by real graph nodes:
  1. `kg_record_lesson(task_summary, insight, evidence_refs=[node_ids], anti_pattern=...)`
  2. `kg_propose_boost(lesson_id)` -> stages a reviewable unified diff in `.kgflow/staging/`.
- Report the `proposal_id` to the user; humans apply with `kgflow boost apply <id>`. Never edit skills directly for learned insights.
