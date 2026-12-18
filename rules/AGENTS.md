# KGFlow Grounding Rules

- Call `kg_context(task)` before planning non-trivial changes instead of bulk-reading files.
- Cite `[ref: <node_id>]` verbatim for claims about existing code, docs, rules, or history; never invent files, symbols, or parameters.
- Run `kg_impact(symbol)` before changing public interfaces, and run `kg_ingest(paths=[...])` after editing files.
- Run `kg_verify` on plans and final summaries; resolve all `error` findings and leftover `[DEBUG-*]` tags.
- Stage reusable lessons via `kg_record_lesson` -> `kg_propose_boost`; never directly edit skills for learned insights.
