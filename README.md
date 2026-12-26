# kgflow — Hybrid Knowledge-Graph Agentic Flow

**Pandoc AST + Code AST + Rules/Skills + Git → Neo4j 5**, exposed to any agent over **MCP** (Kilo Code first, works with
Claude Code, Cursor, Codex/AGENTS.md, VS Code, Cline/Roo, Gemini CLI…). It does three things:

1. **Project and knowledge mastery.** It builds a local graph of everything that matters in a repo and keeps it up to date with incremental, hash-based change detection.
2. **Context optimisation and zero hallucination.** It returns a small, token-budgeted, citation-tagged context pack, then *verifies* agent output against the live graph and file system.
3. **Skill and instruction boosting.** Evidence-gated lessons become reviewable `SKILL.md` diffs, and a human applies them. It also audits rules for duplication, token cost and weak descriptions.

```mermaid
flowchart LR
  subgraph Ingest["Ingest (incremental, sha256)"]
    D["Docs: md/rst/org/adoc/tex/html/docx/odt/epub/ipynb"] -->|pandoc JSON AST| S1[DocSection]
    C["Code: Python AST + 15 langs structural"] --> S2[Symbol / CodeFile]
    R["Rules & Skills: .kilo, .kilocode, .agents, AGENTS.md, CLAUDE.md, .cursor, .roo"] --> S3[Skill / Rule]
    G["git log --numstat"] --> S4[Commit]
  end
  S1 & S2 & S3 & S4 --> N[("Neo4j 5: vector + fulltext + graph")]
  N --> RET["Hybrid retrieval: vector + BM25 + exact symbol → RRF → graph expansion"]
  RET --> PACK["Token-budget knapsack: full vs skeleton, rules first, blast radius"]
  PACK --> AG["Agent (Kilo Code / any MCP host)"]
  AG -->|plan/diff| VER["Verifier: citations, stale hashes, files, symbols, arity, rules, grounding"]
  VER -->|repair hints| AG
  AG -->|lesson + evidence| BOOST["Booster: gates → staged SKILL.md diff"]
  BOOST -->|human: kgflow boost apply| S3
```

## Graph schema

| Node | Key properties | Edges |
|---|---|---|
| `CodeFile` | path, language, module_name, imports, sha256 | `DEFINES→Symbol`, `IMPORTS→CodeFile` |
| `Symbol` | qualified_name, kind, signature, start/end_line, sha256, calls, bases | `CALLS`, `INHERITS`, `MEMBER_OF` |
| `Document` / `DocSection` | heading, level, anchor, inline_codes, links, sha256 | `HAS_SECTION`, `SUBSECTION_OF`, `NEXT`, `MENTIONS→Symbol/File` |
| `InstructionFile` / `Skill` / `Rule` | platform, rule_type, scope_glob, priority | `DECLARES`, `HAS_RULE`, `GOVERNS→CodeFile`, `MENTIONS` |
| `Commit` | subject, body, files | `MODIFIED{added,removed}→SourceFile` |
| `Lesson` | insight, anti_pattern, evidence_refs, confidence, status | `EVIDENCED_BY→*` |

All retrievable nodes share the `:Knowledge` label, so **one** vector index (`kg_embedding`, 384-d cosine) and
**one** full-text index (`kg_fulltext`, identifier-subtoken aware) serve hybrid search.

## Quick start

```bash
# 1. Infra
cd kgflow && docker compose up -d            # Neo4j 5.26 on bolt://127.0.0.1:7687 (UI: http://localhost:7474)
sudo apt-get install -y pandoc               # or brew install pandoc / choco install pandoc
uv venv && uv pip install -e ".[dev]"        # or: pip install -e .

# 2. Wire a project (writes skill, rules, /kg-task workflow, MCP config) + first ingest
cd /path/to/your/project
kgflow init --platforms kilocode,agents      # add claude,cursor,vscode as needed
```

Embeddings run locally with FastEmbed (`BAAI/bge-small-en-v1.5`, ONNX, CPU). You can switch to any OpenAI-compatible
endpoint (`KGFLOW_EMBEDDING_BACKEND=openai`), or use `hash` for fully air-gapped runs. See `.env.example`.

### Antigravity Plugin (`agy` & App)
`kgflow` ships as a native **Antigravity v1 plugin** (`plugin.json`, `mcp_config.json`, `skills/kgflow-grounded-loop/`, `rules/AGENTS.md`).
Its `mcp_config.json` auto-fetches and runs `kgflow-mcp` via **`uvx`** (only requires `uv` installed and Neo4j running):

```bash
# Start local Neo4j 5 (one-time)
docker compose up -d

# Install both native Antigravity plugins directly from GitHub
agy plugin install https://github.com/ilkeratik/kgflow
agy plugin install https://github.com/ilkeratik/agent-harness-kit   # recommended companion harness plugin
```

### Kilo Code
`kgflow init --platforms kilocode` creates:
- `.kilo/skills/kgflow-grounded-loop/SKILL.md`: the loop protocol. The agent loads it based on its description.
- `.kilo/rules/kgflow-grounding.md`: always-on grounding rules.
- `.kilo/commands/kg-task.md`: run `/kg-task <task>` in chat.
- `.kilo/kilo.jsonc`: `mcp.kgflow` (local stdio) plus `permission: {"kgflow_*": "allow"}`. If you already have a `kilo.jsonc`, a snippet is printed instead of overwriting it.
- `.kilocode/mcp.json`: for the legacy extension.

Run `/reload` or start a new session in Kilo.

### Other platforms
`agents` writes `.agents/skills/…` and a section in `AGENTS.md` (Codex, Kilo, and anything that follows the open standard). `claude` writes `.claude/skills` and `.mcp.json`. `cursor` writes `.cursor/rules/*.mdc` and `.cursor/mcp.json`. `vscode` writes `.vscode/mcp.json`.
Without MCP at all, use the CLI: `kgflow context "task"` to get a pack and `kgflow verify answer.md`.

## The 5-tool agent loop (what the skill enforces)

| Step | Tool | Why it's efficient / safe |
|---|---|---|
| ORIENT | `kg_context(task, token_budget, bookmark_key)` | One call replaces many file reads: rules, full top symbols/sections, neighbour *signatures*, blast radius, accurate budget/watermark telemetry, and fail-loud `[SOURCE_DEGRADED]` alerts. |
| Gaps & State | `kg_query(query, mode="symbol"\|"search"\|"impact"\|"stats"\|"state")` | Exact source with callers/callees, RRF-fused hybrid search, 2-hop blast radius, or isolated automation state bookmarks & git deltas. |
| PLAN | `kg_verify(plan)` | Catches invented files/symbols/params, rule violations, prompt-injection payloads, and skipped-test verifier weakening *before* editing. |
| ACT | `kg_query(symbol, mode="impact")` → edit → `kg_ingest(paths)` | Dependents are known up front, and the graph refreshes incrementally in under a second per file. |
| CHECK & COMMIT | `kg_verify(final)` → `kg_learn(action="commit_bookmark")` | Advances automation state bookmarks *only after* live verification and downstream delivery succeed (append-only receipt in `.kgflow/run_ledger.jsonl`). |
| LEARN & DREAM | `kg_learn(action="record"\|"propose"\|"consolidate"\|"audit")` | Evidence-gated `## Gotchas` proposals (applied by humans via `kgflow boost apply`), sleep-time memory consolidation ("Dreaming"), and Dec 2026 Unhobbling prompt/skill audits. |

## CLI

```text
kgflow init [--platforms kilocode,agents,claude,cursor,vscode] [--sync-skills/--no-sync-skills]
kgflow sync-skills [--targets ~/.agents/skills,~/.kilo/skills]
kgflow ingest [--full] [--path P] | context "task" [-b 3200] [--focus path] | search q [--type Symbol]
kgflow symbol NAME | verify [file|-] | run "task" [--bookmark KEY] [--effort high] [--max-cost-tokens N]
kgflow learn "insight" -e <node_id> | consolidate [--dry-run] | state [--bookmark KEY]
kgflow audit | stats | boost list|show|apply|reject <id>
```

## Governance files & engineering-skill composition
`kgflow` natively ingests and prioritizes:
- `CONSTRAINTS.md` (priority 9 `constraint` rules — always included and enforced by `kg_verify`)
- `docs/GLOSSARY.md` / `GLOSSARY.md` (priority 8 ubiquitous domain terms & ADRs)
- `PLAN.md` / `.agents/state/PLAN.md` (active vertical tracer-bullet slices)
- Portable Agent Skills from `.kilo/skills/`, `.agents/skills/`, `.claude/skills/`, and `.gemini/skills/`

`kgflow sync-skills` mirrors portable skills (including `references/`) across `~/.gemini/skills`, `~/.agents/skills`, and `~/.kilo/skills` so workflows like `aligning-and-planning`, `diagnosing-systematically`, `implementing-with-tdd`, and `kgflow-grounded-loop` compose seamlessly in both Kilo Code and Antigravity.

## Anti-hallucination checks
1. `[ref: id]` must resolve to a node in the graph.
2. Cited Symbol spans are **re-hashed from the current file**, and doc citations compare document hashes, to catch stale memory.
3. Referenced paths must exist. If the output says it is creating a file, this becomes a warning instead of an error.
4. Code-like identifiers must exist in the graph, be defined in the output itself, be used in the codebase, or be builtins.
5. Call arity is checked against the indexed signature.
6. Constraint rules (`NEVER/DO NOT … \`x\``) and zero leftover `[DEBUG-*]` instrumentation tags are enforced against code blocks.
7. `[OBSERVED <file:line>]` tags are validated against real file line bounds, while `[UNKNOWN — searched …]`, `[INFERRED]`, and `[DERIVED]` are respected as explicit epistemic markers.
8. Each uncited technical paragraph needs semantic support from the graph.

## Design notes
- **Incremental ingestion.** File sha256 gates re-processing, and a SQLite content-addressed cache means unchanged spans never re-embed. Derived edges are recomputed with idempotent Cypher.
- **Token efficiency.** A utility-per-token greedy knapsack degrades items from full to skeleton. Rules are capped at 30% of the budget, a skeleton reserve is kept, and methods already contained in a packed class are skipped.
- **Pluggability.** The Python parser is exact (stdlib `ast`). Other languages use a brace/indent-aware structural extractor, and the schema is stable, so tree-sitter can be swapped in later.
- **Safety.** MCP never exposes "apply boost". Apply refuses if the target file changed since staging (Gate 4).

---

Built by [İlker Atik](https://ilkeratik.com).
