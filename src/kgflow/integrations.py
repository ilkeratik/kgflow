"""Platform-agnostic agent integration installer (`kgflow init`).

Writes the grounded-loop skill, an always-on rule, a slash-command workflow and
MCP server registration for each selected platform. Existing JSON configs are
merged; existing JSONC (kilo.jsonc) is never clobbered — a snippet is printed.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

SKILL_NAME = "kgflow-grounded-loop"

SKILL_MD = """---
name: kgflow-grounded-loop
description: Grounded, hallucination-free workflow backed by the local kgflow hybrid knowledge graph (Pandoc AST + code AST + rules/skills + git + verified lessons in Neo4j). Use when planning, implementing, debugging, reviewing, or answering questions in a kgflow-enabled repository to optimize context tokens, verify claims/citations, trace blast radius, and stage gated skill boosts.
metadata:
  generated-by: kgflow
---

# kgflow Grounded Loop

Composes with `aligning-and-planning`, `diagnosing-systematically`, and `implementing-with-tdd`: **kgflow** provides the token-budgeted project graph, provenance verifier, and gated skill-boosting memory underneath those workflows.

## 1. ORIENT (one call, not twenty file reads)
- `kg_context(task, token_budget=3200)` → token-budgeted pack: `CONSTRAINTS.md`, `docs/GLOSSARY.md`, active rules & lessons, relevant symbols/doc sections (full), 1–2 hop neighbours (signatures), and blast radius.
- Gaps only: `kg_symbol(name)` for exact source + callers/callees, `kg_search(query, types=[...])` for discovery.
- Read raw files only for lines you are about to edit.

## 2. PLAN / DIAGNOSE with Provenance
- Every claim about existing code/docs/rules: append `[ref: <node_id>]` copied verbatim from tool output (and pair `[OBSERVED <file:line>]` in diagnostic evidence ledgers).
- Unknown? Write `[UNKNOWN — searched <scope>]` or `NOT IN CONTEXT: <what>` and look it up — never guess.
- `kg_verify(plan)` (or `kg_verify(PLAN.md)`) → fix every `error` (invalid citation, missing file, hallucinated symbol, rule violation) before editing.

## 3. ACT safely
- Before changing a public symbol: `kg_impact(symbol)` and update/mention affected dependents.
- Follow `implementing-with-tdd` (RED → GREEN → REFACTOR) or `diagnosing-systematically` (RED oracle → root-cause fix).
- After editing: `kg_ingest(paths=[...changed files])` (fast, incremental) so the graph matches reality.

## 4. CHECK
- `kg_verify(<final summary + diff>)` alongside tests / `scripts/verify-floor.sh`; target `passed: true`, `hallucination_risk < 0.35`, zero leftover `[DEBUG-*]` tags, and zero `stale_span_hash` warnings.

## 5. LEARN (gated self-improvement)
- If you discovered a non-obvious, reusable project insight (pitfall, invariant, hidden coupling) backed by evidence:
  `kg_record_lesson(task_summary, insight, evidence_refs=[node ids], anti_pattern)` → `kg_propose_boost(lesson_id)`.
- Tell the user the proposal id. Humans apply with `kgflow boost apply <id>`; never edit skills yourself for this.

## Token discipline
- Prefer skeletons over full bodies; raise `token_budget` only when the pack says content was degraded.
- Don't paste the whole pack back to the user; cite node ids instead.
"""

RULE_MD = """# kgflow grounding rules (always on)

- MUST call `kg_context` before planning any change to this repository, and use it instead of bulk file reads.
- MUST cite `[ref: <node_id>]` for claims about existing code, docs, rules or history (and `[OBSERVED <file:line>]` / `[UNKNOWN — searched <scope>]` when diagnosing).
- NEVER invent file paths, symbols, parameters or APIs; use `kg_symbol` / `kg_search`, or state `NOT IN CONTEXT`.
- MUST run `kg_verify` on the plan (`PLAN.md`) before editing and on the final result; fix all errors and remove `[DEBUG-*]` tags.
- After editing files (including `docs/GLOSSARY.md` / `PLAN.md`), MUST call `kg_ingest(paths=[...])`.
- Skill/instruction changes from learning go through `kg_propose_boost` (human-approved), never direct edits.
"""

WORKFLOW_MD = """---
description: Run a task through the kgflow grounded loop (orient → plan+verify → act → check → learn)
---

Use the `kgflow-grounded-loop` skill (composed with `aligning-and-planning`, `diagnosing-systematically`, or `implementing-with-tdd` as appropriate) for this task:

$ARGUMENTS

Steps: kg_context → cited plan (or RED oracle if debugging) → kg_verify(plan) → kg_impact for touched symbols → edit (TDD) → kg_ingest(changed paths) → kg_verify(final) → optional kg_record_lesson + kg_propose_boost. Report the verifier verdict and any proposal id at the end.
"""

AGENTS_SECTION_MARK = "<!-- kgflow:start -->"
AGENTS_SECTION = f"""{AGENTS_SECTION_MARK}
## kgflow knowledge graph (MCP server `kgflow`)

{RULE_MD.split(chr(10), 2)[2].strip()}

Full loop: see skill `{SKILL_NAME}` (`.agents/skills/{SKILL_NAME}/SKILL.md`).
<!-- kgflow:end -->
"""


def _mcp_command(project_root: Path) -> tuple[str, list[str]]:
    exe = shutil.which("kgflow-mcp") or str(Path(sys.executable).parent / "kgflow-mcp")
    return exe, []


def _write(path: Path, content: str, force: bool, log: list[str]) -> None:
    if path.exists() and not force:
        log.append(f"skip (exists) {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    log.append(f"wrote {path}")


def _merge_json(path: Path, key: str, name: str, entry: dict, log: list[str]) -> None:
    data: dict = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            log.append(f"WARNING: {path} is not valid JSON; add this manually under '{key}': {json.dumps({name: entry})}")
            return
    data.setdefault(key, {})[name] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    log.append(f"merged MCP server into {path}")


def sync_skills(
    dest_roots: list[Path],
    source_dirs: list[Path] | None = None,
    force: bool = True,
) -> list[str]:
    """Mirror portable Agent Skills (SKILL.md + references/scripts/assets) from source dirs to target platform skill dirs."""
    home = Path.home()
    sources = source_dirs or [home / ".gemini/skills", home / ".agents/skills", home / ".kilo/skills"]
    discovered: dict[str, Path] = {}
    for src in sources:
        if not src.is_dir():
            continue
        for skill_md in sorted(src.glob("*/SKILL.md")):
            skill_dir = skill_md.parent
            discovered.setdefault(skill_dir.name, skill_dir)

    log: list[str] = []
    for dest_root in dest_roots:
        dest_root = dest_root.expanduser().resolve()
        for name, src_dir in sorted(discovered.items()):
            if src_dir.resolve().parent == dest_root:
                continue
            target_dir = dest_root / name
            if target_dir.exists() and not force:
                log.append(f"skip (exists) {target_dir}")
                continue
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_dir, target_dir, dirs_exist_ok=True)
            log.append(f"synced skill '{name}' -> {target_dir}")
    return log


def install(project_root: Path, platforms: list[str], force: bool = False, sync_global_skills: bool = True) -> list[str]:
    root = project_root.resolve()
    log: list[str] = []
    exe, args = _mcp_command(root)
    env = {"KGFLOW_PROJECT_ROOT": str(root)}
    skill_dests: list[Path] = []

    if "kilocode" in platforms:
        _write(root / ".kilo/skills" / SKILL_NAME / "SKILL.md", SKILL_MD, force, log)
        skill_dests.append(root / ".kilo/skills")
        _write(root / ".kilo/rules/kgflow-grounding.md", RULE_MD, force, log)
        _write(root / ".kilo/commands/kg-task.md", WORKFLOW_MD, force, log)
        kilo_entry = {"type": "local", "command": [exe, *args], "environment": env, "enabled": True, "timeout": 120000}
        kilo_cfg = root / ".kilo/kilo.jsonc"
        root_cfg = next((p for p in (root / "kilo.jsonc", root / "kilo.json") if p.exists()), None)
        if root_cfg is None and not kilo_cfg.exists():
            cfg = {"$schema": "https://app.kilo.ai/config.json", "instructions": [".kilo/rules/*.md"],
                   "mcp": {"kgflow": kilo_entry}, "permission": {"kgflow_*": "allow"}}
            kilo_cfg.parent.mkdir(parents=True, exist_ok=True)
            kilo_cfg.write_text("// Generated by kgflow init\n" + json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
            log.append(f"wrote {kilo_cfg}")
        else:
            target = root_cfg or kilo_cfg
            log.append(f"NOTE: {target} exists; add under \"mcp\": " + json.dumps({"kgflow": kilo_entry})
                       + ' and "instructions": [".kilo/rules/*.md"], "permission": {"kgflow_*": "allow"}')
        # Legacy Kilo / Roo-style extension config
        _merge_json(root / ".kilocode/mcp.json", "mcpServers", "kgflow",
                    {"command": exe, "args": args, "env": env, "alwaysAllow": [], "disabled": False}, log)

    if "agents" in platforms or "codex" in platforms:
        _write(root / ".agents/skills" / SKILL_NAME / "SKILL.md", SKILL_MD, force, log)
        skill_dests.append(root / ".agents/skills")
        agents = root / "AGENTS.md"
        existing = agents.read_text(encoding="utf-8") if agents.exists() else "# Agent Instructions\n"
        if AGENTS_SECTION_MARK not in existing:
            agents.write_text(existing.rstrip() + "\n\n" + AGENTS_SECTION, encoding="utf-8")
            log.append(f"appended kgflow section to {agents}")

    if "claude" in platforms:
        _write(root / ".claude/skills" / SKILL_NAME / "SKILL.md", SKILL_MD, force, log)
        skill_dests.append(root / ".claude/skills")
        _merge_json(root / ".mcp.json", "mcpServers", "kgflow", {"command": exe, "args": args, "env": env}, log)

    if "cursor" in platforms:
        _write(root / ".cursor/rules/kgflow-grounding.mdc",
               "---\ndescription: kgflow grounded loop\nalwaysApply: true\n---\n" + RULE_MD + "\n" + SKILL_MD.split("---", 2)[2], force, log)
        _merge_json(root / ".cursor/mcp.json", "mcpServers", "kgflow", {"command": exe, "args": args, "env": env}, log)

    if "vscode" in platforms:
        _merge_json(root / ".vscode/mcp.json", "servers", "kgflow", {"type": "stdio", "command": exe, "args": args, "env": env}, log)

    if sync_global_skills and skill_dests:
        log.extend(sync_skills(skill_dests, force=force))

    gi = root / ".gitignore"
    line = ".kgflow/cache/"
    if not gi.exists() or line not in gi.read_text(encoding="utf-8"):
        with gi.open("a", encoding="utf-8") as fh:
            fh.write(f"\n# kgflow local cache\n{line}\n")
        log.append("added .kgflow/cache/ to .gitignore")
    return log
