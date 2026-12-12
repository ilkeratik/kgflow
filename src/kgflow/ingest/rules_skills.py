"""Agent rules / skills / instructions ingestion (platform agnostic).

Discovers and parses instruction artifacts from every major agent platform so
they become first-class, retrievable, de-duplicable graph nodes:

* Kilo Code:  .kilo/skills/*/SKILL.md, .kilo/rules/*.md, .kilocode/rules/*.md,
              .kilocode/skills/*/SKILL.md, .kilocode/workflows/*.md, kilo.jsonc instructions
* Open std:   .agents/skills/*/SKILL.md, AGENTS.md (any directory)
* Claude:     CLAUDE.md, .claude/skills/*/SKILL.md
* Cursor:     .cursorrules, .cursor/rules/*.mdc
* Roo/Cline:  .roo/rules*/**, .clinerules
* Gemini:     GEMINI.md
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from kgflow.models import RuleNode, SkillNode, estimate_tokens, sha256_text

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)
_CONSTRAINT_HINT = re.compile(r"\b(MUST|NEVER|ALWAYS|DO NOT|DON'T|REQUIRED|FORBIDDEN|SHALL)\b")


def _platform_for(rel: Path) -> str:
    parts = set(rel.parts)
    name = rel.name.lower()
    if parts & {".kilo", ".kilocode"} or name in ("kilo.jsonc", "kilo.json"):
        return "kilocode"
    if ".claude" in parts or name == "claude.md":
        return "claude"
    if ".cursor" in parts or name == ".cursorrules":
        return "cursor"
    if parts & {".roo", ".clinerules"}:
        return "roo"
    if ".gemini" in parts or name == "gemini.md":
        return "gemini"
    if ".agents" in parts or name == "agents.md":
        return "agents"
    return "universal"


def discover_instruction_files(root: Path, ignore_dirs: frozenset[str]) -> list[Path]:
    found: set[Path] = set()
    globs = [
        ".kilo/skills/*/SKILL.md", ".kilo/rules/**/*.md", ".kilo/agents/*.md", ".kilo/commands/*.md",
        ".kilocode/rules/**/*.md", ".kilocode/skills/*/SKILL.md", ".kilocode/workflows/*.md",
        ".agents/skills/*/SKILL.md", ".agents/agents/*.md", ".agents/state/PLAN.md",
        ".claude/skills/*/SKILL.md", ".gemini/skills/*/SKILL.md",
        ".cursor/rules/**/*.mdc", ".roo/rules*/**/*.md", ".clinerules", ".cursorrules",
        "CONSTRAINTS.md", "docs/GLOSSARY.md", "GLOSSARY.md", "PLAN.md",
        "evals/rejected-proposals.md",
    ]
    if (root / "plugin.json").is_file():
        globs.extend(["skills/*/SKILL.md", "agents/*.md", "rules/*.md"])
    for g in globs:
        found.update(p for p in root.glob(g) if p.is_file())
    for name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md", "CONSTRAINTS.md"):
        for p in root.rglob(name):
            if p.is_file() and not any(part in ignore_dirs for part in p.relative_to(root).parts[:-1]):
                found.add(p)
    return sorted(found)


def split_frontmatter(text: str) -> tuple[dict, str]:
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text
    try:
        meta = yaml.safe_load(m.group(1)) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, text[m.end():]


def _split_sections(body: str, default_title: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, content) at H1-H3; skip fenced code headings."""
    lines = body.splitlines()
    sections: list[tuple[str, list[str]]] = [(default_title, [])]
    in_fence = False
    for line in lines:
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = re.match(r"^(#{1,3})\s+(.+?)\s*$", line) if not in_fence else None
        if m:
            sections.append((m.group(2).strip(), [line]))
        else:
            sections[-1][1].append(line)
    out = [(h, "\n".join(c).strip()) for h, c in sections]
    return [(h, c) for h, c in out if c and len(c) > 8]


def _rule_type(rel: Path, content: str) -> str:
    if rel.name == "SKILL.md":
        return "skill_instruction"
    if rel.name == "CONSTRAINTS.md":
        return "constraint"
    if "workflows" in rel.parts or "commands" in rel.parts or rel.name == "PLAN.md":
        return "workflow"
    if len(_CONSTRAINT_HINT.findall(content)) >= 2:
        return "constraint"
    return "rule"


def ingest_instruction_file(project_id: str, root: Path, path: Path) -> tuple[SkillNode | None, list[RuleNode]]:
    rel = path.relative_to(root)
    rel_s = rel.as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    # The kgflow protocol is already in the agent's system prompt via skill/rule loading;
    # keep it in the graph (audit) but flag it so context packs don't waste tokens on it.
    is_meta = "kgflow" in rel.name.lower() or rel.parent.name.lower().startswith("kgflow")
    text = re.sub(r"<!-- kgflow:start -->.*?<!-- kgflow:end -->", "", text, flags=re.S)
    meta, body = split_frontmatter(text)
    platform = _platform_for(rel)

    # Scope: AGENTS.md/CONSTRAINTS.md in a subdirectory scopes to that subtree; .mdc can declare globs.
    scope = "*"
    if rel.name in ("AGENTS.md", "CLAUDE.md", "GEMINI.md", "CONSTRAINTS.md") and len(rel.parts) > 1:
        scope = rel.parent.as_posix() + "/**"
    if isinstance(meta.get("globs"), (str, list)):
        g = meta["globs"]
        scope = ",".join(g) if isinstance(g, list) else g

    priority = 5
    if meta.get("alwaysApply") or rel.name in ("AGENTS.md", ".cursorrules", "CLAUDE.md", "GLOSSARY.md"):
        priority = 8
    if rel.name == "CONSTRAINTS.md":
        priority = 9
    if rel.name == "PLAN.md":
        priority = 7
    if "rules" in rel.parts:
        priority = max(priority, 8)
    if is_meta:
        priority = 0  # protocol is already loaded by the host agent; excluded from context packs

    skill: SkillNode | None = None
    default_title = meta.get("name") or rel.stem
    if rel.name == "SKILL.md":
        skill_name = str(meta.get("name") or rel.parent.name)
        skill = SkillNode(
            id=f"skill:{project_id}:{skill_name}",
            project_id=project_id,
            name=skill_name,
            path=rel_s,
            description=str(meta.get("description", ""))[:1024],
            platform=platform,
            sha256=sha256_text(text),
        )

    rules: list[RuleNode] = []
    for idx, (heading, content) in enumerate(_split_sections(body, str(default_title))):
        rt = _rule_type(rel, content)
        rule = RuleNode(
            id=f"rule:{project_id}:{rel_s}#{idx}",
            project_id=project_id,
            source_path=rel_s,
            platform=platform,
            section=heading[:200],
            rule_type=rt,  # type: ignore[arg-type]
            scope_glob=scope,
            priority=priority + (1 if rt == "constraint" else 0),
            content=content,
            sha256=sha256_text(content),
            token_count=estimate_tokens(content),
        )
        rules.append(rule)
    if skill:
        skill.rules = rules
    return skill, rules
