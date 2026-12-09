"""Pandoc AST document ingestion.

Every supported document format is converted by Pandoc into its JSON AST, then
split into heading-scoped sections. Each section keeps its exact text, inline
code spans (used to link docs -> code symbols), hyperlinks, and a SHA-256 hash
so citations can be verified later against the live file.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from kgflow.models import DocSectionNode, DocumentNode, estimate_tokens, sha256_text

PANDOC_FORMATS: dict[str, str] = {
    ".md": "gfm",
    ".markdown": "gfm",
    ".mdx": "gfm",
    ".rst": "rst",
    ".org": "org",
    ".adoc": "asciidoc",
    ".tex": "latex",
    ".html": "html",
    ".htm": "html",
    ".docx": "docx",
    ".odt": "odt",
    ".epub": "epub",
    ".textile": "textile",
    ".ipynb": "ipynb",
    ".txt": "markdown",
}

# Agent instruction & governance files are handled by the rules ingester instead.
_AGENT_FILE_NAMES = {"skill.md", "agents.md", "claude.md", ".cursorrules", "gemini.md", "constraints.md", "glossary.md", "plan.md"}
_AGENT_DIR_PARTS = {".kilo", ".kilocode", ".agents", ".claude", ".cursor", ".roo", ".clinerules", ".gemini"}

_slug_re = re.compile(r"[^a-z0-9]+")


def pandoc_available() -> bool:
    return shutil.which("pandoc") is not None


def is_agent_instruction_file(rel_path: Path) -> bool:
    if rel_path.name.lower() in _AGENT_FILE_NAMES:
        return True
    return any(part in _AGENT_DIR_PARTS for part in rel_path.parts)


def slugify(text: str) -> str:
    return _slug_re.sub("-", text.lower()).strip("-") or "section"


# ---------------------------------------------------------------- AST walking
def _inline_text(inlines: list[dict[str, Any]], codes: list[str], links: list[str]) -> str:
    out: list[str] = []
    for node in inlines or []:
        t = node.get("t")
        c = node.get("c")
        if t == "Str":
            out.append(c)
        elif t in ("Space", "SoftBreak"):
            out.append(" ")
        elif t == "LineBreak":
            out.append("\n")
        elif t == "Code":
            codes.append(c[1])
            out.append(f"`{c[1]}`")
        elif t in ("Emph", "Strong", "Strikeout", "Underline", "SmallCaps", "Superscript", "Subscript"):
            out.append(_inline_text(c, codes, links))
        elif t == "Quoted":
            out.append('"' + _inline_text(c[1], codes, links) + '"')
        elif t == "Link":
            target = c[2][0]
            links.append(target)
            out.append(f"[{_inline_text(c[1], codes, links)}]({target})")
        elif t == "Image":
            out.append(f"![{_inline_text(c[1], codes, links)}]({c[2][0]})")
        elif t == "Span":
            out.append(_inline_text(c[1], codes, links))
        elif t == "Math":
            out.append(f"${c[1]}$")
        elif t == "RawInline":
            out.append(c[1])
        elif t == "Note":
            out.append(" (" + _blocks_text(c, codes, links, []).strip() + ")")
        elif t == "Cite":
            out.append(_inline_text(c[1], codes, links))
    return "".join(out)


def _blocks_text(blocks: list[dict[str, Any]], codes: list[str], links: list[str], langs: list[str]) -> str:
    parts: list[str] = []
    for blk in blocks or []:
        t = blk.get("t")
        c = blk.get("c")
        if t in ("Para", "Plain"):
            parts.append(_inline_text(c, codes, links))
        elif t == "CodeBlock":
            classes = c[0][1]
            lang = classes[0] if classes else ""
            if lang:
                langs.append(lang)
            parts.append(f"```{lang}\n{c[1]}\n```")
        elif t == "BulletList":
            for item in c:
                parts.append("- " + _blocks_text(item, codes, links, langs).strip())
        elif t == "OrderedList":
            for idx, item in enumerate(c[1], start=1):
                parts.append(f"{idx}. " + _blocks_text(item, codes, links, langs).strip())
        elif t == "BlockQuote":
            parts.append("> " + _blocks_text(c, codes, links, langs).strip())
        elif t == "Div":
            parts.append(_blocks_text(c[1], codes, links, langs))
        elif t == "LineBlock":
            parts.append("\n".join(_inline_text(line, codes, links) for line in c))
        elif t == "DefinitionList":
            for term, defs in c:
                parts.append(_inline_text(term, codes, links) + ":")
                for d in defs:
                    parts.append("  " + _blocks_text(d, codes, links, langs).strip())
        elif t == "Table":
            parts.append(_table_text(c, codes, links))
        elif t == "RawBlock":
            parts.append(c[1])
        elif t == "HorizontalRule":
            parts.append("---")
        elif t == "Header":
            parts.append("#" * c[0] + " " + _inline_text(c[2], codes, links))
    return "\n\n".join(p for p in parts if p.strip())


def _table_text(c: list[Any], codes: list[str], links: list[str]) -> str:
    """Pandoc >= 2.10 table: [attr, caption, colspecs, head, bodies, foot]."""
    rows_out: list[str] = []

    def row_cells(row: list[Any]) -> str:
        cells = row[1]
        return " | ".join(_blocks_text(cell[4], codes, links, []).replace("\n", " ") for cell in cells)

    try:
        for row in c[3][1]:
            rows_out.append(row_cells(row))
        for body in c[4]:
            for row in body[3]:
                rows_out.append(row_cells(row))
    except (IndexError, TypeError):
        return ""
    return "\n".join(rows_out)


# ------------------------------------------------------------------ ingestion
def run_pandoc_json(path: Path, fmt: str) -> dict[str, Any]:
    proc = subprocess.run(
        ["pandoc", "--from", fmt, "--to", "json", str(path)],
        capture_output=True,
        timeout=60,
        check=True,
    )
    return json.loads(proc.stdout)


def _fallback_markdown_ast(text: str) -> dict[str, Any]:
    """Minimal heading splitter used only when pandoc is not installed."""
    blocks: list[dict[str, Any]] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            blocks.append({"t": "RawBlock", "c": ["markdown", "\n".join(buf).strip()]})
            buf.clear()

    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = re.match(r"^(#{1,6})\s+(.*)$", line) if not in_fence else None
        if m:
            flush()
            blocks.append({"t": "Header", "c": [len(m.group(1)), ["", [], []], [{"t": "Str", "c": m.group(2).strip()}]]})
        else:
            buf.append(line)
    flush()
    return {"blocks": blocks}


def ingest_document(project_id: str, root: Path, path: Path) -> DocumentNode | None:
    rel = path.relative_to(root).as_posix()
    fmt = PANDOC_FORMATS.get(path.suffix.lower())
    if fmt is None:
        return None
    raw_bytes = path.read_bytes()
    file_hash = sha256_text(raw_bytes.decode("utf-8", errors="replace"))

    if pandoc_available():
        try:
            ast = run_pandoc_json(path, fmt)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            return None
    elif fmt in ("gfm", "markdown"):
        ast = _fallback_markdown_ast(raw_bytes.decode("utf-8", errors="replace"))
    else:
        return None

    doc_id = f"doc:{project_id}:{rel}"
    sections: list[DocSectionNode] = []
    stack: list[tuple[int, str]] = []  # (level, section_id)
    current: dict[str, Any] = {"heading": Path(rel).stem, "level": 0, "anchor": "preamble", "blocks": []}
    order = 0
    title = Path(rel).stem

    def emit(sec: dict[str, Any]) -> None:
        nonlocal order
        codes: list[str] = []
        links: list[str] = []
        langs: list[str] = []
        content = _blocks_text(sec["blocks"], codes, links, langs).strip()
        if not content and sec["level"] == 0:
            return
        while stack and stack[-1][0] >= sec["level"] and sec["level"] > 0:
            stack.pop()
        parent = stack[-1][1] if stack else None
        sec_id = f"sec:{project_id}:{rel}#{sec['anchor']}-{order}"
        body = f"{'#' * max(sec['level'], 1)} {sec['heading']}\n\n{content}".strip()
        sections.append(
            DocSectionNode(
                id=sec_id,
                project_id=project_id,
                doc_path=rel,
                heading=sec["heading"],
                level=sec["level"],
                anchor=sec["anchor"],
                order_index=order,
                parent_section_id=parent,
                content=body,
                inline_codes=sorted(set(codes)),
                links=sorted(set(links)),
                code_blocks_lang=sorted(set(langs)),
                sha256=sha256_text(body),
                token_count=estimate_tokens(body),
            )
        )
        if sec["level"] > 0:
            stack.append((sec["level"], sec_id))
        order += 1

    for blk in ast.get("blocks", []):
        if blk.get("t") == "Header":
            emit(current)
            level, attr, inlines = blk["c"]
            heading = _inline_text(inlines, [], [])
            if level == 1 and title == Path(rel).stem:
                title = heading
            current = {"heading": heading, "level": level, "anchor": attr[0] or slugify(heading), "blocks": []}
        else:
            current["blocks"].append(blk)
    emit(current)

    return DocumentNode(id=doc_id, project_id=project_id, path=rel, format=fmt, title=title, sha256=file_hash, sections=sections)
