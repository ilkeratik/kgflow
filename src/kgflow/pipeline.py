"""Incremental project ingestion pipeline (docs + code + rules/skills + git -> Neo4j)."""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from kgflow.config import KGFlowConfig
from kgflow.embedder import Embedder
from kgflow.graph import GraphStore, mention_keys, search_terms
from kgflow.ingest.code_ast import LANG_BY_EXT, ingest_code_file
from kgflow.ingest.git_history import ingest_git_history
from kgflow.ingest.pandoc_docs import PANDOC_FORMATS, ingest_document, is_agent_instruction_file
from kgflow.ingest.rules_skills import discover_instruction_files, ingest_instruction_file
from kgflow.models import estimate_tokens, sha256_text

import re

_BACKTICK_RE = re.compile(r"`([^`\n]{2,120})`")


@dataclass
class IngestReport:
    scanned: int = 0
    added: int = 0
    updated: int = 0
    removed: int = 0
    unchanged: int = 0
    symbols: int = 0
    sections: int = 0
    rules: int = 0
    skills: int = 0
    commits: int = 0
    embedding_backend: str = ""
    seconds: float = 0.0
    edges: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def _list_project_files(cfg: KGFlowConfig) -> list[Path]:
    root = cfg.project_root
    files: list[Path] = []
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
            capture_output=True, timeout=30, check=True,
        )
        rels = [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]
        files = [root / p for p in rels]
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        for p in root.rglob("*"):
            if p.is_file():
                files.append(p)
    result = []
    for p in files:
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            continue
        # Keep agent dot-dirs (handled by rule ingester), skip ignored dirs.
        if any(part in cfg.ignore_dirs for part in rel_parts[:-1]):
            continue
        if p.is_file():
            result.append(p)
    return result


def _classify(rel: Path) -> str | None:
    if is_agent_instruction_file(rel) or rel.name in (".cursorrules", ".clinerules"):
        return "instruction"
    ext = rel.suffix.lower()
    if ext in LANG_BY_EXT:
        return "code"
    if ext in PANDOC_FORMATS:
        return "doc"
    return None


class Ingestor:
    def __init__(self, cfg: KGFlowConfig, store: GraphStore, embedder: Embedder, log: Callable[[str], None] | None = None) -> None:
        self.cfg = cfg
        self.store = store
        self.embedder = embedder
        self.log = log or (lambda _m: None)

    def run(self, full: bool = False, only_paths: list[str] | None = None, with_git: bool = True) -> IngestReport:
        t0 = time.time()
        rep = IngestReport()
        cfg = self.cfg
        root = cfg.project_root
        self.store.ensure_schema()
        if full:
            self.store.wipe_project()
            self.store.ensure_schema()

        existing = self.store.file_hashes()
        instruction_set = {p.resolve() for p in discover_instruction_files(root, cfg.ignore_dirs)}
        candidates = {p.resolve() for p in _list_project_files(cfg)} | instruction_set
        if only_paths:
            wanted = {(root / p).resolve() for p in only_paths}
            candidates = {p for p in candidates if p in wanted} | {p for p in wanted if p.is_file()}

        current: dict[str, tuple[Path, str]] = {}
        for p in sorted(candidates):
            rel = p.relative_to(root)
            kind = "instruction" if p in instruction_set else _classify(rel)
            if kind:
                current[rel.as_posix()] = (p, kind)
        rep.scanned = len(current)

        # Removed files (only when scanning everything)
        if not only_paths:
            for path in set(existing) - set(current):
                self.store.delete_source(path)
                rep.removed += 1

        file_rows: list[dict[str, Any]] = []
        knowledge: dict[str, list[dict[str, Any]]] = {"Symbol": [], "DocSection": [], "Rule": [], "Commit": []}
        skill_rows: list[dict[str, Any]] = []
        skill_rule_pairs: list[dict[str, str]] = []
        embed_texts: list[str] = []
        embed_targets: list[dict[str, Any]] = []

        def queue(label: str, row: dict[str, Any], text: str) -> None:
            knowledge[label].append(row)
            embed_texts.append(text)
            embed_targets.append(row)

        pid = cfg.project_id
        for rel, (path, kind) in current.items():
            try:
                raw = path.read_bytes().decode("utf-8", errors="replace")
            except OSError as exc:
                rep.errors.append(f"{rel}: {exc}")
                continue
            sha = sha256_text(raw)
            if not full and existing.get(rel) == sha:
                rep.unchanged += 1
                continue
            if rel in existing:
                self.store.delete_source(rel)
                rep.updated += 1
            else:
                rep.added += 1
            file_tokens = estimate_tokens(raw)

            try:
                if kind == "code":
                    cf = ingest_code_file(pid, root, path)
                    if cf is None:
                        continue
                    file_rows.append({
                        "id": cf.id, "path": rel, "kind": "CodeFile", "sha256": sha,
                        "props": {"language": cf.language, "module_name": cf.module_name, "loc": cf.loc,
                                  "imports": cf.imports, "token_count": file_tokens, "title": rel},
                    })
                    for s in cf.symbols:
                        text = f"{s.kind} {s.qualified_name}\n{s.signature}\n{s.docstring}\n{s.content[:1800]}"
                        queue("Symbol", {
                            "id": s.id,
                            "parent_id": s.parent_symbol_id or cf.id,
                            "parent_rel": "MEMBER_OF" if s.parent_symbol_id else "DEFINES",
                            "parent_dir": "in" if s.parent_symbol_id else "out",
                            "props": {
                                "source_path": rel, "file_path": rel, "name": s.name, "qualified_name": s.qualified_name,
                                "parent_symbol_id": s.parent_symbol_id,
                                "kind": s.kind, "start_line": s.start_line, "end_line": s.end_line, "signature": s.signature,
                                "docstring": s.docstring[:1500], "content": s.content[:12000], "calls": s.calls, "bases": s.bases,
                                "sha256": s.sha256, "token_count": s.token_count, "title": f"{s.kind} {s.qualified_name}",
                                "text": text[:4000], "search_terms": search_terms(s.qualified_name, s.signature, rel),
                            },
                        }, text)
                    rep.symbols += len(cf.symbols)

                elif kind == "doc":
                    doc = ingest_document(pid, root, path)
                    if doc is None:
                        continue
                    file_rows.append({
                        "id": doc.id, "path": rel, "kind": "Document", "sha256": sha,
                        "props": {"format": doc.format, "title": doc.title, "token_count": file_tokens},
                    })
                    prev_id = None
                    for sec in doc.sections:
                        text = f"{rel} > {sec.heading}\n{sec.content[:2400]}"
                        queue("DocSection", {
                            "id": sec.id,
                            "parent_id": doc.id, "parent_rel": "HAS_SECTION", "parent_dir": "out",
                            "props": {
                                "source_path": rel, "doc_path": rel, "doc_sha256": sha, "heading": sec.heading, "level": sec.level,
                                "anchor": sec.anchor, "order_index": sec.order_index, "content": sec.content[:12000],
                                "inline_codes": sec.inline_codes[:80], "links": sec.links[:80],
                                "mention_keys": mention_keys(sec.inline_codes + [l for l in sec.links if not l.startswith("http")]),
                                "sha256": sec.sha256, "token_count": sec.token_count, "title": f"{doc.title} > {sec.heading}",
                                "text": text[:4000], "search_terms": search_terms(sec.heading, " ".join(sec.inline_codes)),
                                "parent_section_id": sec.parent_section_id, "prev_section_id": prev_id,
                            },
                        }, text)
                        prev_id = sec.id
                    rep.sections += len(doc.sections)

                elif kind == "instruction":
                    skill, rules = ingest_instruction_file(pid, root, path)
                    file_id = f"ifile:{pid}:{rel}"
                    file_rows.append({
                        "id": file_id, "path": rel, "kind": "InstructionFile", "sha256": sha,
                        "props": {"token_count": file_tokens, "title": rel},
                    })
                    if skill:
                        skill_rows.append({
                            "id": skill.id, "file_id": file_id,
                            "props": {"name": skill.name, "description": skill.description, "path": rel, "source_path": rel,
                                      "platform": skill.platform, "sha256": skill.sha256, "token_count": file_tokens},
                        })
                        rep.skills += 1
                    for r in rules:
                        text = f"[{r.platform} {r.rule_type}] {r.section}\n{r.content[:2400]}"
                        queue("Rule", {
                            "id": r.id, "parent_id": file_id, "parent_rel": "DECLARES", "parent_dir": "out",
                            "props": {
                                "source_path": rel, "platform": r.platform, "section": r.section, "rule_type": r.rule_type,
                                "scope_glob": r.scope_glob, "priority": r.priority, "content": r.content[:12000],
                                "mention_keys": mention_keys(_BACKTICK_RE.findall(r.content)),
                                "sha256": r.sha256, "token_count": r.token_count, "title": f"{rel} > {r.section}",
                                "text": text[:4000], "search_terms": search_terms(r.section, rel),
                                "skill_name": skill.name if skill else None,
                            },
                        }, text)
                        if skill:
                            skill_rule_pairs.append({"skill_id": skill.id, "rule_id": r.id})
                    rep.rules += len(rules)
            except Exception as exc:  # keep ingesting other files
                rep.errors.append(f"{rel}: {type(exc).__name__}: {exc}")

        if with_git and not only_paths:
            known = self.store.existing_commit_hashes()
            for c in ingest_git_history(pid, root, cfg.max_git_commits):
                if c.commit_hash in known:
                    continue
                files_txt = ", ".join(f["path"] for f in c.modified_files[:25])
                text = f"commit {c.short_hash}: {c.subject}\n{c.body}\nfiles: {files_txt}"
                queue("Commit", {
                    "id": c.id,
                    "props": {
                        "source_path": None, "commit_hash": c.commit_hash, "short_hash": c.short_hash, "author": c.author,
                        "timestamp": c.timestamp, "subject": c.subject, "body": c.body,
                        "files": [f["path"] for f in c.modified_files], "content": text[:6000],
                        "token_count": c.token_count + estimate_tokens(files_txt), "title": f"commit {c.short_hash}: {c.subject}",
                        "text": text[:4000], "search_terms": search_terms(c.subject, files_txt),
                    },
                    "_mods": c.modified_files,
                }, text)
                rep.commits += 1

        # Embeddings (batched + content-addressed cache)
        if embed_texts:
            self.log(f"embedding {len(embed_texts)} nodes ...")
            for i in range(0, len(embed_texts), 128):
                vecs = self.embedder.embed_texts(embed_texts[i : i + 128])
                for row, vec in zip(embed_targets[i : i + 128], vecs):
                    row["props"]["embedding"] = vec
        rep.embedding_backend = self.embedder.active_backend

        # Writes
        self.store.write_source_files(file_rows)
        for label in ("Symbol", "DocSection", "Rule", "Commit"):
            rows = knowledge[label]
            # Ensure parent symbols exist before MEMBER_OF linking: write all nodes, then edges (handled in write_knowledge)
            self.store.write_knowledge(label, [{k: v for k, v in r.items() if k != "_mods"} for r in rows])
        self.store.write_skills(skill_rows)
        self.store.link_rules_to_skills(skill_rule_pairs)
        self.store.q(
            """
            MATCH (s:DocSection {project_id:$pid}) WHERE s.parent_section_id IS NOT NULL
            MATCH (p:DocSection {id: s.parent_section_id}) MERGE (s)-[:SUBSECTION_OF]->(p)
            WITH 1 AS _ MATCH (s:DocSection {project_id:$pid}) WHERE s.prev_section_id IS NOT NULL
            MATCH (p:DocSection {id: s.prev_section_id}) MERGE (p)-[:NEXT]->(s)
            """,
            pid=pid,
        )
        mods = [
            {"commit_id": r["id"], "path": m["path"], "added": m["added"], "removed": m["removed"]}
            for r in knowledge["Commit"] for m in r.get("_mods", [])
        ]
        self.store.write_commit_edges(mods)
        if only_paths is None or rep.added or rep.updated:
            # Re-link commits to any newly added files
            self.store.q(
                """
                MATCH (c:Commit {project_id:$pid}) UNWIND c.files AS fp
                MATCH (f:SourceFile {project_id:$pid, path: fp}) MERGE (c)-[:MODIFIED]->(f)
                """,
                pid=pid,
            )
        rep.edges = self.store.resolve_cross_edges()
        rep.seconds = round(time.time() - t0, 2)
        return rep
