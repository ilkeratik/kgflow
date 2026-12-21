"""Core domain models, node schemas, provenance IDs, and token estimation."""

from __future__ import annotations

import hashlib
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

_TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


_REF_PREFIX = {"sym:": "S", "sec:": "D", "rule:": "R", "lesson:": "L", "commit:": "C", "file:": "F", "doc:": "D"}


def short_ref(node_id: str) -> str:
    """Compact deterministic citation alias (~3 tokens vs 20-25 tokens for full node ids)."""
    prefix = next((v for k, v in _REF_PREFIX.items() if node_id.startswith(k)), "N")
    return f"{prefix}-{sha256_text(node_id)[:8]}"


def estimate_tokens(text: str) -> int:
    """Fast deterministic subword token estimate accurate within ~6% of BPE tokenizers."""
    if not text:
        return 0
    pieces = len(_TOKEN_SPLIT_RE.findall(text))
    char_est = len(text) / 3.8
    return max(1, int((pieces * 0.85 + char_est * 0.45) / 1.15))


class DocSectionNode(BaseModel):
    id: str
    project_id: str
    doc_path: str
    heading: str
    level: int
    anchor: str
    order_index: int
    parent_section_id: str | None = None
    content: str
    inline_codes: list[str] = Field(default_factory=list)
    links: list[str] = Field(default_factory=list)
    code_blocks_lang: list[str] = Field(default_factory=list)
    sha256: str
    token_count: int
    embedding: list[float] = Field(default_factory=list)


class DocumentNode(BaseModel):
    id: str
    project_id: str
    path: str
    format: str
    title: str
    sha256: str
    sections: list[DocSectionNode] = Field(default_factory=list)


class SymbolNode(BaseModel):
    id: str
    project_id: str
    file_path: str
    name: str
    qualified_name: str
    kind: Literal["class", "function", "method", "interface", "type", "constant"]
    start_line: int
    end_line: int
    signature: str
    docstring: str = ""
    content: str
    parent_symbol_id: str | None = None
    calls: list[str] = Field(default_factory=list)
    bases: list[str] = Field(default_factory=list)
    sha256: str
    token_count: int
    embedding: list[float] = Field(default_factory=list)

    @property
    def skeleton(self) -> str:
        doc_first = self.docstring.strip().splitlines()[0] if self.docstring.strip() else ""
        calls_str = f" | calls: {', '.join(self.calls[:6])}" if self.calls else ""
        doc_str = f" — {doc_first[:120]}" if doc_first else ""
        return f"{self.signature} [{self.file_path}:L{self.start_line}-L{self.end_line}]{doc_str}{calls_str}"


class CodeFileNode(BaseModel):
    id: str
    project_id: str
    path: str
    language: str
    module_name: str
    loc: int
    sha256: str
    imports: list[str] = Field(default_factory=list)
    symbols: list[SymbolNode] = Field(default_factory=list)


class RuleNode(BaseModel):
    id: str
    project_id: str
    source_path: str
    platform: str  # kilocode | agents | claude | cursor | universal
    section: str
    rule_type: Literal["rule", "skill_instruction", "workflow", "constraint"]
    scope_glob: str = "*"
    priority: int = 5
    content: str
    sha256: str
    token_count: int
    embedding: list[float] = Field(default_factory=list)


class SkillNode(BaseModel):
    id: str
    project_id: str
    name: str
    path: str
    description: str
    platform: str
    sha256: str
    rules: list[RuleNode] = Field(default_factory=list)


class CommitNode(BaseModel):
    id: str
    project_id: str
    commit_hash: str
    short_hash: str
    author: str
    timestamp: str
    subject: str
    body: str = ""
    modified_files: list[dict[str, Any]] = Field(default_factory=list)
    token_count: int = 0
    embedding: list[float] = Field(default_factory=list)


class LessonNode(BaseModel):
    id: str
    project_id: str
    task_summary: str
    insight: str
    anti_pattern: str = ""
    evidence_refs: list[str] = Field(default_factory=list)
    confidence: float = 0.9
    status: Literal["verified", "promoted", "archived"] = "verified"
    created_at: str
    token_count: int
    embedding: list[float] = Field(default_factory=list)


class PackedItem(BaseModel):
    node_id: str
    node_type: str  # Symbol | DocSection | Rule | Lesson | Commit
    representation: Literal["full", "skeleton"]
    path: str
    span: str = ""
    sha256: str = ""
    score: float
    token_cost: int
    title: str
    content: str
    provenance_tag: str
    relations: list[str] = Field(default_factory=list)


class BlastRadiusItem(BaseModel):
    symbol_id: str
    qualified_name: str
    file_path: str
    span: str
    relation: str


class ContextPack(BaseModel):
    task: str
    project_id: str
    token_budget: int
    tokens_used: int
    raw_equivalent_tokens: int
    compression_ratio: float
    retrieval_algo: str = "rrf+ppr"
    watermark_sha: str = ""
    degraded_sources: list[str] = Field(default_factory=list)
    stale_nodes: list[str] = Field(default_factory=list)
    active_rules: list[PackedItem] = Field(default_factory=list)
    primary_context: list[PackedItem] = Field(default_factory=list)
    dependency_skeletons: list[PackedItem] = Field(default_factory=list)
    blast_radius: list[BlastRadiusItem] = Field(default_factory=list)

    @property
    def budget_utilization_pct(self) -> float:
        return round(100.0 * self.tokens_used / max(1, self.token_budget), 1)

    def to_prompt_markdown(self) -> str:
        freshness = (
            f"FRESH (0 stale spans)"
            if not self.stale_nodes
            else f"STALE ({len(self.stale_nodes)} modified since ingest — run `kg_ingest`)"
        )
        wm = f" | watermark `{self.watermark_sha}`" if self.watermark_sha else ""
        # Static-first ordering so shared project rules remain in the KV-cacheable prompt prefix across runs
        lines: list[str] = [
            "# Grounded Knowledge Graph Context Pack",
            "- **Citation Rule**: Cite `[ref: <node_id>]` for every architectural claim, symbol contract, or rule you rely on.",
            "",
        ]
        if self.active_rules:
            lines.append("## 1. Active Project Rules, Skills & Verified Lessons (MUST FOLLOW)")
            for item in self.active_rules:
                lines.append(f"### {item.title} `{item.provenance_tag}`")
                lines.append(item.content.strip())
                lines.append("")

        if self.degraded_sources:
            lines.append("## 0. FAIL-LOUD SOURCE HEALTH ALERT (DEGRADED)")
            lines.append(
                "One or more knowledge/context sources are degraded or unreachable. "
                "Do NOT silently omit missing coverage or present partial results as complete:"
            )
            for src in self.degraded_sources:
                lines.append(f"- `[SOURCE_DEGRADED]` `{src}`")
            lines.append("")

        lines.extend([
            "## Pack Telemetry & Task Scope",
            f"- **Task**: {self.task}",
            f"- **Token Efficiency**: {self.tokens_used}/{self.token_budget} tokens "
            f"({self.budget_utilization_pct:.1f}% budget · compressed {self.compression_ratio:.1f}x from {self.raw_equivalent_tokens} raw file tokens | {self.retrieval_algo}{wm})",
            f"- **Freshness**: {freshness}",
            "",
        ])

        if self.primary_context:
            lines.append("## 2. Grounded Code Symbols, Pandoc Doc Sections & Commit Rationale")
            for item in self.primary_context:
                rel_note = f" (links: {', '.join(item.relations[:5])})" if item.relations else ""
                lines.append(f"### [{item.node_type}] {item.title} `{item.provenance_tag}`{rel_note}")
                lines.append(item.content.strip())
                lines.append("")

        if self.dependency_skeletons:
            lines.append("## 3. Connected Graph Neighbors (PPR-Ranked Signatures & Contracts)")
            for skel in self.dependency_skeletons:
                lines.append(f"- `{skel.provenance_tag}` {skel.content.strip()}")
            lines.append("")

        if self.blast_radius:
            lines.append("## 4. Blast Radius (Dependents / Callers Affected by Edits)")
            for br in self.blast_radius:
                lines.append(f"- `{br.qualified_name}` ({br.file_path}:{br.span}) via `{br.relation}` `ref: {short_ref(br.symbol_id)}`")
            lines.append("")

        # Recency anchor ("Lost in the Middle" U-shaped placement)
        footer_parts = ["Cite `[ref: <id>]` verbatim"]
        if self.stale_nodes:
            footer_parts.append(f"refresh stale spans: {', '.join(short_ref(x) for x in self.stale_nodes[:3])}")
        footer_parts.append("mark missing facts as `NOT IN CONTEXT`")
        lines.append(f"> **Grounding reminder**: {' · '.join(footer_parts)}.")
        lines.append("")

        return "\n".join(lines).strip() + "\n"


class VerificationIssue(BaseModel):
    severity: Literal["error", "warning"]
    category: Literal[
        "missing_file",
        "hallucinated_symbol",
        "invalid_citation",
        "stale_span_hash",
        "weak_grounding",
        "signature_mismatch",
        "rule_violation",
        "prompt_injection_risk",
        "verifier_weakening",
    ]
    subject: str
    detail: str
    repair_hint: str


class VerificationVerdict(BaseModel):
    passed: bool
    hallucination_risk: float  # 0.0 (fully grounded) .. 1.0 (high risk)
    verified_citations: list[str] = Field(default_factory=list)
    verified_symbols: list[str] = Field(default_factory=list)
    verified_files: list[str] = Field(default_factory=list)
    issues: list[VerificationIssue] = Field(default_factory=list)
    repair_hints: list[str] = Field(default_factory=list)


class BoostProposal(BaseModel):
    proposal_id: str
    created_at: str
    status: Literal["staged", "applied", "rejected"] = "staged"
    target_kind: Literal["skill", "rule", "agents_md"]
    target_path: str
    skill_name: str | None = None
    title: str
    summary: str
    rationale: str
    evidence_refs: list[str]
    dedup_action: Literal["create_section", "merge_refine", "create_skill"]
    similar_existing_rule_id: str | None = None
    similarity_score: float = 0.0
    token_delta: int = 0
    base_sha256: str = ""
    lesson_id: str | None = None
    unified_diff: str
    new_content: str
