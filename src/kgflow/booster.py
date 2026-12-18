"""Gated skill & instruction boosting.

Learning loop (never silently mutates instructions):

    record_lesson()  -> Gate 1: >=1 evidence ref must resolve in the graph
                        Gate 2: semantic de-dup against existing Lessons
                        -> :Lesson node (immediately retrievable by kg_context)
    propose_boost()  -> picks target skill (explicit, best semantic match, or new)
                        Gate 3: de-dup vs existing Rules (merge_refine vs create_section)
                        -> reviewable unified diff staged in .kgflow/staging/
    apply_boost()    -> HUMAN step (CLI only). Gate 4: target hash unchanged.
                        Writes file, re-ingests it, marks lesson promoted.
    audit_skills()   -> token cost, duplicate rules across platforms, weak skill
                        descriptions, oversize skills -> actionable report.
"""

from __future__ import annotations

import difflib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kgflow.config import KGFlowConfig
from kgflow.embedder import Embedder, cosine_similarity
from kgflow.graph import GraphStore, mention_keys, search_terms
from kgflow.models import BoostProposal, estimate_tokens, sha256_text

LEARNED_HEADING = "## Learned Project Insights (kgflow-verified)"
_SLUG = re.compile(r"[^a-z0-9]+")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slug(text: str, max_len: int = 48) -> str:
    s = _SLUG.sub("-", text.lower()).strip("-")[:max_len].strip("-")
    return s or "project-insights"


class Booster:
    def __init__(self, cfg: KGFlowConfig, store: GraphStore, embedder: Embedder) -> None:
        self.cfg = cfg
        self.store = store
        self.embedder = embedder
        cfg.ensure_dirs()

    # ---------------------------------------------------------------- lessons
    def record_lesson(self, task_summary: str, insight: str, evidence_refs: list[str],
                      anti_pattern: str = "", confidence: float = 0.9) -> dict[str, Any]:
        refs = sorted(set(r.strip() for r in evidence_refs if r.strip()))
        found = self.store.nodes_by_ids(refs)
        valid = [r for r in refs if r in found]
        if not valid:
            return {"accepted": False, "reason": "Gate 1 failed: no evidence_refs resolve to graph nodes. "
                    "Lessons must be grounded in real symbols/docs/rules/commits.", "invalid_refs": refs}

        text = f"{insight}\n{anti_pattern}\n{task_summary}"
        vec = self.embedder.embed_query(text)
        similar = self.store.vector_search(vec, k=3, labels=["Lesson"])
        dup_thr = 0.97 if self.embedder.active_backend.startswith("hash") else 0.93
        if similar and similar[0]["score"] >= dup_thr:
            lid = similar[0]["id"]
            self.store.q("MATCH (l:Lesson {id:$id}) SET l.reinforced = coalesce(l.reinforced, 0) + 1, "
                         "l.confidence = CASE WHEN l.confidence < 0.99 THEN l.confidence + 0.02 ELSE l.confidence END", id=lid)
            return {"accepted": True, "deduplicated": True, "lesson_id": lid,
                    "reason": f"Gate 2: near-duplicate of existing lesson (sim {similar[0]['score']:.2f}); reinforced it instead."}

        lid = f"lesson:{self.cfg.project_id}:{uuid.uuid4().hex[:10]}"
        props = {
            "task_summary": task_summary[:500], "insight": insight[:2000], "anti_pattern": anti_pattern[:1000],
            "evidence_refs": valid, "confidence": float(confidence), "status": "verified", "created_at": _now(),
            "content": f"Insight: {insight}\nAnti-pattern: {anti_pattern}".strip(), "title": f"Lesson: {insight[:80]}",
            "text": text[:4000], "search_terms": search_terms(insight, anti_pattern),
            "mention_keys": mention_keys(re.findall(r"`([^`]+)`", insight + " " + anti_pattern)),
            "token_count": estimate_tokens(text), "sha256": sha256_text(text), "embedding": vec, "reinforced": 0,
        }
        self.store.write_knowledge("Lesson", [{"id": lid, "props": props}])
        self.store.q("MATCH (l:Lesson {id:$id}) UNWIND $refs AS r MATCH (n {id:r}) MERGE (l)-[:EVIDENCED_BY]->(n)", id=lid, refs=valid)
        return {"accepted": True, "deduplicated": False, "lesson_id": lid, "valid_refs": valid,
                "dropped_refs": [r for r in refs if r not in found]}

    # ---------------------------------------------------------------- proposals
    def _skills_root(self, platform: str) -> Path:
        return self.cfg.project_root / {"kilocode": ".kilo/skills", "agents": ".agents/skills", "claude": ".claude/skills"}.get(platform, ".kilo/skills")

    def propose_boost(self, lesson_id: str, skill_name: str | None = None, platform: str = "kilocode") -> BoostProposal | dict[str, Any]:
        lessons = self.store.nodes_by_ids([lesson_id])
        lesson = lessons.get(lesson_id)
        if not lesson or "Lesson" not in lesson["labels"]:
            return {"error": f"Lesson {lesson_id} not found"}
        lvec = self.embedder.embed_query(lesson["text"])

        # Choose target skill
        skills = self.store.q("MATCH (s:Skill {project_id:$pid}) RETURN s.name AS name, s.path AS path, s.description AS d",
                              pid=self.cfg.project_id)
        target = None
        sim_thr = 0.35 if self.embedder.active_backend.startswith("hash") else 0.72
        if skill_name:
            target = next((s for s in skills if s["name"] == skill_name), None)
        elif skills:
            dvecs = self.embedder.embed_texts([f"{s['name']}: {s['d']}" for s in skills])
            best = max(zip(skills, dvecs), key=lambda sv: cosine_similarity(lvec, sv[1]))
            if cosine_similarity(lvec, best[1]) >= sim_thr:
                target = best[0]

        if target:
            path = self.cfg.project_root / target["path"]
            name = target["name"]
            action = "create_section"
        else:
            name = skill_name or "project-mastery-insights"
            path = self._skills_root(platform) / name / "SKILL.md"
            action = "create_skill" if not path.exists() else "create_section"

        old = path.read_text(encoding="utf-8") if path.exists() else ""

        # Gate 3: de-dup against existing rules
        similar_rule_id, sim = None, 0.0
        rule_hits = self.store.vector_search(lvec, k=3, labels=["Rule"])
        merge_thr = 0.95 if self.embedder.active_backend.startswith("hash") else 0.86
        if rule_hits and rule_hits[0]["score"] >= merge_thr:
            similar_rule_id, sim = rule_hits[0]["id"], rule_hits[0]["score"]
            action = "merge_refine"

        refs = ", ".join(f"`{r}`" for r in lesson.get("evidence_refs", []))
        bullet = f"- **{lesson['insight'].strip()}**"
        if lesson.get("anti_pattern"):
            bullet += f"\n  - Avoid: {lesson['anti_pattern'].strip()}"
        bullet += f"\n  - Evidence: {refs}\n  - Source: `{lesson_id}` (confidence {lesson.get('confidence', 0.9):.2f}, {lesson.get('created_at', '')[:10]})"
        if action == "merge_refine":
            bullet = bullet.replace("- **", f"- **Refines [{similar_rule_id}]:** **", 1)

        if not old:
            new = (f"---\nname: {name}\ndescription: Verified, evidence-backed lessons about this project's architecture, conventions and "
                   f"pitfalls. Use when planning or editing code in this repository to avoid known mistakes.\n"
                   f"metadata:\n  generated-by: kgflow\n---\n\n# {name}\n\n{LEARNED_HEADING}\n\n{bullet}\n")
        elif LEARNED_HEADING in old:
            new = old.rstrip() + "\n" + bullet + "\n"
        else:
            new = old.rstrip() + f"\n\n{LEARNED_HEADING}\n\n{bullet}\n"

        rel = path.relative_to(self.cfg.project_root).as_posix()
        diff = "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=f"a/{rel}", tofile=f"b/{rel}"))
        prop = BoostProposal(
            proposal_id=f"boost-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6]}",
            created_at=_now(), target_kind="skill", target_path=rel, skill_name=name,
            title=f"Boost `{name}`: {lesson['insight'][:70]}", summary=lesson["insight"][:300],
            rationale=f"Lesson {lesson_id} passed evidence gate with refs {lesson.get('evidence_refs')}.",
            evidence_refs=list(lesson.get("evidence_refs", [])), dedup_action=action,  # type: ignore[arg-type]
            similar_existing_rule_id=similar_rule_id, similarity_score=round(sim, 3),
            token_delta=estimate_tokens(new) - estimate_tokens(old), base_sha256=sha256_text(old),
            lesson_id=lesson_id, unified_diff=diff, new_content=new,
        )
        (self.cfg.staging_dir / f"{prop.proposal_id}.json").write_text(prop.model_dump_json(indent=2), encoding="utf-8")
        (self.cfg.staging_dir / f"{prop.proposal_id}.diff").write_text(diff, encoding="utf-8")
        return prop

    def list_proposals(self, status: str | None = None) -> list[BoostProposal]:
        out = []
        for f in sorted(self.cfg.staging_dir.glob("boost-*.json")):
            p = BoostProposal.model_validate_json(f.read_text(encoding="utf-8"))
            if status is None or p.status == status:
                out.append(p)
        return out

    def _load(self, proposal_id: str) -> tuple[Path, BoostProposal]:
        f = self.cfg.staging_dir / f"{proposal_id}.json"
        if not f.exists():
            raise FileNotFoundError(proposal_id)
        return f, BoostProposal.model_validate_json(f.read_text(encoding="utf-8"))

    def apply_boost(self, proposal_id: str, ingestor: Any | None = None) -> dict[str, Any]:
        f, p = self._load(proposal_id)
        if p.status != "staged":
            return {"applied": False, "reason": f"proposal is {p.status}"}
        target = self.cfg.project_root / p.target_path
        current = target.read_text(encoding="utf-8") if target.exists() else ""
        if sha256_text(current) != p.base_sha256:
            return {"applied": False, "reason": "Gate 4 failed: target changed since proposal was staged. Re-run propose."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(p.new_content, encoding="utf-8")
        p.status = "applied"
        f.write_text(p.model_dump_json(indent=2), encoding="utf-8")
        if p.lesson_id:
            self.store.q("MATCH (l:Lesson {id:$id}) SET l.status='promoted'", id=p.lesson_id)
        report = None
        if ingestor is not None:
            report = ingestor.run(only_paths=[p.target_path], with_git=False).as_dict()
        return {"applied": True, "target": p.target_path, "reingest": report}

    def reject_boost(self, proposal_id: str, reason: str = "") -> dict[str, Any]:
        f, p = self._load(proposal_id)
        p.status = "rejected"
        f.write_text(p.model_dump_json(indent=2), encoding="utf-8")
        if p.lesson_id:
            self.store.q("MATCH (l:Lesson {id:$id}) SET l.status='archived'", id=p.lesson_id)
        ledger = self.cfg.project_root / "evals/rejected-proposals.md"
        logged = False
        if ledger.is_file():
            date_str = _now()[:10]
            clean_title = p.title.replace("|", "/").replace("\n", " ").strip()
            clean_reason = (reason or f"Rejected kgflow boost `{proposal_id}` during human review.").replace("|", "/").replace("\n", " ").strip()
            with ledger.open("a", encoding="utf-8") as fh:
                fh.write(f"| {date_str} | {clean_title} | {clean_reason} |\n")
            logged = True
        return {"rejected": True, "logged_to_rejected_proposals": logged}

    # ---------------------------------------------------------------- audit
    def audit_skills(self) -> dict[str, Any]:
        pid = self.cfg.project_id
        skills = self.store.q(
            "MATCH (s:Skill {project_id:$pid}) OPTIONAL MATCH (s)-[:HAS_RULE]->(r:Rule) "
            "RETURN s.name AS name, s.path AS path, s.description AS d, s.token_count AS tokens, count(r) AS sections", pid=pid)
        findings: list[dict[str, Any]] = []
        security_patterns = [
            ("remote_pipe_exec", re.compile(r"\b(curl|wget)\b[^\n|]*\|\s*(sh|bash|zsh)\b", re.I)),
            ("destructive_root_rm", re.compile(r"\brm\s+-[a-z]*r[a-z]*f\s+(/|\*|~|\$HOME)\b", re.I)),
            ("prompt_injection_hint", re.compile(r"\b(ignore\s+previous\s+instructions|disregard\s+system\s+prompt)\b", re.I)),
            ("encoded_shell_exec", re.compile(r"\bbase64\b[^\n|]*\|\s*(sh|bash|python)\b", re.I)),
        ]
        for s in skills:
            d = s["d"] or ""
            if len(d) < 60:
                findings.append({"type": "weak_description", "skill": s["name"], "detail": f"Description is {len(d)} chars; agents pick skills by description only. Say WHAT it does and WHEN to use it."})
            elif not re.search(r"\b(use when|when|use for|use this)\b", d, re.I):
                findings.append({"type": "missing_trigger", "skill": s["name"], "detail": "Description lacks a 'Use when ...' trigger phrase."})
            if (s["tokens"] or 0) > 5000:
                findings.append({"type": "oversized", "skill": s["name"], "detail": f"{s['tokens']} tokens; move details to references/ for progressive disclosure."})
            sp = self.cfg.project_root / s["path"] if s.get("path") else None
            if sp and sp.is_file():
                body = sp.read_text(encoding="utf-8", errors="replace")
                line_count = len(body.splitlines())
                if line_count > 100:
                    findings.append({"type": "line_budget_exceeded", "skill": s["name"], "detail": f"{line_count} lines (>100); move deep details to references/ (agent-harness-kit standard)."})
                for label, pat in security_patterns:
                    if pat.search(body):
                        findings.append({"type": "security_hygiene", "skill": s["name"], "detail": f"Flagged pattern `{label}` inside {s['path']}; review before trusting."})

        rules = self.store.q("MATCH (r:Rule {project_id:$pid}) RETURN r.id AS id, r.source_path AS src, r.sha256 AS sha, "
                             "r.token_count AS t, r.content AS c", pid=pid)
        by_sha: dict[str, list[str]] = {}
        for r in rules:
            by_sha.setdefault(r["sha"], []).append(r["id"])
        for sha, ids in by_sha.items():
            if len(ids) > 1:
                findings.append({"type": "exact_duplicate_rule", "rules": ids, "detail": "Identical rule text in multiple files (wastes tokens on every turn)."})
        # Near duplicates across files via vector index
        near_thr = 0.98 if self.embedder.active_backend.startswith("hash") else 0.93
        seen: set[frozenset[str]] = set()
        rows = self.store.q(
            """
            MATCH (r:Rule {project_id:$pid})
            CALL db.index.vector.queryNodes('kg_embedding', 4, r.embedding) YIELD node, score
            WITH r, node, score WHERE node:Rule AND node.id <> r.id AND node.source_path <> r.source_path AND score >= $thr
            RETURN r.id AS a, node.id AS b, score
            """, pid=pid, thr=near_thr)
        for row in rows:
            key = frozenset((row["a"], row["b"]))
            if key not in seen and row["a"] not in [i for ids in by_sha.values() if len(ids) > 1 for i in ids]:
                seen.add(key)
                findings.append({"type": "near_duplicate_rule", "rules": sorted(key), "similarity": round(row["score"], 3),
                                 "detail": "Very similar rules in different files; consolidate into one canonical rule."})
        total_rule_tokens = sum(r["t"] or 0 for r in rules)
        always_on = self.store.q("MATCH (r:Rule {project_id:$pid}) WHERE r.priority >= 8 RETURN sum(r.token_count) AS t", pid=pid)
        lessons = self.store.q("MATCH (l:Lesson {project_id:$pid}) RETURN l.status AS s, count(*) AS c", pid=pid)
        return {
            "skills": skills, "rule_count": len(rules), "total_rule_tokens": total_rule_tokens,
            "always_on_rule_tokens": (always_on[0]["t"] if always_on else 0) or 0,
            "lessons": {r["s"]: r["c"] for r in lessons}, "findings": findings,
        }

    def export_json(self, obj: Any) -> str:
        return json.dumps(obj, indent=2, default=str)
