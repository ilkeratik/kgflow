"""Hybrid GraphRAG retriever + token-budgeted context packer.

Pipeline per task:
  1. Three retrieval channels over the same :Knowledge nodes
       a. dense vector   (local FastEmbed / pluggable)       -> semantic recall
       b. BM25 full-text (identifier-subtoken aware)          -> lexical precision
       c. exact symbol   (identifiers parsed from the task)   -> zero-miss for named code
  2. Reciprocal Rank Fusion (k=60) with per-type priors.
  3. Graph expansion (1-2 hops over CALLS/INHERITS/MEMBER_OF/MENTIONS/...) with
     distance decay -> neighbours become cheap *skeletons* (signatures / headings).
  4. Rule activation: high-priority rules + rules GOVERNING touched files +
     semantically relevant rules/skills + verified Lessons.
  5. Greedy utility-per-token knapsack packing with full -> skeleton
     degradation, containment de-duplication, and per-item provenance tags.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from kgflow.config import KGFlowConfig
from kgflow.embedder import Embedder
from kgflow.graph import GraphStore
from kgflow.models import BlastRadiusItem, ContextPack, PackedItem, estimate_tokens, sha256_text, short_ref


def _ref_map_path(cfg: KGFlowConfig):
    cfg.ensure_dirs()
    return cfg.cache_dir / "refs.json"


def save_ref_map(cfg: KGFlowConfig, node_ids: list[str]) -> None:
    if not node_ids:
        return
    p = _ref_map_path(cfg)
    mapping: dict[str, str] = {}
    if p.is_file():
        try:
            mapping = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            mapping = {}
    for nid in node_ids:
        mapping[short_ref(nid)] = nid
    p.write_text(json.dumps(mapping), encoding="utf-8")


def load_ref_map(cfg: KGFlowConfig) -> dict[str, str]:
    p = _ref_map_path(cfg)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}

RRF_K = 60
TYPE_PRIOR = {"Symbol": 1.0, "DocSection": 0.9, "Rule": 0.85, "Lesson": 1.05, "Commit": 0.55}
EDGE_WEIGHTS: dict[str, float] = {
    "INHERITS": 1.3,
    "CALLS": 1.2,
    "EVIDENCED_BY": 1.2,
    "GOVERNS": 1.1,
    "MENTIONS": 1.0,
    "HAS_RULE": 0.9,
    "MEMBER_OF": 0.8,
    "SUBSECTION_OF": 0.7,
}
_IDENT_RE = re.compile(r"`([^`]+)`|\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+|[a-z]+_[a-z_0-9]+|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*)\b")


def personalized_pagerank(
    seed_scores: dict[str, float],
    edges: list[dict[str, Any]],
    alpha: float = 0.35,
    iterations: int = 12,
) -> tuple[dict[str, float], dict[str, list[str]]]:
    """Damped, edge-type-weighted Personalized PageRank (HippoRAG 2 / Aider RepoMap).

    Returns (node_scores, node_relations) where scores reflect multi-hop relevance
    normalized by node degree so star/hub nodes don't flood context.
    """
    if not seed_scores or not edges:
        return {}, {}
    total_seed = sum(max(0.0, s) for s in seed_scores.values())
    if total_seed <= 0:
        return {}, {}

    # Build undirected weighted adjacency (reverse traversal slightly damped)
    adj: dict[str, list[tuple[str, float, str]]] = {}
    rels_seen: dict[str, set[str]] = {}
    all_nodes: set[str] = set(seed_scores)
    for e in edges:
        src, dst, rel = e["src"], e["dst"], e.get("rel", "")
        if not src or not dst or src == dst:
            continue
        w = EDGE_WEIGHTS.get(rel, 0.75)
        adj.setdefault(src, []).append((dst, w, rel))
        adj.setdefault(dst, []).append((src, w * 0.8, rel))
        all_nodes.add(src)
        all_nodes.add(dst)
        rels_seen.setdefault(dst, set()).add(rel)
        rels_seen.setdefault(src, set()).add(rel)

    out_weight = {u: sum(w for _, w, _ in nbrs) for u, nbrs in adj.items()}
    teleport = {u: max(0.0, seed_scores.get(u, 0.0)) / total_seed for u in all_nodes}
    rank = dict(teleport)

    for _ in range(iterations):
        nxt = {u: alpha * teleport[u] for u in all_nodes}
        dangling_mass = 0.0
        for u, r_u in rank.items():
            denom = out_weight.get(u, 0.0)
            if denom <= 0:
                dangling_mass += r_u
                continue
            share = (1.0 - alpha) * r_u / denom
            for v, w, _ in adj[u]:
                nxt[v] += share * w
        if dangling_mass > 0:
            redist = (1.0 - alpha) * dangling_mass
            for u in all_nodes:
                nxt[u] += redist * teleport[u]
        rank = nxt

    top = max(rank.values()) or 1.0
    normalized = {u: round(v / top, 4) for u, v in rank.items() if u not in seed_scores and v > 0}
    relations = {u: sorted(rs) for u, rs in rels_seen.items()}
    return normalized, relations


def extract_identifiers(text: str) -> list[str]:
    out: set[str] = set()
    for m in _IDENT_RE.finditer(text):
        tok = (m.group(1) or m.group(2) or "").strip().removesuffix("()")
        if tok and len(tok) >= 3 and " " not in tok:
            out.add(tok)
            if "." in tok:
                out.add(tok.split(".")[-1])
    return sorted(out)


def node_type(labels: list[str]) -> str:
    for l in ("Symbol", "DocSection", "Rule", "Lesson", "Commit"):
        if l in labels:
            return l
    return labels[0] if labels else "Node"


def provenance_tag(n: dict[str, Any]) -> str:
    return f"ref: {short_ref(n['id'])}"


def render(n: dict[str, Any], mode: str) -> tuple[str, str, str]:
    """Return (title, content, span) for a node in full or skeleton mode."""
    t = node_type(n["labels"])
    if t == "Symbol":
        span = f"L{n.get('start_line')}-L{n.get('end_line')}"
        title = f"{n.get('qualified_name')} ({n.get('file_path')}:{span})"
        if mode == "full":
            lang = n.get("file_path", "").rsplit(".", 1)[-1]
            body = f"```{lang}\n# {n.get('file_path')}:{span}\n{n.get('content', '')}\n```"
        else:
            doc = (n.get("docstring") or "").strip().splitlines()
            doc1 = f" — {doc[0][:110]}" if doc else ""
            body = f"{n.get('signature')} [{n.get('file_path')}:{span}]{doc1}"
        return title, body, span
    if t == "DocSection":
        title = n.get("title") or n.get("heading", "")
        if mode == "full":
            return title, n.get("content", ""), f"#{n.get('anchor')}"
        first = " ".join((n.get("content") or "").split("\n\n")[1:2])[:220]
        return title, f"{n.get('doc_path')} § {n.get('heading')}: {first}", f"#{n.get('anchor')}"
    if t == "Rule":
        return n.get("title", ""), n.get("content", "") if mode == "full" else (n.get("content", "")[:240] + " …"), ""
    if t == "Lesson":
        anti = f"\n- Anti-pattern: {n['anti_pattern']}" if n.get("anti_pattern") else ""
        return "Verified Lesson", f"- Insight: {n.get('insight')}{anti}\n- Evidence: {', '.join(n.get('evidence_refs') or [])}", ""
    if t == "Commit":
        files = ", ".join((n.get("files") or [])[:8])
        body = f"{n.get('subject')}\n{(n.get('body') or '')[:600]}\nfiles: {files}" if mode == "full" else f"{n.get('subject')} (files: {files})"
        return n.get("title", ""), body, ""
    return n.get("title", n["id"]), n.get("content", ""), ""


@dataclass
class Retriever:
    cfg: KGFlowConfig
    store: GraphStore
    embedder: Embedder

    # ---------------------------------------------------------------- search
    def hybrid_search(
        self,
        query: str,
        k: int = 20,
        labels: list[str] | None = None,
        query_vec: list[float] | None = None,
    ) -> list[tuple[str, float, dict[str, float]]]:
        vec = query_vec if query_vec is not None else self.embedder.embed_query(query)
        channels: dict[str, list[dict[str, Any]]] = {
            "vector": self.store.vector_search(vec, k=k * 2, labels=labels),
            "bm25": self.store.fulltext_search(query, k=k * 2, labels=labels),
        }
        idents = extract_identifiers(query)
        if idents and (labels is None or "Symbol" in labels):
            channels["exact"] = self.store.exact_symbols(idents)

        fused: dict[str, float] = {}
        detail: dict[str, dict[str, float]] = {}
        weights = {"vector": 1.0, "bm25": 0.9, "exact": 1.6}
        for ch, rows in channels.items():
            for rank, row in enumerate(rows):
                fused[row["id"]] = fused.get(row["id"], 0.0) + weights[ch] / (RRF_K + rank + 1)
                detail.setdefault(row["id"], {})[ch] = round(float(row.get("score", 1.0)), 4)
        if not fused:
            return []
        nodes = self.store.nodes_by_ids(list(fused))
        scored = []
        for nid, s in fused.items():
            n = nodes.get(nid)
            if not n:
                continue
            prior = TYPE_PRIOR.get(node_type(n["labels"]), 0.8)
            scored.append((nid, s * prior, detail[nid]))
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[0][1]
        return [(nid, round(s / top, 4), d) for nid, s, d in scored[:k]]

    def _detect_stale(self, nodes: dict[str, dict[str, Any]], ids: list[str]) -> list[str]:
        """Deterministic freshness check against live files (no LLM guessing)."""
        stale: list[str] = []
        root = self.cfg.project_root
        for nid in ids:
            n = nodes.get(nid)
            if not n:
                continue
            labels = n.get("labels", [])
            if "Symbol" in labels and n.get("file_path") and n.get("sha256"):
                fp = root / n["file_path"]
                if not fp.is_file():
                    stale.append(nid)
                else:
                    lines = fp.read_text(encoding="utf-8", errors="replace").splitlines()
                    seg = "\n".join(lines[n["start_line"] - 1 : n["end_line"]])
                    if sha256_text(seg) != n["sha256"]:
                        stale.append(nid)
            elif "DocSection" in labels and n.get("doc_path") and n.get("doc_sha256"):
                fp = root / n["doc_path"]
                if (not fp.is_file()) or sha256_text(fp.read_bytes().decode("utf-8", "replace")) != n["doc_sha256"]:
                    stale.append(nid)
        return stale

    # ---------------------------------------------------------------- context pack
    def build_context(
        self,
        task: str,
        token_budget: int | None = None,
        focus_paths: list[str] | None = None,
        k: int = 24,
        hops: int = 2,
        *,
        bookmark_key: str | None = None,
        fail_loud: bool = False,
    ) -> ContextPack:
        from kgflow.state import StateLedger

        budget = int(token_budget or self.cfg.default_token_budget)
        ledger = StateLedger(self.cfg)
        watermark_sha = ledger.current_git_head()
        merged_focus = list(focus_paths or [])
        if bookmark_key:
            delta = ledger.git_delta_since(bookmark_key)
            if delta.get("head_sha"):
                watermark_sha = delta["head_sha"]
            for rel_p in delta.get("changed_files", []):
                if rel_p not in merged_focus:
                    merged_focus.append(rel_p)

        if hasattr(self.store, "ping") and not self.store.ping():
            msg = f"neo4j:unreachable ({self.cfg.neo4j_uri})"
            if fail_loud:
                raise RuntimeError(f"FAIL_LOUD: Knowledge graph source is unreachable: {msg}")
            return ContextPack(
                task=task,
                project_id=self.cfg.project_id,
                token_budget=budget,
                tokens_used=0,
                raw_equivalent_tokens=1,
                compression_ratio=1.0,
                watermark_sha=watermark_sha,
                degraded_sources=[msg],
            )

        if bookmark_key:
            ledger.stage_bookmark(
                bookmark_key,
                cursor=watermark_sha or sha256_text(task)[:12],
                commit_sha=watermark_sha,
            )

        query_vec = self.embedder.embed_query(task)
        hits = self.hybrid_search(task, k=k, query_vec=query_vec)
        seed_scores = {nid: s for nid, s, _ in hits}

        # Focus paths: boost symbols/sections living in those files
        if merged_focus:
            rows = self.store.q(
                "MATCH (n:Knowledge {project_id:$pid}) WHERE n.source_path IN $paths AND (n:Symbol OR n:DocSection) "
                "RETURN n.id AS id LIMIT 60", pid=self.cfg.project_id, paths=merged_focus)
            for r in rows:
                seed_scores[r["id"]] = max(seed_scores.get(r["id"], 0.0), 0.0) + 0.35

        content_seeds = [nid for nid in seed_scores][:12]
        edges = self.store.subgraph_edges(content_seeds, hops=hops, limit=400)
        neighbor_scores, neighbor_rel = personalized_pagerank(seed_scores, edges)
        if not neighbor_scores:
            # Fallback to direct hop decay if subgraph has no typed internal edges
            for r in self.store.neighbors(content_seeds, hops=hops, limit=80):
                base = seed_scores.get(r["seed"], 0.3)
                score = base * (0.55 ** r["dist"])
                if score > neighbor_scores.get(r["id"], 0):
                    neighbor_scores[r["id"]] = score
                    neighbor_rel[r["id"]] = r["rels"]

        all_ids = list(set(seed_scores) | set(neighbor_scores))
        nodes = self.store.nodes_by_ids(all_ids)

        def is_meta(nid: str) -> bool:
            n = nodes.get(nid, {})
            return "Rule" in n.get("labels", []) and (n.get("priority") or 0) <= 1

        for nid in [x for x in seed_scores if is_meta(x)]:
            seed_scores.pop(nid)
        for nid in [x for x in neighbor_scores if is_meta(x)]:
            neighbor_scores.pop(nid)

        # Rule activation: relevance-ranked (task-specific rule search) + always-on + governing + lessons
        touched_files = sorted({n.get("source_path") for nid, n in nodes.items() if nid in seed_scores and n.get("source_path")})
        rule_rel: dict[str, float] = {nid: s for nid, s, _ in self.hybrid_search(task, k=12, labels=["Rule"], query_vec=query_vec)}
        for nid in self.store.rules_governing(touched_files):
            rule_rel[nid] = max(rule_rel.get(nid, 0.0), 0.6)
        for nid in self.store.priority_rules(8):
            rule_rel.setdefault(nid, 0.05)
        for nid, s, _ in self.hybrid_search(task, k=6, labels=["Lesson"], query_vec=query_vec):
            if s > 0.3:
                rule_rel[nid] = s + 0.5  # verified lessons outrank generic rules
        for nid in list(seed_scores):
            if "Rule" in nodes.get(nid, {}).get("labels", []):
                rule_rel[nid] = max(rule_rel.get(nid, 0.0), seed_scores[nid])
        missing = [r for r in rule_rel if r not in nodes]
        nodes.update(self.store.nodes_by_ids(missing))
        rule_ids = {r for r in rule_rel if r in nodes and not is_meta(r)}

        # Raw-equivalent baseline: what naive "open every touched file" would cost
        raw_files = self.store.files_for_nodes(all_ids + list(rule_ids))
        raw_equiv = sum(raw_files.values()) or 1

        used = 0
        pack = ContextPack(task=task, project_id=self.cfg.project_id, token_budget=budget, tokens_used=0,
                           raw_equivalent_tokens=raw_equiv, compression_ratio=1.0, watermark_sha=watermark_sha)

        def make_item(nid: str, mode: str, score: float) -> PackedItem:
            n = nodes[nid]
            title, content, span = render(n, mode)
            return PackedItem(
                node_id=nid, node_type=node_type(n["labels"]), representation=mode,  # type: ignore[arg-type]
                path=n.get("source_path") or n.get("file_path") or n.get("doc_path") or "", span=span,
                sha256=n.get("sha256", ""), score=round(score, 4), token_cost=estimate_tokens(content) + 12,
                title=title, content=content, provenance_tag=provenance_tag(n), relations=neighbor_rel.get(nid, []),
            )

        # 1) Rules first (capped at 30% budget), ranked by task relevance then priority, de-duplicated by sha
        rule_budget = int(budget * 0.30)
        seen_sha: set[str] = set()
        ranked_rules = sorted(rule_ids, key=lambda r: -(rule_rel.get(r, 0.0) + 0.02 * (nodes[r].get("priority") or 5)))
        for rid in ranked_rules:
            sha = nodes[rid].get("sha256") or rid
            if sha in seen_sha:
                continue
            item = make_item(rid, "full", rule_rel.get(rid, 0.0))
            if used + item.token_cost > rule_budget:
                item = make_item(rid, "skeleton", item.score)
                if used + item.token_cost > rule_budget:
                    continue
            seen_sha.add(sha)
            pack.active_rules.append(item)
            used += item.token_cost

        # 2) Primary content: utility-per-token greedy with full->skeleton degradation
        primary = sorted(
            ((nid, s) for nid, s in seed_scores.items() if nid in nodes and nid not in rule_ids),
            key=lambda x: x[1], reverse=True,
        )
        included_full_symbols: set[str] = set()
        skeleton_reserve = int(budget * 0.12)
        for nid, s in primary:
            n = nodes[nid]
            parent = n.get("parent_symbol_id")
            if parent and parent in included_full_symbols:
                continue  # already contained in its parent's full body
            full = make_item(nid, "full", s)
            is_class = full.node_type == "Symbol" and n.get("kind") in ("class", "interface")
            # A full class subsumes members already packed -> refund their tokens first
            refund = 0
            if is_class:
                members = [i for i in pack.primary_context + pack.dependency_skeletons
                           if nodes.get(i.node_id, {}).get("parent_symbol_id") == nid]
                refund = sum(i.token_cost for i in members)
            remaining = budget - skeleton_reserve - used + refund
            if full.token_cost <= remaining and (s >= 0.35 or full.token_cost < 400):
                if is_class and refund:
                    member_ids = {i.node_id for i in members}
                    pack.primary_context = [i for i in pack.primary_context if i.node_id not in member_ids]
                    pack.dependency_skeletons = [i for i in pack.dependency_skeletons if i.node_id not in member_ids]
                    used -= refund
                pack.primary_context.append(full)
                used += full.token_cost
                if is_class:
                    included_full_symbols.add(nid)
            else:
                skel = make_item(nid, "skeleton", s)
                if skel.token_cost <= budget - used:
                    pack.dependency_skeletons.append(skel)
                    used += skel.token_cost

        # 3) Graph neighbours as skeletons
        for nid, s in sorted(neighbor_scores.items(), key=lambda x: x[1], reverse=True):
            if nid not in nodes or nid in rule_ids or nid in seed_scores:
                continue
            if nodes[nid].get("parent_symbol_id") in included_full_symbols:
                continue
            skel = make_item(nid, "skeleton", s)
            if used + skel.token_cost > budget:
                continue
            pack.dependency_skeletons.append(skel)
            used += skel.token_cost

        # 4) Blast radius for primary symbols (metadata only, cheap)
        prim_syms = [i.node_id for i in pack.primary_context if i.node_type == "Symbol"][:8]
        for r in self.store.blast_radius(prim_syms, limit=15):
            pack.blast_radius.append(BlastRadiusItem(symbol_id=r["id"], qualified_name=r["qname"], file_path=r["file"],
                                                     span=f"L{r['sl']}-L{r['el']}", relation=r["relation"]))
            used += 14

        packed_ids = [i.node_id for i in pack.primary_context] + [i.node_id for i in pack.dependency_skeletons]
        all_emitted_ids = (
            [i.node_id for i in pack.active_rules]
            + packed_ids
            + [b.symbol_id for b in pack.blast_radius]
        )
        save_ref_map(self.cfg, all_emitted_ids)
        pack.stale_nodes = self._detect_stale(nodes, packed_ids)
        pack.tokens_used = used
        pack.compression_ratio = round(raw_equiv / max(used, 1), 2)
        return pack

    # ---------------------------------------------------------------- symbol lookup
    def symbol_detail(self, name: str) -> dict[str, Any]:
        rows = self.store.q(
            """
            MATCH (s:Symbol {project_id:$pid}) WHERE s.name = $n OR s.qualified_name = $n OR s.qualified_name ENDS WITH '.' + $n
            OPTIONAL MATCH (s)-[:CALLS]->(callee:Symbol)
            OPTIONAL MATCH (caller:Symbol)-[:CALLS]->(s)
            OPTIONAL MATCH (doc:DocSection)-[:MENTIONS]->(s)
            OPTIONAL MATCH (rule:Rule)-[:MENTIONS]->(s)
            RETURN s {.id, .qualified_name, .kind, .file_path, .start_line, .end_line, .signature, .docstring, .content, .sha256} AS symbol,
                   collect(DISTINCT callee.qualified_name)[..20] AS calls,
                   collect(DISTINCT caller.qualified_name)[..20] AS called_by,
                   collect(DISTINCT doc.id)[..10] AS documented_in,
                   collect(DISTINCT rule.id)[..10] AS governed_by
            LIMIT 5
            """,
            pid=self.cfg.project_id, n=name,
        )
        return {"matches": rows, "found": bool(rows)}
