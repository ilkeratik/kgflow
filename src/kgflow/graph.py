"""Neo4j 5 hybrid knowledge graph store.

Graph schema (all retrievable nodes carry the extra label :Knowledge and share
one vector index + one full-text index, which makes hybrid search a single query
per modality):

    (:Project)-[:CONTAINS]->(:SourceFile:CodeFile | :SourceFile:Document | :SourceFile:InstructionFile)
    (:CodeFile)-[:DEFINES]->(:Knowledge:Symbol)-[:MEMBER_OF]->(:Symbol)
    (:Symbol)-[:CALLS]->(:Symbol)          (:Symbol)-[:INHERITS]->(:Symbol)
    (:CodeFile)-[:IMPORTS]->(:CodeFile)
    (:Document)-[:HAS_SECTION]->(:Knowledge:DocSection)-[:SUBSECTION_OF]->(:DocSection)
    (:DocSection)-[:NEXT]->(:DocSection)
    (:DocSection|:Rule)-[:MENTIONS]->(:Symbol|:CodeFile)
    (:InstructionFile)-[:DECLARES]->(:Skill)-[:HAS_RULE]->(:Knowledge:Rule)
    (:InstructionFile)-[:DECLARES]->(:Knowledge:Rule)-[:GOVERNS]->(:CodeFile)
    (:Knowledge:Commit)-[:MODIFIED {added, removed}]->(:SourceFile)
    (:Knowledge:Lesson)-[:EVIDENCED_BY]->(:Knowledge|:SourceFile)
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any, Iterable

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from kgflow.config import KGFlowConfig

_SUBTOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')
_IDENT_RE = re.compile(r"^[A-Za-z_][\w.\-/]*$")


def search_terms(*texts: str) -> str:
    """Split identifiers (camelCase, snake_case, dotted, paths) into searchable subtokens."""
    out: set[str] = set()
    for text in texts:
        for raw in re.findall(r"[A-Za-z_][\w]*", text or ""):
            out.add(raw.lower())
            for part in raw.split("_"):
                for sub in _SUBTOKEN_RE.findall(part):
                    if len(sub) > 1:
                        out.add(sub.lower())
    return " ".join(sorted(out))


def lucene_query(text: str, max_terms: int = 24) -> str:
    terms = [t for t in search_terms(text).split() if len(t) > 2][:max_terms]
    return " OR ".join(_LUCENE_SPECIAL.sub(r"\\\1", t) for t in terms)


def mention_keys(codes: Iterable[str]) -> list[str]:
    keys: set[str] = set()
    for code in codes:
        c = code.strip().rstrip(";").removesuffix("()").strip()
        c = re.sub(r"\(.*\)$", "", c)
        if not c or len(c) < 3 or len(c) > 120 or " " in c or not _IDENT_RE.match(c):
            continue
        keys.add(c)
        if "." in c and "/" not in c:
            keys.add(c.split(".")[-1])
    return sorted(keys)


SCHEMA_STATEMENTS = [
    "CREATE CONSTRAINT kg_knowledge_id IF NOT EXISTS FOR (n:Knowledge) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT kg_sourcefile_id IF NOT EXISTS FOR (n:SourceFile) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT kg_skill_id IF NOT EXISTS FOR (n:Skill) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT kg_project_id IF NOT EXISTS FOR (n:Project) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX kg_symbol_name IF NOT EXISTS FOR (n:Symbol) ON (n.project_id, n.name)",
    "CREATE INDEX kg_symbol_qname IF NOT EXISTS FOR (n:Symbol) ON (n.project_id, n.qualified_name)",
    "CREATE INDEX kg_sourcefile_path IF NOT EXISTS FOR (n:SourceFile) ON (n.project_id, n.path)",
    "CREATE INDEX kg_knowledge_src IF NOT EXISTS FOR (n:Knowledge) ON (n.project_id, n.source_path)",
    "CREATE FULLTEXT INDEX kg_fulltext IF NOT EXISTS FOR (n:Knowledge) ON EACH [n.title, n.text, n.search_terms]",
]


class GraphStore:
    def __init__(self, config: KGFlowConfig) -> None:
        self.config = config
        self.pid = config.project_id
        self.driver: Driver = GraphDatabase.driver(
            config.neo4j_uri, auth=(config.neo4j_user, config.neo4j_password), notifications_min_severity="OFF"
        )
        self.db = config.neo4j_database

    # ------------------------------------------------------------- lifecycle
    def close(self) -> None:
        self.driver.close()

    def __enter__(self) -> GraphStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ping(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except (ServiceUnavailable, OSError, ValueError):
            return False

    def q(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(cypher, parameters_=params, database_=self.db)
        return [r.data() for r in records]

    def ensure_schema(self) -> None:
        for stmt in SCHEMA_STATEMENTS:
            self.q(stmt)
        dim = int(self.config.embedding_dim)
        self.q(
            "CREATE VECTOR INDEX kg_embedding IF NOT EXISTS FOR (n:Knowledge) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}"
        )
        self.q("CALL db.awaitIndexes(120)")
        self.q(
            "MERGE (p:Project {id:$pid}) SET p.name=$name, p.root=$root",
            pid=self.pid, name=self.config.project_name, root=str(self.config.project_root),
        )

    # ------------------------------------------------------------- file state
    def file_hashes(self) -> dict[str, str]:
        rows = self.q("MATCH (f:SourceFile {project_id:$pid}) RETURN f.path AS path, f.sha256 AS sha", pid=self.pid)
        return {r["path"]: r["sha"] for r in rows}

    def delete_source(self, path: str) -> None:
        self.q(
            "MATCH (n {project_id:$pid, source_path:$path}) WHERE n:Knowledge OR n:SourceFile OR n:Skill DETACH DELETE n",
            pid=self.pid, path=path,
        )

    def wipe_project(self) -> None:
        self.q("MATCH (n {project_id:$pid}) DETACH DELETE n", pid=self.pid)

    # ------------------------------------------------------------- batch writes
    def _unwind(self, cypher: str, rows: list[dict[str, Any]], batch: int = 300) -> None:
        for i in range(0, len(rows), batch):
            self.q(cypher, rows=rows[i : i + batch], pid=self.pid)

    def write_source_files(self, rows: list[dict[str, Any]]) -> None:
        """rows: {id, path, kind(CodeFile|Document|InstructionFile), sha256, ...props}"""
        for kind in ("CodeFile", "Document", "InstructionFile"):
            subset = [r for r in rows if r["kind"] == kind]
            if subset:
                self._unwind(
                    f"UNWIND $rows AS row MERGE (f:SourceFile:{kind} {{id: row.id}}) "
                    "SET f += row.props, f.project_id=$pid, f.path=row.path, f.source_path=row.path, f.sha256=row.sha256 "
                    "WITH f MATCH (p:Project {id:$pid}) MERGE (p)-[:CONTAINS]->(f)",
                    subset,
                )

    def write_knowledge(self, label: str, rows: list[dict[str, Any]]) -> None:
        """rows must contain id, props (primitive map incl. embedding), parent_id, parent_rel."""
        if not rows:
            return
        self._unwind(
            f"UNWIND $rows AS row MERGE (n:Knowledge:{label} {{id: row.id}}) SET n += row.props, n.project_id=$pid",
            rows,
        )
        by_rel: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in rows:
            if r.get("parent_id") and r.get("parent_rel"):
                by_rel.setdefault((r["parent_rel"], r.get("parent_dir", "out")), []).append(r)
        for (rel, direction), subset in by_rel.items():
            pattern = f"(p)-[:{rel}]->(n)" if direction == "out" else f"(n)-[:{rel}]->(p)"
            self._unwind(
                f"UNWIND $rows AS row MATCH (n:Knowledge {{id: row.id}}) MATCH (p {{id: row.parent_id}}) MERGE {pattern}",
                subset,
            )

    def write_skills(self, rows: list[dict[str, Any]]) -> None:
        self._unwind(
            "UNWIND $rows AS row MERGE (s:Skill {id: row.id}) SET s += row.props, s.project_id=$pid "
            "WITH s, row MATCH (f:SourceFile {id: row.file_id}) MERGE (f)-[:DECLARES]->(s)",
            rows,
        )

    def link_rules_to_skills(self, pairs: list[dict[str, str]]) -> None:
        self._unwind(
            "UNWIND $rows AS row MATCH (s:Skill {id: row.skill_id}) MATCH (r:Rule {id: row.rule_id}) MERGE (s)-[:HAS_RULE]->(r)",
            pairs,
        )

    def existing_commit_hashes(self) -> set[str]:
        rows = self.q("MATCH (c:Commit {project_id:$pid}) RETURN c.commit_hash AS h", pid=self.pid)
        return {r["h"] for r in rows}

    def write_commit_edges(self, rows: list[dict[str, Any]]) -> None:
        self._unwind(
            "UNWIND $rows AS row MATCH (c:Commit {id: row.commit_id}) "
            "MATCH (f:SourceFile {project_id:$pid, path: row.path}) "
            "MERGE (c)-[m:MODIFIED]->(f) SET m.added=row.added, m.removed=row.removed",
            rows,
        )

    # ------------------------------------------------------------- edge resolution
    def resolve_cross_edges(self) -> dict[str, int]:
        """Recompute derived edges for the whole project (idempotent, cheap Cypher)."""
        pid = self.pid
        self.q(
            "MATCH (a {project_id:$pid})-[r:CALLS|INHERITS|IMPORTS|MENTIONS|GOVERNS]->() DELETE r", pid=pid
        )
        self.q(
            """
            MATCH (s:Symbol {project_id:$pid}) WHERE size(coalesce(s.calls, [])) > 0
            UNWIND s.calls AS cname
            MATCH (t:Symbol {project_id:$pid, name:cname}) WHERE t <> s AND t.kind <> 'constant'
            WITH s, cname, collect(t) AS ts
            WITH s, CASE WHEN any(x IN ts WHERE x.file_path = s.file_path)
                         THEN [x IN ts WHERE x.file_path = s.file_path] ELSE ts END AS cands
            WHERE size(cands) <= 3
            UNWIND cands AS t MERGE (s)-[:CALLS]->(t)
            """,
            pid=pid,
        )
        self.q(
            """
            MATCH (s:Symbol {project_id:$pid}) WHERE size(coalesce(s.bases, [])) > 0
            UNWIND s.bases AS b
            WITH s, split(split(b, '[')[0], '.')[-1] AS bname
            MATCH (t:Symbol {project_id:$pid, name:bname}) WHERE t.kind IN ['class','interface'] AND t <> s
            MERGE (s)-[:INHERITS]->(t)
            """,
            pid=pid,
        )
        self.q(
            """
            MATCH (f:CodeFile {project_id:$pid}) WHERE size(coalesce(f.imports, [])) > 0
            UNWIND f.imports AS imp
            WITH f, replace(replace(replace(imp, '@/', ''), './', ''), '../', '') AS raw
            WITH f, CASE WHEN raw STARTS WITH '.' THEN substring(raw, 1) ELSE raw END AS m
            WITH f, replace(m, '/', '.') AS mod WHERE size(mod) > 1
            MATCH (g:CodeFile {project_id:$pid}) WHERE g <> f AND (g.module_name = mod OR g.module_name ENDS WITH '.' + mod)
            MERGE (f)-[:IMPORTS]->(g)
            """,
            pid=pid,
        )
        self.q(
            """
            MATCH (d:Knowledge {project_id:$pid}) WHERE (d:DocSection OR d:Rule OR d:Lesson) AND size(coalesce(d.mention_keys, [])) > 0
            UNWIND d.mention_keys AS k
            CALL (d, k) {
              MATCH (s:Symbol {project_id:$pid}) WHERE s.name = k OR s.qualified_name = k
              WITH collect(s) AS ss WHERE size(ss) <= 3
              UNWIND ss AS s MERGE (d)-[:MENTIONS]->(s)
            }
            CALL (d, k) {
              MATCH (f:SourceFile {project_id:$pid}) WHERE f.path = k OR (k CONTAINS '/' AND f.path ENDS WITH k)
              MERGE (d)-[:MENTIONS]->(f)
            }
            """,
            pid=pid,
        )
        # Scoped rules govern matching code files (evaluated in Python for glob semantics).
        rules = self.q("MATCH (r:Rule {project_id:$pid}) WHERE r.scope_glob <> '*' RETURN r.id AS id, r.scope_glob AS g", pid=pid)
        if rules:
            files = [r["path"] for r in self.q("MATCH (f:CodeFile {project_id:$pid}) RETURN f.path AS path", pid=pid)]
            pairs = []
            for r in rules:
                globs = [g.strip() for g in str(r["g"]).split(",") if g.strip()]
                for fp in files:
                    if any(fnmatch.fnmatch(fp, g) or fp.startswith(g.rstrip("*").rstrip("/") + "/") for g in globs):
                        pairs.append({"rid": r["id"], "path": fp})
            self._unwind(
                "UNWIND $rows AS row MATCH (r:Rule {id: row.rid}) MATCH (f:CodeFile {project_id:$pid, path: row.path}) MERGE (r)-[:GOVERNS]->(f)",
                pairs,
            )
        counts = self.q(
            "MATCH ({project_id:$pid})-[r]->() RETURN type(r) AS t, count(*) AS c", pid=pid
        )
        return {r["t"]: r["c"] for r in counts}

    # ------------------------------------------------------------- retrieval primitives
    def vector_search(self, vec: list[float], k: int = 20, labels: list[str] | None = None) -> list[dict[str, Any]]:
        return self.q(
            """
            CALL db.index.vector.queryNodes('kg_embedding', $kk, $vec) YIELD node, score
            WHERE node.project_id = $pid AND ($labels IS NULL OR any(l IN labels(node) WHERE l IN $labels))
            RETURN node.id AS id, score ORDER BY score DESC LIMIT $k
            """,
            kk=k * 6, vec=vec, pid=self.pid, labels=labels, k=k,
        )

    def fulltext_search(self, text: str, k: int = 20, labels: list[str] | None = None) -> list[dict[str, Any]]:
        lq = lucene_query(text)
        if not lq:
            return []
        return self.q(
            """
            CALL db.index.fulltext.queryNodes('kg_fulltext', $lq, {limit: $kk}) YIELD node, score
            WHERE node.project_id = $pid AND ($labels IS NULL OR any(l IN labels(node) WHERE l IN $labels))
            RETURN node.id AS id, score ORDER BY score DESC LIMIT $k
            """,
            lq=lq, kk=k * 6, pid=self.pid, labels=labels, k=k,
        )

    def exact_symbols(self, names: list[str]) -> list[dict[str, Any]]:
        if not names:
            return []
        return self.q(
            """
            MATCH (s:Symbol {project_id:$pid}) WHERE s.name IN $names OR s.qualified_name IN $names
            RETURN s.id AS id, s.name AS name
            """,
            pid=self.pid, names=names,
        )

    def nodes_by_ids(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ids:
            return {}
        rows = self.q(
            """
            MATCH (n) WHERE n.id IN $ids AND (n:Knowledge OR n:SourceFile OR n:Skill)
            RETURN n.id AS id, labels(n) AS labels, n {.*, embedding: null} AS props
            """,
            ids=ids,
        )
        return {r["id"]: {"labels": r["labels"], **r["props"]} for r in rows}

    def neighbors(self, ids: list[str], hops: int = 2, limit: int = 60) -> list[dict[str, Any]]:
        """Weighted graph expansion over semantic code/doc edges."""
        if not ids:
            return []
        return self.q(
            f"""
            MATCH (seed:Knowledge) WHERE seed.id IN $ids
            MATCH path = (seed)-[:CALLS|INHERITS|MEMBER_OF|MENTIONS|HAS_RULE|SUBSECTION_OF*1..{int(hops)}]-(nb:Knowledge)
            WHERE nb.project_id = $pid AND NOT nb.id IN $ids
            WITH nb, seed, min(length(path)) AS dist,
                 [r IN relationships(head(collect(path))) | type(r)] AS rels
            RETURN nb.id AS id, seed.id AS seed, dist, rels
            ORDER BY dist ASC LIMIT $limit
            """,
            ids=ids, pid=self.pid, limit=limit,
        )

    def subgraph_edges(self, ids: list[str], hops: int = 2, limit: int = 400, frontier_cap: int = 40) -> list[dict[str, Any]]:
        """Return typed edges around seed nodes via bounded iterative BFS (avoids quadratic Neo4j *1..2 expansion)."""
        if not ids:
            return []
        cypher = """
            MATCH (a:Knowledge) WHERE a.id IN $ids
            MATCH (a)-[r:CALLS|INHERITS|MEMBER_OF|MENTIONS|HAS_RULE|SUBSECTION_OF|EVIDENCED_BY]-(b:Knowledge)
            WHERE b.project_id = $pid AND a <> b
            RETURN DISTINCT startNode(r).id AS src, endNode(r).id AS dst, type(r) AS rel
            LIMIT $limit
        """
        seen: dict[tuple[str, str, str], dict[str, Any]] = {}
        visited: set[str] = set(ids)
        frontier: list[str] = list(ids)
        for _ in range(max(1, int(hops))):
            if not frontier or len(seen) >= limit:
                break
            remaining = limit - len(seen)
            rows = self.q(cypher, ids=frontier[:frontier_cap], pid=self.pid, limit=remaining)
            next_frontier: list[str] = []
            for row in rows:
                key = (row["src"], row["dst"], row["rel"])
                if key not in seen:
                    seen[key] = row
                for nid in (row["src"], row["dst"]):
                    if nid not in visited:
                        visited.add(nid)
                        next_frontier.append(nid)
            frontier = next_frontier
        return list(seen.values())

    def blast_radius(self, symbol_ids: list[str], limit: int = 20) -> list[dict[str, Any]]:
        if not symbol_ids:
            return []
        return self.q(
            """
            MATCH (t:Symbol) WHERE t.id IN $ids
            MATCH (dep:Symbol)-[r:CALLS|INHERITS*1..2]->(t)
            WHERE NOT dep.id IN $ids
            WITH dep, t, [x IN r | type(x)] AS rels
            RETURN DISTINCT dep.id AS id, dep.qualified_name AS qname, dep.file_path AS file,
                   dep.start_line AS sl, dep.end_line AS el,
                   reduce(s = '', x IN rels | s + CASE WHEN s = '' THEN '' ELSE '>' END + x) + ' -> ' + t.qualified_name AS relation
            LIMIT $limit
            """,
            ids=symbol_ids, limit=limit,
        )

    def files_for_nodes(self, ids: list[str]) -> dict[str, int]:
        rows = self.q(
            """
            MATCH (n:Knowledge) WHERE n.id IN $ids AND n.source_path IS NOT NULL
            MATCH (f:SourceFile {project_id:$pid, path: n.source_path})
            RETURN DISTINCT f.path AS path, coalesce(f.token_count, 0) AS tokens
            """,
            ids=ids, pid=self.pid,
        )
        return {r["path"]: r["tokens"] for r in rows}

    def priority_rules(self, min_priority: int = 8) -> list[str]:
        rows = self.q(
            "MATCH (r:Rule {project_id:$pid}) WHERE r.priority >= $mp RETURN r.id AS id ORDER BY r.priority DESC",
            pid=self.pid, mp=min_priority,
        )
        return [r["id"] for r in rows]

    def rules_governing(self, file_paths: list[str]) -> list[str]:
        if not file_paths:
            return []
        rows = self.q(
            "MATCH (r:Rule)-[:GOVERNS]->(f:CodeFile {project_id:$pid}) WHERE f.path IN $paths RETURN DISTINCT r.id AS id",
            pid=self.pid, paths=file_paths,
        )
        return [r["id"] for r in rows]

    def stats(self) -> dict[str, Any]:
        labels = self.q(
            """
            MATCH (n {project_id:$pid})
            UNWIND [l IN labels(n) WHERE NOT l IN ['Knowledge','SourceFile']] AS l
            RETURN l AS label, count(*) AS c ORDER BY c DESC
            """,
            pid=self.pid,
        )
        rels = self.q("MATCH ({project_id:$pid})-[r]->() RETURN type(r) AS t, count(*) AS c ORDER BY c DESC", pid=self.pid)
        return {
            "project_id": self.pid,
            "nodes": {r["label"]: r["c"] for r in labels},
            "relationships": {r["t"]: r["c"] for r in rels},
        }
