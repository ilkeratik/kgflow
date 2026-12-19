"""Unit tests that need no Neo4j: parsers, packing helpers, verifier utilities."""

from pathlib import Path

from kgflow.embedder import _deterministic_hash_embed, cosine_similarity
from kgflow.graph import lucene_query, mention_keys, search_terms
from kgflow.ingest.code_ast import parse_generic, parse_python
from kgflow.ingest.pandoc_docs import ingest_document, pandoc_available
from kgflow.ingest.rules_skills import ingest_instruction_file
from kgflow.retriever import extract_identifiers
from kgflow.verifier import _count_args, _param_range

PY = '''
import os
from .b import helper

LIMIT = 3

class Base:
    pass

class Foo(Base):
    """Doc."""
    def run(self, x: int, y: int = 2) -> int:
        return helper(x) + self.other()

    def other(self):
        return 1
'''


def test_parse_python_symbols_calls_bases():
    syms, imports = parse_python("p", "src/pkg/a.py", PY)
    names = {s.qualified_name: s for s in syms}
    assert "pkg.a.Foo.run" in names and "pkg.a.LIMIT" in names
    assert names["pkg.a.Foo"].bases == ["Base"]
    assert set(names["pkg.a.Foo.run"].calls) >= {"helper", "other"}
    assert names["pkg.a.Foo.run"].parent_symbol_id == names["pkg.a.Foo"].id
    assert ".b" in imports and "os" in imports


def test_parse_typescript():
    src = 'import { f } from "./format";\nexport class Cart {\n  add(x: number): void {\n    f(x);\n  }\n}\nexport function g(a: number): number {\n  return a;\n}\n'
    syms, imports = parse_generic("p", "web/cart.ts", src, "typescript")
    q = {s.qualified_name: s for s in syms}
    assert "web.cart.Cart" in q and "web.cart.Cart.add" in q and "web.cart.g" in q
    assert q["web.cart.Cart"].end_line == 6
    assert "./format" in imports


def test_pandoc_sections(tmp_path: Path):
    if not pandoc_available():
        return
    (tmp_path / "d.md").write_text("# Title\n\nIntro `alpha_beta`.\n\n## Sub\n\nSee [x](src/a.py).\n")
    doc = ingest_document("p", tmp_path, tmp_path / "d.md")
    assert doc and doc.title == "Title"
    sub = [s for s in doc.sections if s.heading == "Sub"][0]
    assert sub.parent_section_id is not None and "src/a.py" in sub.links
    assert "alpha_beta" in doc.sections[0].inline_codes


def test_rules_skill_parse(tmp_path: Path):
    p = tmp_path / ".kilo/skills/demo"
    p.mkdir(parents=True)
    (p / "SKILL.md").write_text("---\nname: demo\ndescription: Use when testing.\n---\n# Demo\n\nNEVER use `eval`. ALWAYS test.\n")
    skill, rules = ingest_instruction_file("p", tmp_path, p / "SKILL.md")
    assert skill and skill.name == "demo" and skill.platform == "kilocode"
    assert rules and rules[0].rule_type == "skill_instruction"


def test_helpers():
    assert "compute" in search_terms("computeTotal") and "total" in search_terms("compute_total")
    assert "compute" in lucene_query("how does compute_total work")
    assert "compute_total" in mention_keys(["compute_total()", "a b"])
    assert "compute_total" in extract_identifiers("change `compute_total` in OrderService.checkout")
    assert _param_range("def f(self, a, b=1)") == (1, 2)
    assert _count_args("a, (b, c), d") == 3
    a, b = _deterministic_hash_embed("compute order total"), _deterministic_hash_embed("compute total of order")
    assert cosine_similarity(a, b) > cosine_similarity(a, _deterministic_hash_embed("render navbar css"))


def test_governance_files_and_epistemic_patterns(tmp_path: Path):
    from kgflow.ingest.rules_skills import discover_instruction_files
    from kgflow.verifier import DEBUG_TAG_RE, EPISTEMIC_EXEMPT_RE, OBSERVED_RE

    (tmp_path / "CONSTRAINTS.md").write_text("# Hard Constraints\n\nNEVER use `@ts-ignore`.\n")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs/GLOSSARY.md").write_text("# Glossary\n\n- **Seam**: public test boundary.\n")
    (tmp_path / "PLAN.md").write_text("# Plan\n\n### Slice 1\n- Owned Files: `src/a.py`\n")

    found = {p.relative_to(tmp_path).as_posix() for p in discover_instruction_files(tmp_path, frozenset())}
    assert {"CONSTRAINTS.md", "docs/GLOSSARY.md", "PLAN.md"} <= found

    _, c_rules = ingest_instruction_file("p", tmp_path, tmp_path / "CONSTRAINTS.md")
    assert c_rules and c_rules[0].priority == 10 and c_rules[0].rule_type == "constraint"
    _, g_rules = ingest_instruction_file("p", tmp_path, tmp_path / "docs/GLOSSARY.md")
    assert g_rules and g_rules[0].priority == 8

    assert DEBUG_TAG_RE.findall("console.log('[DEBUG-a4f2] x')") == ["[DEBUG-a4f2]"]
    assert OBSERVED_RE.findall("[OBSERVED src/auth/token.ts:84] expiresAt") == [("src/auth/token.ts", "84")]
    assert EPISTEMIC_EXEMPT_RE.search("[UNKNOWN — searched src/billing/**] retry clock")


def test_personalized_pagerank_and_freshness_pack():
    from kgflow.models import ContextPack
    from kgflow.retriever import personalized_pagerank

    # Seed A calls direct target B (CALLS) and inherits from C (INHERITS); B calls leaf D.
    # Also attach a noisy hub H connected to unrelated leaves to verify degree normalization.
    edges = [
        {"src": "A", "dst": "B", "rel": "CALLS"},
        {"src": "A", "dst": "C", "rel": "INHERITS"},
        {"src": "B", "dst": "D", "rel": "CALLS"},
        {"src": "A", "dst": "H", "rel": "MENTIONS"},
    ] + [{"src": "H", "dst": f"noise_{i}", "rel": "MENTIONS"} for i in range(10)]

    scores, rels = personalized_pagerank({"A": 1.0}, edges, alpha=0.35, iterations=15)
    # Seeds are excluded from neighbor expansion; 1-hop INHERITS/CALLS outrank noisy hub leaf
    assert "A" not in scores
    assert scores["C"] > scores["noise_0"]
    assert scores["B"] > scores["D"] > 0
    assert "INHERITS" in rels["C"] and "CALLS" in rels["B"]

    pack = ContextPack(
        task="refactor pricing",
        project_id="p",
        token_budget=1000,
        tokens_used=200,
        raw_equivalent_tokens=1000,
        compression_ratio=5.0,
        stale_nodes=["sym:p:src/a.py::foo"],
    )
    md = pack.to_prompt_markdown()
    assert "rrf+ppr" in md
    assert "STALE (1 modified since ingest" in md
    assert "Grounding reminder" in md
    assert "S-" in md  # compact short_ref rendered instead of verbose sym: id


def test_short_ref_and_map_roundtrip(tmp_path: Path):
    from kgflow.config import KGFlowConfig
    from kgflow.models import short_ref
    from kgflow.retriever import load_ref_map, save_ref_map

    cfg = KGFlowConfig(project_root=tmp_path)
    ids = [
        "sym:proj:123456:src/a.py::a.foo",
        "sec:proj:123456:docs/arch.md#intro-0",
        "rule:proj:123456:CONSTRAINTS.md#0",
        "lesson:proj:123456:abc",
    ]
    refs = [short_ref(i) for i in ids]
    assert [r.split("-")[0] for r in refs] == ["S", "D", "R", "L"]
    assert all(len(r) == 10 for r in refs)
    assert short_ref(ids[0]) == refs[0]  # deterministic

    save_ref_map(cfg, ids)
    loaded = load_ref_map(cfg)
    for r, full in zip(refs, ids):
        assert loaded[r] == full


def test_forbid_re_no_false_positives():
    from kgflow.verifier import FORBID_RE

    assert FORBID_RE.findall("DO NOT return `null` from `parse_config`.") == ["null"]
    assert FORBID_RE.findall("NEVER use `float` for money; use `Decimal`.") == ["float"]
    assert FORBID_RE.findall("AVOID `eval` in user input handlers.") == ["eval"]
    assert FORBID_RE.findall("DO NOT call `os.system` inside `worker`.") == ["os.system"]




