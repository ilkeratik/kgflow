"""Source code AST ingestion.

* Python: exact stdlib `ast` parsing (classes, functions, methods, constants,
  imports, call targets, base classes, docstrings, signatures).
* JS/TS/Go/Rust/Java/Kotlin/C#/Ruby/PHP/C/C++: robust regex-based structural
  extractor with brace/indent-aware end-line detection. Good enough for
  symbol-level grounding; swap in tree-sitter later without changing the schema.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

from kgflow.models import CodeFileNode, SymbolNode, estimate_tokens, sha256_text

LANG_BY_EXT: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".swift": "swift",
    ".scala": "scala",
}

MAX_FILE_BYTES = 600_000


def _module_name(rel: str) -> str:
    p = Path(rel)
    parts = list(p.with_suffix("").parts)
    if parts and parts[0] in ("src", "lib"):
        parts = parts[1:]
    if parts and parts[-1] in ("__init__", "index", "mod"):
        parts = parts[:-1] or parts
    return ".".join(parts)


# --------------------------------------------------------------------- Python
class _PyVisitor(ast.NodeVisitor):
    def __init__(self, project_id: str, rel: str, source: str) -> None:
        self.project_id = project_id
        self.rel = rel
        self.lines = source.splitlines()
        self.symbols: list[SymbolNode] = []
        self.imports: list[str] = []
        self._stack: list[SymbolNode] = []

    def _segment(self, start: int, end: int) -> str:
        return "\n".join(self.lines[start - 1 : end])

    def _calls(self, node: ast.AST) -> list[str]:
        names: set[str] = set()
        for sub in ast.walk(node):
            if isinstance(sub, ast.Call):
                fn = sub.func
                if isinstance(fn, ast.Name):
                    names.add(fn.id)
                elif isinstance(fn, ast.Attribute):
                    names.add(fn.attr)
        return sorted(names)

    def _add(self, node: ast.AST, name: str, kind: str, signature: str, bases: list[str] | None = None) -> SymbolNode:
        start = getattr(node, "lineno", 1)
        decos = getattr(node, "decorator_list", [])
        if decos:
            start = min(start, min(d.lineno for d in decos))
        end = getattr(node, "end_lineno", start) or start
        parent = self._stack[-1] if self._stack else None
        qual = f"{parent.qualified_name}.{name}" if parent else f"{_module_name(self.rel)}.{name}".lstrip(".")
        content = self._segment(start, end)
        doc = ast.get_docstring(node) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else ""
        sym = SymbolNode(
            id=f"sym:{self.project_id}:{self.rel}::{qual}",
            project_id=self.project_id,
            file_path=self.rel,
            name=name,
            qualified_name=qual,
            kind=kind,  # type: ignore[arg-type]
            start_line=start,
            end_line=end,
            signature=signature,
            docstring=doc or "",
            content=content,
            parent_symbol_id=parent.id if parent else None,
            calls=self._calls(node) if kind in ("function", "method") else [],
            bases=bases or [],
            sha256=sha256_text(content),
            token_count=estimate_tokens(content),
        )
        self.symbols.append(sym)
        return sym

    def visit_Import(self, node: ast.Import) -> None:
        self.imports.extend(a.name for a in node.names)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = ("." * node.level) + (node.module or "")
        self.imports.append(mod)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        bases = [ast.unparse(b) for b in node.bases]
        sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
        sym = self._add(node, node.name, "class", sig, bases)
        self._stack.append(sym)
        self.generic_visit(node)
        self._stack.pop()

    def _func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
        sig = f"{prefix} {node.name}({ast.unparse(node.args)}){ret}"
        kind = "method" if self._stack and self._stack[-1].kind == "class" else "function"
        sym = self._add(node, node.name, kind, sig)
        self._stack.append(sym)
        # Do not descend for nested defs as separate top-level noise; still record them.
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.visit(child)
        self._stack.pop()

    visit_FunctionDef = _func  # type: ignore[assignment]
    visit_AsyncFunctionDef = _func  # type: ignore[assignment]

    def visit_Assign(self, node: ast.Assign) -> None:
        if self._stack:
            return
        for tgt in node.targets:
            if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) > 1:
                self._add(node, tgt.id, "constant", ast.unparse(node)[:160])


def parse_python(project_id: str, rel: str, source: str) -> tuple[list[SymbolNode], list[str]]:
    tree = ast.parse(source)
    v = _PyVisitor(project_id, rel, source)
    v.visit(tree)
    return v.symbols, sorted(set(v.imports))


# ---------------------------------------------------------------- Generic/regex
_GENERIC_PATTERNS: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "js": [
        ("class", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)")),
        ("interface", re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)")),
        ("type", re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*(?:<[^=]*>)?\s*=")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*\(")),
        ("function", re.compile(r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>")),
        ("method", re.compile(r"^\s+(?:public\s+|private\s+|protected\s+|static\s+|async\s+|readonly\s+)*([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*(?::\s*[^{]+)?\{\s*$")),
    ],
    "go": [
        ("method", re.compile(r"^func\s+\([^)]*\)\s+([A-Za-z_]\w*)\s*\(")),
        ("function", re.compile(r"^func\s+([A-Za-z_]\w*)\s*[\[(]")),
        ("type", re.compile(r"^type\s+([A-Za-z_]\w*)\s+(?:struct|interface)")),
    ],
    "rust": [
        ("function", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([A-Za-z_]\w*)")),
        ("class", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum)\s+([A-Za-z_]\w*)")),
        ("interface", re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?trait\s+([A-Za-z_]\w*)")),
    ],
    "jvm": [
        ("class", re.compile(r"^\s*(?:public|private|protected|internal|abstract|final|sealed|data|open|static|\s)*(?:class|record|enum|object)\s+([A-Za-z_]\w*)")),
        ("interface", re.compile(r"^\s*(?:public|private|protected|internal|\s)*interface\s+([A-Za-z_]\w*)")),
        ("method", re.compile(r"^\s*(?:public|private|protected|internal|static|final|override|suspend|async|virtual|abstract|\s)+[\w<>\[\],.? ]*?\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*(?:throws [\w., ]+)?\s*\{?\s*$")),
        ("function", re.compile(r"^\s*(?:public\s+|private\s+|internal\s+|suspend\s+)*fun\s+(?:<[^>]+>\s*)?(?:[\w.]+\.)?([A-Za-z_]\w*)\s*\(")),
    ],
    "ruby": [
        ("class", re.compile(r"^\s*(?:class|module)\s+([A-Z]\w*)")),
        ("method", re.compile(r"^\s*def\s+(?:self\.)?([a-zA-Z_]\w*[?!=]?)")),
    ],
    "php": [
        ("class", re.compile(r"^\s*(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+([A-Za-z_]\w*)")),
        ("function", re.compile(r"^\s*(?:public\s+|private\s+|protected\s+|static\s+)*function\s+([A-Za-z_]\w*)")),
    ],
    "c": [
        ("class", re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_]\w*)\s*(?::[^{]*)?\{")),
        ("function", re.compile(r"^[A-Za-z_][\w\s\*&:<>,]*?\s+\**([A-Za-z_][\w:]*)\s*\([^;]*\)\s*(?:const)?\s*\{?\s*$")),
    ],
}

_FAMILY = {
    "javascript": "js", "typescript": "js", "go": "go", "rust": "rust",
    "java": "jvm", "kotlin": "jvm", "csharp": "jvm", "scala": "jvm", "swift": "jvm",
    "ruby": "ruby", "php": "php", "c": "c", "cpp": "c",
}
_KEYWORDS = {"if", "for", "while", "switch", "catch", "return", "else", "do", "try", "function", "new", "sizeof"}
_IMPORT_RE = re.compile(
    r"""^\s*(?:import\s+(?:[^'"]*from\s+)?['"]([^'"]+)['"]|import\s+([\w.]+)|from\s+['"]([^'"]+)['"]|"""
    r"""(?:const|let|var)\s+\w+\s*=\s*require\(['"]([^'"]+)['"]\)|use\s+([\w:]+)|#include\s+[<"]([^>"]+)[>"]|require(?:_relative)?\s+['"]([^'"]+)['"])"""
)
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")


def _block_end(lines: list[str], start_idx: int, family: str) -> int:
    if family == "ruby":
        indent = len(lines[start_idx]) - len(lines[start_idx].lstrip())
        for j in range(start_idx + 1, len(lines)):
            s = lines[j]
            if s.strip() == "end" and len(s) - len(s.lstrip()) == indent:
                return j
        return min(start_idx + 40, len(lines) - 1)
    depth = 0
    seen_open = False
    for j in range(start_idx, min(len(lines), start_idx + 2000)):
        line = re.sub(r"(\"(?:\\.|[^\"])*\"|'(?:\\.|[^'])*'|//.*$)", "", lines[j])
        for ch in line:
            if ch == "{":
                depth += 1
                seen_open = True
            elif ch == "}":
                depth -= 1
        if seen_open and depth <= 0:
            return j
        if not seen_open and j > start_idx + 3:
            return start_idx  # declaration without body (type alias, abstract, prototype)
        if not seen_open and (line.rstrip().endswith(";")):
            return j
    return min(start_idx + 60, len(lines) - 1)


def parse_generic(project_id: str, rel: str, source: str, language: str) -> tuple[list[SymbolNode], list[str]]:
    family = _FAMILY.get(language, "js")
    patterns = _GENERIC_PATTERNS[family]
    lines = source.splitlines()
    symbols: list[SymbolNode] = []
    imports: set[str] = set()
    containers: list[tuple[int, SymbolNode]] = []  # (end_idx, sym) for class nesting
    module = _module_name(rel)

    for idx, line in enumerate(lines):
        im = _IMPORT_RE.match(line)
        if im:
            imports.add(next(g for g in im.groups() if g))
            continue
        for kind, pat in patterns:
            m = pat.match(line)
            if not m:
                continue
            name = m.group(1)
            if name in _KEYWORDS:
                break
            while containers and containers[-1][0] < idx:
                containers.pop()
            parent = containers[-1][1] if containers else None
            if kind == "method" and parent is None and family == "js":
                break  # indented call-like lines outside classes are not methods
            end_idx = _block_end(lines, idx, family)
            content = "\n".join(lines[idx : end_idx + 1])
            qual = f"{parent.qualified_name}.{name}" if parent else f"{module}.{name}"
            calls = sorted({c for c in _CALL_RE.findall("\n".join(lines[idx + 1 : end_idx + 1])) if c not in _KEYWORDS and c != name})
            sym = SymbolNode(
                id=f"sym:{project_id}:{rel}::{qual}",
                project_id=project_id,
                file_path=rel,
                name=name,
                qualified_name=qual,
                kind=kind,  # type: ignore[arg-type]
                start_line=idx + 1,
                end_line=end_idx + 1,
                signature=line.strip().rstrip("{").strip()[:200],
                docstring=_leading_comment(lines, idx),
                content=content,
                parent_symbol_id=parent.id if parent else None,
                calls=calls[:40] if kind in ("function", "method") else [],
                sha256=sha256_text(content),
                token_count=estimate_tokens(content),
            )
            symbols.append(sym)
            if kind in ("class", "interface"):
                containers.append((end_idx, sym))
            break
    # dedupe ids (overloads)
    seen: dict[str, int] = {}
    for s in symbols:
        if s.id in seen:
            seen[s.id] += 1
            s.id = f"{s.id}#{seen[s.id]}"
        else:
            seen[s.id] = 0
    return symbols, sorted(imports)


def _leading_comment(lines: list[str], idx: int) -> str:
    out: list[str] = []
    j = idx - 1
    while j >= 0 and len(out) < 12:
        s = lines[j].strip()
        if s.startswith(("//", "*", "/*", "#", "///")) or s.endswith("*/"):
            out.append(s.lstrip("/*# ").rstrip("*/ ").strip())
            j -= 1
        else:
            break
    return "\n".join(reversed([o for o in out if o]))


def ingest_code_file(project_id: str, root: Path, path: Path) -> CodeFileNode | None:
    language = LANG_BY_EXT.get(path.suffix.lower())
    if language is None or path.stat().st_size > MAX_FILE_BYTES:
        return None
    rel = path.relative_to(root).as_posix()
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        if language == "python":
            symbols, imports = parse_python(project_id, rel, source)
        else:
            symbols, imports = parse_generic(project_id, rel, source, language)
    except (SyntaxError, ValueError, RecursionError):
        symbols, imports = [], []
    return CodeFileNode(
        id=f"file:{project_id}:{rel}",
        project_id=project_id,
        path=rel,
        language=language,
        module_name=_module_name(rel),
        loc=source.count("\n") + 1,
        sha256=sha256_text(source),
        imports=imports,
        symbols=symbols,
    )
