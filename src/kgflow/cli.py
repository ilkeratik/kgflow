"""kgflow command line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal, Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.syntax import Syntax
from rich.table import Table

from kgflow.engine import Engine

app = typer.Typer(add_completion=False, no_args_is_help=True,
                  help="Hybrid knowledge graph (Pandoc + code AST + Neo4j) for grounded, token-efficient agents.")
boost_app = typer.Typer(no_args_is_help=True, help="Review and apply gated skill/instruction boosts.")
app.add_typer(boost_app, name="boost")
console = Console(stderr=True)
out = Console()

ProjectOpt = typer.Option(None, "--project", "-p", help="Project root (default: cwd or KGFLOW_PROJECT_ROOT)")


def _engine(project: Optional[Path]) -> Engine:
    e = Engine(project, log=lambda m: console.print(f"[dim]{m}[/dim]"))
    if not e.store.ping():
        console.print(f"[red]Cannot reach Neo4j at {e.cfg.neo4j_uri}.[/red] Start it with `docker compose up -d` in the kgflow repo.")
        raise typer.Exit(2)
    return e


@app.command()
def init(project: Optional[Path] = ProjectOpt,
         platforms: str = typer.Option("kilocode,agents", help="Comma list: kilocode,agents,claude,cursor,vscode,codex"),
         force: bool = typer.Option(False, help="Overwrite generated skill/rule files"),
         sync_skills_flag: bool = typer.Option(True, "--sync-skills/--no-sync-skills", help="Mirror global skills (~/.gemini/skills, ~/.agents/skills) into project platform dirs"),
         ingest: bool = typer.Option(True, help="Run initial ingestion")) -> None:
    """Install agent integrations (skill, rules, workflow, MCP config) and build the graph."""
    from kgflow.integrations import install

    root = (project or Path.cwd()).resolve()
    for line in install(root, [p.strip() for p in platforms.split(",") if p.strip()], force=force, sync_global_skills=sync_skills_flag):
        console.print(f"  {line}")
    if ingest:
        _ingest(root, full=False)


@app.command("sync-skills")
def sync_skills_cmd(
    targets: str = typer.Option("~/.agents/skills,~/.kilo/skills", help="Comma-separated destination skill directories (supports ~)"),
    force: bool = typer.Option(True, help="Overwrite existing skills in destination"),
) -> None:
    """Sync portable global Agent Skills (~/.gemini/skills, ~/.agents/skills, ~/.kilo/skills) across platforms."""
    from kgflow.integrations import sync_skills

    dests = [Path(t.strip()).expanduser() for t in targets.split(",") if t.strip()]
    for line in sync_skills(dests, force=force):
        console.print(f"  {line}")


def _ingest(project: Path | None, full: bool, paths: list[str] | None = None, git: bool = True) -> None:
    e = _engine(project)
    rep = e.ingestor.run(full=full, only_paths=paths or None, with_git=git)
    t = Table(title=f"kgflow ingest — {e.cfg.project_name}", show_header=False)
    for k in ("scanned", "added", "updated", "removed", "unchanged", "symbols", "sections", "rules", "skills", "commits",
              "embedding_backend", "seconds"):
        t.add_row(k, str(getattr(rep, k)))
    t.add_row("edges", ", ".join(f"{k}={v}" for k, v in sorted(rep.edges.items())))
    out.print(t)
    for err in rep.errors[:20]:
        console.print(f"[yellow]! {err}[/yellow]")
    e.close()


@app.command()
def ingest(project: Optional[Path] = ProjectOpt, full: bool = typer.Option(False, help="Wipe and rebuild"),
           paths: list[str] = typer.Option(None, "--path", help="Only these relative paths"),
           git: bool = typer.Option(True, help="Ingest git history")) -> None:
    """Incrementally index docs (Pandoc), code (AST), rules/skills and git history into Neo4j."""
    _ingest(project, full, paths, git)


@app.command()
def context(task: str, project: Optional[Path] = ProjectOpt, budget: int = typer.Option(3200, "--budget", "-b"),
            focus: list[str] = typer.Option(None, "--focus"), as_json: bool = typer.Option(False, "--json")) -> None:
    """Build an optimised, citation-tagged context pack for a task."""
    e = _engine(project)
    pack = e.retriever.build_context(task, token_budget=budget, focus_paths=focus or None)
    if as_json:
        out.print_json(pack.model_dump_json())
    else:
        sys.stdout.write(pack.to_prompt_markdown())
    console.print(f"[green]{pack.tokens_used}/{budget} tokens · {pack.compression_ratio}x vs raw files ({pack.raw_equivalent_tokens})[/green]")
    e.close()


@app.command()
def search(query: str, project: Optional[Path] = ProjectOpt, k: int = 10,
           types: list[str] = typer.Option(None, "--type")) -> None:
    """Hybrid search (vector + BM25 + exact symbol, RRF fused)."""
    e = _engine(project)
    hits = e.retriever.hybrid_search(query, k=k, labels=types or None)
    nodes = e.store.nodes_by_ids([h[0] for h in hits])
    t = Table("score", "type", "title", "channels")
    from kgflow.retriever import node_type
    for nid, s, ch in hits:
        n = nodes[nid]
        t.add_row(f"{s:.3f}", node_type(n["labels"]), str(n.get("title"))[:80], json.dumps(ch))
    out.print(t)
    e.close()


@app.command()
def symbol(name: str, project: Optional[Path] = ProjectOpt) -> None:
    """Exact symbol lookup with callers/callees/docs/rules."""
    e = _engine(project)
    out.print_json(json.dumps(e.retriever.symbol_detail(name), default=str))
    e.close()


@app.command()
def verify(file: Optional[Path] = typer.Argument(None, help="File with agent output; '-' or omitted = stdin"),
           project: Optional[Path] = ProjectOpt, no_grounding: bool = False) -> None:
    """Verify an agent answer/plan/diff against the graph (exit 1 if it fails)."""
    text = sys.stdin.read() if file is None or str(file) == "-" else file.read_text(encoding="utf-8")
    e = _engine(project)
    v = e.verifier.verify(text, check_grounding=not no_grounding)
    color = "green" if v.passed else "red"
    out.print(f"[{color}]passed={v.passed} hallucination_risk={v.hallucination_risk}[/{color}]  "
              f"citations={len(v.verified_citations)} symbols={len(v.verified_symbols)} files={len(v.verified_files)}")
    if v.issues:
        t = Table("sev", "category", "subject", "detail")
        for i in v.issues:
            t.add_row(i.severity, i.category, i.subject[:50], i.detail[:90])
        out.print(t)
    e.close()
    raise typer.Exit(0 if v.passed else 1)


@app.command()
def run(
    task: str,
    project: Optional[Path] = ProjectOpt,
    budget: int = 3200,
    repairs: int = 2,
    bookmark: Optional[str] = typer.Option(None, "--bookmark", help="Automation bookmark key (commits cursor only after verification passes)"),
    effort: Optional[Literal["low", "medium", "high", "max"]] = typer.Option(None, "--effort", help="Reasoning effort level: low|medium|high|max"),
    max_cost_tokens: Optional[int] = typer.Option(None, "--max-cost-tokens", help="Hard cumulative token budget cap for this run"),
    fail_loud: Optional[bool] = typer.Option(None, "--fail-loud/--allow-degraded", help="Abort loudly when graph/context sources are degraded (defaults to preferences.json or True)"),
) -> None:
    """Standalone & scheduled grounded agent loop using the configured OpenAI-compatible LLM."""
    from kgflow.agent_loop import run_task

    e = Engine(project, log=lambda m: console.print(f"[dim]{m}[/dim]"))
    res = run_task(
        e,
        task,
        token_budget=budget,
        max_repairs=repairs,
        bookmark_key=bookmark,
        fail_on_degraded=fail_loud,
        effort=effort,
        max_cost_tokens=max_cost_tokens,
    )
    out.print(Markdown(res.answer))
    console.print(
        f"status={res.status} passed={res.passed} risk={res.hallucination_risk} repairs={res.rounds} "
        f"spent={res.tokens_spent} tok context={res.context_tokens} tok ({res.compression_ratio}x) "
        f"bookmark_committed={res.bookmark_committed}"
    )
    e.close()
    if not res.passed:
        raise typer.Exit(1)


@app.command()
def learn(insight: str, evidence: list[str] = typer.Option(..., "--evidence", "-e"), task: str = "manual",
          anti_pattern: str = "", project: Optional[Path] = ProjectOpt, propose: bool = True,
          skill: Optional[str] = None) -> None:
    """Record an evidence-backed lesson and (optionally) stage a skill boost."""
    e = _engine(project)
    res = e.booster.record_lesson(task, insight, evidence, anti_pattern)
    out.print_json(json.dumps(res))
    if propose and res.get("accepted") and not res.get("deduplicated"):
        p = e.booster.propose_boost(res["lesson_id"], skill)
        if not isinstance(p, dict):
            out.print(Syntax(p.unified_diff, "diff"))
            out.print(f"staged [bold]{p.proposal_id}[/bold] → kgflow boost apply {p.proposal_id}")
    e.close()


@app.command()
def audit(project: Optional[Path] = ProjectOpt) -> None:
    """Audit skills/rules quality, duplication and token cost."""
    e = _engine(project)
    rep = e.booster.audit_skills()
    out.print(f"rules={rep['rule_count']} total_rule_tokens={rep['total_rule_tokens']} always_on={rep['always_on_rule_tokens']} lessons={rep['lessons']}")
    t = Table("type", "subject", "detail")
    for f in rep["findings"]:
        t.add_row(f["type"], str(f.get("skill") or f.get("rules")), f["detail"])
    out.print(t)
    e.close()


@app.command()
def stats(project: Optional[Path] = ProjectOpt) -> None:
    """Show graph node/relationship counts."""
    e = _engine(project)
    out.print_json(json.dumps(e.store.stats()))
    e.close()


@app.command()
def consolidate(
    project: Optional[Path] = ProjectOpt,
    dry_run: bool = typer.Option(False, "--dry-run", help="Preview stale pruning & merges without mutating Neo4j"),
) -> None:
    """Sleep-time memory consolidation ('Dreaming'): prune stale lessons, merge duplicates, and surface Gotchas."""
    e = _engine(project)
    rep = e.booster.consolidate_memory(dry_run=dry_run)
    out.print_json(json.dumps(rep, default=str))
    e.close()


@app.command()
def state(
    bookmark: Optional[str] = typer.Option(None, "--bookmark", "-b", help="Inspect specific bookmark and git delta"),
    project: Optional[Path] = ProjectOpt,
) -> None:
    """Inspect isolated automation preferences, committed bookmarks, and recent run receipts."""
    e = Engine(project)
    if bookmark:
        bm = e.state.get_bookmark(bookmark)
        out.print_json(json.dumps({"bookmark": bm.model_dump() if bm else None, "delta": e.state.git_delta_since(bookmark)}, default=str))
    else:
        out.print_json(json.dumps(e.state.snapshot(), default=str))


@boost_app.command("list")
def boost_list(project: Optional[Path] = ProjectOpt, status: Optional[str] = None) -> None:
    e = Engine(project)
    t = Table("id", "status", "action", "target", "Δtok", "title")
    for p in e.booster.list_proposals(status):
        t.add_row(p.proposal_id, p.status, p.dedup_action, p.target_path, str(p.token_delta), p.title[:60])
    out.print(t)


@boost_app.command("show")
def boost_show(proposal_id: str, project: Optional[Path] = ProjectOpt) -> None:
    e = Engine(project)
    _, p = e.booster._load(proposal_id)
    out.print(f"[bold]{p.title}[/bold]\n{p.rationale}\nevidence: {p.evidence_refs}")
    out.print(Syntax(p.unified_diff, "diff"))


@boost_app.command("apply")
def boost_apply(proposal_id: str, project: Optional[Path] = ProjectOpt) -> None:
    """Human gate: write the staged diff to the skill file and re-ingest it."""
    e = _engine(project)
    out.print_json(json.dumps(e.booster.apply_boost(proposal_id, e.ingestor), default=str))
    e.close()


@boost_app.command("reject")
def boost_reject(proposal_id: str, reason: str = typer.Option("", "--reason", "-r", help="Why rejected (logged to evals/rejected-proposals.md if present)"),
                 project: Optional[Path] = ProjectOpt) -> None:
    e = _engine(project)
    out.print_json(json.dumps(e.booster.reject_boost(proposal_id, reason=reason)))
    e.close()


if __name__ == "__main__":
    app()
