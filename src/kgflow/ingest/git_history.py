"""Git history ingestion: commits become rationale nodes linked to files they touched."""

from __future__ import annotations

import subprocess
from pathlib import Path

from kgflow.models import CommitNode, estimate_tokens

_SEP = "\x1e"
_FIELD = "\x1f"


def is_git_repo(root: Path) -> bool:
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--is-inside-work-tree"], capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and out.stdout.strip() == "true"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def ingest_git_history(project_id: str, root: Path, max_commits: int = 75) -> list[CommitNode]:
    if not is_git_repo(root):
        return []
    fmt = _SEP + _FIELD.join(["%H", "%h", "%an", "%aI", "%s", "%b"]) + _FIELD
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "log", f"-n{max_commits}", "--no-merges", f"--pretty=format:{fmt}", "--numstat"],
            capture_output=True, text=True, timeout=60, check=True,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return []

    commits: list[CommitNode] = []
    for chunk in proc.stdout.split(_SEP):
        if not chunk.strip():
            continue
        fields = chunk.split(_FIELD)
        if len(fields) < 7:
            continue
        full, short, author, ts, subject, body, numstat = fields[:7]
        files: list[dict] = []
        for line in numstat.strip().splitlines():
            parts = line.split("\t")
            if len(parts) == 3:
                add, rem, path = parts
                if " => " in path:  # rename: keep destination
                    path = path.split(" => ")[-1].replace("}", "").replace("{", "")
                files.append({"path": path.strip(), "added": int(add) if add.isdigit() else 0, "removed": int(rem) if rem.isdigit() else 0})
        text = f"{subject}\n{body}".strip()
        commits.append(
            CommitNode(
                id=f"commit:{project_id}:{full}",
                project_id=project_id,
                commit_hash=full,
                short_hash=short,
                author=author,
                timestamp=ts,
                subject=subject,
                body=body.strip()[:2000],
                modified_files=files[:80],
                token_count=estimate_tokens(text),
            )
        )
    return commits
