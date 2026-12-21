"""Automation state ledger, preference split, and append-only run receipts.

Implements the Managed Agents & "Building effective agent automations" architecture:
1. Separation of read-only user/automation preferences (`.kgflow/preferences.json`)
   from mutable cursor/bookmark state (`.kgflow/state_ledger.json`).
2. Bookmark watermarks instead of brittle fixed wall-clock time windows so delayed
   or retried runs never miss data gaps or re-process duplicates.
3. Commit-after-delivery invariant: `stage_bookmark()` records a candidate cursor,
   and `commit_bookmark()` advances the live watermark ONLY after both grounding
   verification (`verified=True`) and downstream delivery (`delivered=True`) succeed.
4. Append-only session/run receipt log (`.kgflow/run_ledger.jsonl`).
"""

from __future__ import annotations

import json
import os
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from kgflow.config import KGFlowConfig


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class BookmarkEntry(BaseModel):
    key: str
    cursor: str
    commit_sha: str = ""
    updated_at: str
    verified: bool = False
    delivered: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class StateLedger:
    """Persistent read-write bookmark ledger isolated from static preferences."""

    def __init__(self, cfg: KGFlowConfig) -> None:
        self.cfg = cfg
        cfg.ensure_dirs()

    @property
    def preferences_path(self) -> Path:
        return self.cfg.state_dir / "preferences.json"

    @property
    def ledger_path(self) -> Path:
        return self.cfg.state_dir / "state_ledger.json"

    @property
    def run_log_path(self) -> Path:
        return self.cfg.state_dir / "run_ledger.jsonl"

    # ------------------------------------------------------------ preferences
    def load_preferences(self) -> dict[str, Any]:
        if not self.preferences_path.is_file():
            return {}
        try:
            data = json.loads(self.preferences_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def save_preferences(self, preferences: dict[str, Any], merge: bool = True) -> dict[str, Any]:
        current = self.load_preferences() if merge else {}
        current.update(preferences)
        self._atomic_write_json(self.preferences_path, current)
        return current

    # -------------------------------------------------------------- bookmarks
    def _load_raw_ledger(self) -> dict[str, Any]:
        if not self.ledger_path.is_file():
            return {"bookmarks": {}, "pending": {}, "last_verification": {}}
        try:
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("bookmarks", {})
                data.setdefault("pending", {})
                data.setdefault("last_verification", {})
                return data
        except (json.JSONDecodeError, OSError):
            pass
        return {"bookmarks": {}, "pending": {}, "last_verification": {}}

    def _atomic_write_json(self, target: Path, payload: dict[str, Any]) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def get_bookmark(self, key: str) -> BookmarkEntry | None:
        raw = self._load_raw_ledger()["bookmarks"].get(key)
        return BookmarkEntry.model_validate(raw) if isinstance(raw, dict) else None

    def list_bookmarks(self) -> dict[str, BookmarkEntry]:
        raw = self._load_raw_ledger()["bookmarks"]
        return {k: BookmarkEntry.model_validate(v) for k, v in raw.items() if isinstance(v, dict)}

    def stage_bookmark(
        self,
        key: str,
        cursor: str,
        commit_sha: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> BookmarkEntry:
        data = self._load_raw_ledger()
        entry = BookmarkEntry(
            key=key,
            cursor=cursor,
            commit_sha=commit_sha or self.current_git_head(),
            updated_at=_now(),
            verified=False,
            delivered=False,
            metadata=dict(metadata or {}),
        )
        data["pending"][key] = entry.model_dump()
        self._atomic_write_json(self.ledger_path, data)
        return entry

    def record_verification(self, *, passed: bool, hallucination_risk: float = 0.0) -> None:
        """Record latest kg_verify outcome and stamp staged pending bookmarks accordingly."""
        data = self._load_raw_ledger()
        data["last_verification"] = {
            "passed": bool(passed),
            "hallucination_risk": float(hallucination_risk),
            "updated_at": _now(),
        }
        for pending_entry in data["pending"].values():
            if isinstance(pending_entry, dict):
                pending_entry["verified"] = bool(passed)
        self._atomic_write_json(self.ledger_path, data)

    def is_pending_verified(self, key: str) -> bool:
        data = self._load_raw_ledger()
        staged = data["pending"].get(key)
        if isinstance(staged, dict):
            return bool(staged.get("verified", False))
        return bool(data.get("last_verification", {}).get("passed", False))

    def commit_bookmark(
        self,
        key: str,
        *,
        verified: bool,
        delivered: bool = True,
        cursor: str | None = None,
        commit_sha: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BookmarkEntry:
        if not verified:
            raise ValueError(f"Refusing to commit bookmark {key!r}: live output is not verified.")
        if not delivered:
            raise ValueError(f"Refusing to commit bookmark {key!r}: downstream output was not delivered.")

        data = self._load_raw_ledger()
        staged = data["pending"].get(key)
        if staged is None and cursor is None:
            raise ValueError(f"No staged bookmark for {key!r} and no explicit cursor provided.")

        base = BookmarkEntry.model_validate(staged) if isinstance(staged, dict) else BookmarkEntry(
            key=key, cursor=str(cursor), commit_sha=commit_sha or self.current_git_head(), updated_at=_now()
        )
        committed = BookmarkEntry(
            key=key,
            cursor=cursor if cursor is not None else base.cursor,
            commit_sha=commit_sha if commit_sha is not None else (base.commit_sha or self.current_git_head()),
            updated_at=_now(),
            verified=True,
            delivered=True,
            metadata={**base.metadata, **(metadata or {})},
        )
        data["bookmarks"][key] = committed.model_dump()
        data["pending"].pop(key, None)
        data["last_verification"] = {}
        self._atomic_write_json(self.ledger_path, data)
        return committed

    # ------------------------------------------------------- git delta helper
    def current_git_head(self) -> str:
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.cfg.project_root), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=5, check=False,
            )
            return proc.stdout.strip() if proc.returncode == 0 else ""
        except (OSError, subprocess.TimeoutExpired):
            return ""

    def git_delta_since(self, key: str, max_commits: int = 25) -> dict[str, Any]:
        """Compute exact git delta since last committed bookmark SHA (no fixed time-window gaps)."""
        head = self.current_git_head()
        bm = self.get_bookmark(key)
        prev_sha = bm.commit_sha if bm else ""
        if not head or not prev_sha or prev_sha == head:
            return {
                "bookmark_key": key,
                "previous_sha": prev_sha,
                "head_sha": head,
                "commits": [],
                "changed_files": [],
            }
        commits: list[str] = []
        changed: list[str] = []
        try:
            c_proc = subprocess.run(
                ["git", "-C", str(self.cfg.project_root), "log", f"{prev_sha}..{head}", "--oneline", f"-n{max_commits}"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if c_proc.returncode == 0:
                commits = [ln.strip() for ln in c_proc.stdout.splitlines() if ln.strip()]
            f_proc = subprocess.run(
                ["git", "-C", str(self.cfg.project_root), "diff", "--name-only", f"{prev_sha}..{head}"],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if f_proc.returncode == 0:
                changed = sorted({ln.strip() for ln in f_proc.stdout.splitlines() if ln.strip()})
        except (OSError, subprocess.TimeoutExpired):
            pass
        return {
            "bookmark_key": key,
            "previous_sha": prev_sha,
            "head_sha": head,
            "commits": commits,
            "changed_files": changed,
        }

    # ---------------------------------------------------- append-only run log
    def append_run_receipt(self, receipt: dict[str, Any]) -> None:
        record = {"timestamp": _now(), **receipt}
        self.run_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.run_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def recent_runs(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.run_log_path.is_file():
            return []
        lines = self.run_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        out: list[dict[str, Any]] = []
        for ln in lines[-max(1, limit):]:
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    out.append(obj)
            except json.JSONDecodeError:
                continue
        return out

    def snapshot(self, recent_limit: int = 10) -> dict[str, Any]:
        raw = self._load_raw_ledger()
        return {
            "preferences": self.load_preferences(),
            "bookmarks": raw["bookmarks"],
            "pending": raw["pending"],
            "recent_runs": self.recent_runs(limit=recent_limit),
        }
