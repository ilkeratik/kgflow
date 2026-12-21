"""Configuration management for KGFlow."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_IGNORE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".next",
        ".turbo",
        "target",
        ".gradle",
        ".idea",
        ".vscode",
        ".kgflow",
    }
)


def _load_dotenv_file(dotenv_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not dotenv_path.is_file():
        return values
    for raw_line in dotenv_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


@dataclass(slots=True)
class KGFlowConfig:
    """Resolved runtime configuration for a workspace."""

    project_root: Path
    neo4j_uri: str = "bolt://127.0.0.1:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "kgflow-local-mastery"
    neo4j_database: str = "neo4j"
    embedding_backend: str = "fastembed"  # fastembed | hash | openai
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    llm_base_url: str = "https://openrouter.ai/api/v1"
    llm_api_key: str = ""
    llm_model: str = "anthropic/claude-opus-5.6"
    llm_effort: str = ""
    default_token_budget: int = 3200
    min_grounding_score: float = 0.20
    max_git_commits: int = 75
    ignore_dirs: frozenset[str] = field(default=DEFAULT_IGNORE_DIRS)

    @property
    def project_id(self) -> str:
        digest = hashlib.sha256(str(self.project_root.resolve()).encode("utf-8")).hexdigest()[:12]
        return f"{self.project_root.resolve().name}:{digest}"

    @property
    def project_name(self) -> str:
        return self.project_root.resolve().name

    @property
    def state_dir(self) -> Path:
        return self.project_root / ".kgflow"

    @property
    def staging_dir(self) -> Path:
        return self.state_dir / "staging"

    @property
    def cache_dir(self) -> Path:
        return self.state_dir / "cache"

    def ensure_dirs(self) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def load(cls, project_root: Path | str | None = None) -> KGFlowConfig:
        root = Path(project_root or os.environ.get("KGFLOW_PROJECT_ROOT") or Path.cwd()).resolve()
        env_map: dict[str, str] = {}
        env_map.update(_load_dotenv_file(root / ".env"))
        cfg_file = root / ".kgflow" / "config.json"
        file_cfg: dict[str, object] = {}
        if cfg_file.is_file():
            try:
                file_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                file_cfg = {}

        def _get(env_key: str, json_key: str, default: str) -> str:
            if env_key in os.environ and os.environ[env_key] != "":
                return os.environ[env_key]
            if env_key in env_map and env_map[env_key] != "":
                return env_map[env_key]
            if json_key in file_cfg and file_cfg[json_key] not in (None, ""):
                return str(file_cfg[json_key])
            return default

        llm_api_key = (
            os.environ.get("KGFLOW_LLM_API_KEY")
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or env_map.get("KGFLOW_LLM_API_KEY", "")
            or str(file_cfg.get("llm_api_key", ""))
        )

        return cls(
            project_root=root,
            neo4j_uri=_get("KGFLOW_NEO4J_URI", "neo4j_uri", "bolt://127.0.0.1:7687"),
            neo4j_user=_get("KGFLOW_NEO4J_USER", "neo4j_user", "neo4j"),
            neo4j_password=_get("KGFLOW_NEO4J_PASSWORD", "neo4j_password", "kgflow-local-mastery"),
            neo4j_database=_get("KGFLOW_NEO4J_DATABASE", "neo4j_database", "neo4j"),
            embedding_backend=_get("KGFLOW_EMBEDDING_BACKEND", "embedding_backend", "fastembed"),
            embedding_model=_get("KGFLOW_EMBEDDING_MODEL", "embedding_model", "BAAI/bge-small-en-v1.5"),
            embedding_dim=int(_get("KGFLOW_EMBEDDING_DIM", "embedding_dim", "384")),
            embedding_base_url=_get("KGFLOW_EMBEDDING_BASE_URL", "embedding_base_url", ""),
            embedding_api_key=_get("KGFLOW_EMBEDDING_API_KEY", "embedding_api_key", ""),
            llm_base_url=_get("KGFLOW_LLM_BASE_URL", "llm_base_url", "https://openrouter.ai/api/v1"),
            llm_api_key=llm_api_key,
            llm_model=_get("KGFLOW_LLM_MODEL", "llm_model", "anthropic/claude-opus-5.6"),
            llm_effort=_get("KGFLOW_LLM_EFFORT", "llm_effort", ""),
            default_token_budget=int(_get("KGFLOW_DEFAULT_TOKEN_BUDGET", "default_token_budget", "3200")),
            min_grounding_score=float(_get("KGFLOW_MIN_GROUNDING_SCORE", "min_grounding_score", "0.20")),
            max_git_commits=int(_get("KGFLOW_MAX_GIT_COMMITS", "max_git_commits", "75")),
        )
