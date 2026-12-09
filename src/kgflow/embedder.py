"""Local embedding engine with SQLite content-addressed caching.

Supports:
1. `fastembed` (Default): Local ONNX `BAAI/bge-small-en-v1.5` (384d), CPU-fast, zero API calls.
2. `openai`: Any OpenAI-compatible `/embeddings` endpoint (Ollama, OpenRouter, vLLM, OpenAI).
3. `hash`: Deterministic L2-normalized signed feature hashing (384d) for offline/air-gapped fallback.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from typing import Sequence

import httpx

from kgflow.config import KGFlowConfig
from kgflow.models import sha256_text

_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_FASTEMBED_LOCK = threading.Lock()
_FASTEMBED_INSTANCES: dict[str, object] = {}


def _deterministic_hash_embed(text: str, dim: int = 384) -> list[float]:
    """Signed L2-normalized feature-hashing embedding with unigram + identifier subtokens + bigrams."""
    vec = [0.0] * dim
    raw_tokens = _WORD_RE.findall(text)
    features: list[tuple[str, float]] = []
    for tok in raw_tokens:
        low = tok.lower()
        features.append((low, 1.0))
        # Split camelCase and snake_case for code symbol awareness
        parts = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tok).lower().split("_")
        if len(parts) > 1:
            for part in parts:
                if len(part) >= 2:
                    features.append((part, 0.7))
    for idx in range(len(raw_tokens) - 1):
        features.append((f"{raw_tokens[idx].lower()}::{raw_tokens[idx + 1].lower()}", 0.5))

    if not features:
        vec[0] = 1.0
        return vec

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_int = int.from_bytes(digest, "little")
        bucket = h_int % dim
        sign = 1.0 if ((h_int >> 32) & 1) == 0 else -1.0
        vec[bucket] += sign * weight

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class EmbeddingCache:
    """SQLite content-addressed vector cache so unchanged AST spans never re-embed."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    vector_json TEXT NOT NULL
                )
                """
            )

    def get_many(self, keys: Sequence[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        out: dict[str, list[float]] = {}
        with sqlite3.connect(self.db_path) as conn:
            # Batch in chunks of 400 to respect SQLite parameter limits
            for start in range(0, len(keys), 400):
                batch = list(keys[start : start + 400])
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT cache_key, vector_json FROM embeddings WHERE cache_key IN ({placeholders})",
                    batch,
                ).fetchall()
                for k, v_json in rows:
                    out[k] = json.loads(v_json)
        return out

    def put_many(self, items: dict[str, list[float]]) -> None:
        if not items:
            return
        with sqlite3.connect(self.db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO embeddings (cache_key, vector_json) VALUES (?, ?)",
                [(k, json.dumps(vec)) for k, vec in items.items()],
            )


class Embedder:
    """Pluggable local-first embedding provider with persistent content-addressed cache."""

    def __init__(self, config: KGFlowConfig) -> None:
        self.config = config
        self.backend = config.embedding_backend.lower()
        self.model_name = config.embedding_model
        self.dim = config.embedding_dim
        config.ensure_dirs()
        self.cache = EmbeddingCache(config.cache_dir / "embeddings.sqlite")
        self._active_backend_label = self.backend

    @property
    def active_backend(self) -> str:
        return self._active_backend_label

    def _get_fastembed_model(self) -> object | None:
        with _FASTEMBED_LOCK:
            if self.model_name in _FASTEMBED_INSTANCES:
                return _FASTEMBED_INSTANCES[self.model_name]
            try:
                from fastembed import TextEmbedding

                model = TextEmbedding(model_name=self.model_name)
                _FASTEMBED_INSTANCES[self.model_name] = model
                return model
            except Exception:
                return None

    def _compute_uncached(self, texts: list[str]) -> list[list[float]]:
        if self.backend == "fastembed":
            model = self._get_fastembed_model()
            if model is not None:
                try:
                    vectors = [ [round(float(x), 6) for x in vec.tolist()] for vec in model.embed(texts) ]  # type: ignore[attr-defined]
                    if vectors and len(vectors[0]) == self.dim:
                        self._active_backend_label = f"fastembed:{self.model_name}"
                        return vectors
                except Exception:
                    pass
            # Graceful fallback if offline without cached ONNX weights
            self._active_backend_label = "hash-fallback"
            return [_deterministic_hash_embed(t, self.dim) for t in texts]

        if self.backend == "openai":
            base_url = (self.config.embedding_base_url or self.config.llm_base_url).rstrip("/")
            api_key = self.config.embedding_api_key or self.config.llm_api_key
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            resp = httpx.post(
                f"{base_url}/embeddings",
                headers=headers,
                json={"model": self.model_name, "input": texts},
                timeout=30.0,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            data_sorted = sorted(data, key=lambda item: item["index"])
            self._active_backend_label = f"openai:{self.model_name}"
            return [[round(float(x), 6) for x in item["embedding"][: self.dim]] for item in data_sorted]

        self._active_backend_label = "hash"
        return [_deterministic_hash_embed(t, self.dim) for t in texts]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        normalized = [t[:6000] if t else " " for t in texts]
        prefix = f"{self.backend}:{self.model_name}:{self.dim}:"
        keys = [prefix + sha256_text(t) for t in normalized]
        cached = self.cache.get_many(keys)

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        seen_missing_keys: dict[str, int] = {}

        for idx, key in enumerate(keys):
            if key not in cached and key not in seen_missing_keys:
                seen_missing_keys[key] = len(missing_texts)
                missing_indices.append(idx)
                missing_texts.append(normalized[idx])

        if missing_texts:
            computed = self._compute_uncached(missing_texts)
            to_store: dict[str, list[float]] = {}
            for key, pos in seen_missing_keys.items():
                vec = computed[pos]
                cached[key] = vec
                to_store[key] = vec
            self.cache.put_many(to_store)

        return [cached[k] for k in keys]

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]
