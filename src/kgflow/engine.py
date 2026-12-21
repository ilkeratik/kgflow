"""Facade wiring config, graph store, embedder, ingestor, retriever, verifier and booster."""

from __future__ import annotations

from functools import cached_property
from pathlib import Path

from kgflow.booster import Booster
from kgflow.config import KGFlowConfig
from kgflow.embedder import Embedder
from kgflow.graph import GraphStore
from kgflow.pipeline import Ingestor
from kgflow.retriever import Retriever
from kgflow.state import StateLedger
from kgflow.verifier import Verifier


class Engine:
    def __init__(self, project_root: str | Path | None = None, log=None) -> None:
        self.cfg = KGFlowConfig.load(project_root)
        self.cfg.ensure_dirs()
        self.log = log

    @cached_property
    def store(self) -> GraphStore:
        return GraphStore(self.cfg)

    @cached_property
    def embedder(self) -> Embedder:
        return Embedder(self.cfg)

    @cached_property
    def ingestor(self) -> Ingestor:
        return Ingestor(self.cfg, self.store, self.embedder, self.log)

    @cached_property
    def retriever(self) -> Retriever:
        return Retriever(self.cfg, self.store, self.embedder)

    @cached_property
    def verifier(self) -> Verifier:
        return Verifier(self.cfg, self.store, self.embedder)

    @cached_property
    def booster(self) -> Booster:
        return Booster(self.cfg, self.store, self.embedder)

    @cached_property
    def state(self) -> StateLedger:
        return StateLedger(self.cfg)

    def close(self) -> None:
        if "store" in self.__dict__:
            self.store.close()
