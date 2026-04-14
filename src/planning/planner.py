from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from copy import deepcopy

from src.config import RAGConfig


class QueryPlanner(ABC):
    """
    Abstract base for query planners.
    A planner inspects a query and returns an adapted RAGConfig
    (e.g. different retriever weights or candidate pool size).
    """

    def __init__(self, base_cfg: RAGConfig):
        self.base_cfg = deepcopy(base_cfg)

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique name of the planner (for logging)."""

    @abstractmethod
    def plan(self, query: str) -> RAGConfig:
        """Return an updated RAGConfig tuned for *query*."""

    def _log_decision(self, new_cfg: RAGConfig) -> None:
        """Print any config fields that the planner changed."""
        base_dict = self.base_cfg.to_dict()
        new_dict = new_cfg.to_dict()
        changes: List[str] = []
        for key in new_dict:
            if new_dict[key] != base_dict.get(key):
                changes.append(f"  {key}: {base_dict.get(key)} -> {new_dict[key]}")
        if changes:
            print(f"[{self.name}] Config adjustments:\n" + "\n".join(changes))
