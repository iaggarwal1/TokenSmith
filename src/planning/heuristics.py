from copy import deepcopy
from typing import Dict

from src.config import RAGConfig
from src.planning.planner import QueryPlanner


QUERY_TYPE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "definition":  {"faiss": 0.3, "bm25": 0.7, "index_keywords": 0.0},
    "explanatory": {"faiss": 0.7, "bm25": 0.3, "index_keywords": 0.0},
    "procedural":  {"faiss": 0.5, "bm25": 0.3, "index_keywords": 0.2},
    "comparison":  {"faiss": 0.6, "bm25": 0.2, "index_keywords": 0.2},
}

CLASSIFICATION_KEYWORDS = {
    "comparison":  ["contrast", "compare", "difference", "versus", "vs"],
    "procedural":  ["how to", "steps", "procedure", "algorithm", "process"],
    "definition":  ["what is", "define", "definition", "meaning of"],
    "explanatory": ["why", "explain", "because", "reason"],
}


class HeuristicQueryPlanner(QueryPlanner):
    @property
    def name(self) -> str:
        return "HeuristicBasedPlanner"

    def __init__(self, base_cfg: RAGConfig):
        super().__init__(base_cfg)

    def classify(self, query: str) -> str:
        q = query.lower()
        for qtype, keywords in CLASSIFICATION_KEYWORDS.items():
            if any(kw in q for kw in keywords):
                return qtype
        return "explanatory"

    def plan(self, query: str) -> RAGConfig:
        kind = self.classify(query)
        cfg = deepcopy(self.base_cfg)

        cfg.ranker_weights = dict(QUERY_TYPE_WEIGHTS.get(kind, QUERY_TYPE_WEIGHTS["explanatory"]))

        if kind == "procedural":
            cfg.num_candidates = max(cfg.num_candidates, cfg.top_k * 5)

        self._log_decision(cfg)
        return cfg


class AblationQueryPlanner(HeuristicQueryPlanner):
    """Classifies query type but leaves weights unchanged.

    Used to isolate whether weight adaptation (not classification alone)
    drives quality gains. Expected to produce identical scores to the baseline.
    """

    @property
    def name(self) -> str:
        return "AblationPlanner"

    def plan(self, query: str) -> RAGConfig:
        kind = self.classify(query)
        cfg = deepcopy(self.base_cfg)
        print(f"[{self.name}] query_type={kind} (weights unchanged: {cfg.ranker_weights})")
        return cfg
