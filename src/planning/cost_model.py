"""Statistics-driven query planner for TokenSmith.

Maintains per-(query_type, config) quality estimates seeded from midterm benchmark
priors and updated from query logs via a weighted running mean. Selects the
highest-quality weight configuration at query time, mirroring System R plan
selection from catalog statistics.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, Tuple

from src.config import RAGConfig
from src.planning.heuristics import HeuristicQueryPlanner, CLASSIFICATION_KEYWORDS


CANDIDATE_CONFIGS: Dict[str, Tuple[float, float]] = {
    "faiss_only":  (1.0, 0.0),
    "faiss_heavy": (0.7, 0.3),
    "balanced":    (0.5, 0.5),
    "bm25_heavy":  (0.3, 0.7),
    "bm25_only":   (0.0, 1.0),
}

# Prior quality estimates per (query_type, config).
# n is the virtual sample count — ~n real observations start shifting the estimate.
_PRIORS: Dict[str, Dict[str, Dict[str, float]]] = {
    "definition": {
        "faiss_only":  {"quality": 0.43, "n": 3},
        "faiss_heavy": {"quality": 0.50, "n": 3},
        "balanced":    {"quality": 0.55, "n": 3},
        "bm25_heavy":  {"quality": 0.61, "n": 3},  # best for definition (midterm)
        "bm25_only":   {"quality": 0.52, "n": 3},
    },
    "explanatory": {
        "faiss_only":  {"quality": 0.434, "n": 9},  # 9 data points from midterm
        "faiss_heavy": {"quality": 0.455, "n": 9},  # 9 data points from midterm
        "balanced":    {"quality": 0.445, "n": 3},
        "bm25_heavy":  {"quality": 0.410, "n": 3},
        "bm25_only":   {"quality": 0.350, "n": 3},
    },
    "procedural": {
        "faiss_only":  {"quality": 0.450, "n": 1},
        "faiss_heavy": {"quality": 0.470, "n": 1},
        "balanced":    {"quality": 0.500, "n": 1},  # estimated best
        "bm25_heavy":  {"quality": 0.470, "n": 1},
        "bm25_only":   {"quality": 0.430, "n": 1},
    },
    "comparison": {
        "faiss_only":  {"quality": 0.523, "n": 1},  # 1 data point from midterm
        "faiss_heavy": {"quality": 0.523, "n": 1},
        "balanced":    {"quality": 0.530, "n": 1},  # estimated best
        "bm25_heavy":  {"quality": 0.490, "n": 1},
        "bm25_only":   {"quality": 0.420, "n": 1},
    },
}


class CostModelQueryPlanner(HeuristicQueryPlanner):
    """
    Selects retriever weights using a statistics-driven cost model.

    Inherits classify() from HeuristicQueryPlanner so query-type detection
    stays consistent between the two planners.  Only the weight selection
    logic is replaced.
    """

    @property
    def name(self) -> str:
        return "CostModelPlanner"

    def __init__(self, base_cfg: RAGConfig, logs_dir: str = "logs"):
        super().__init__(base_cfg)
        self._logs_dir = Path(logs_dir)
        # Deep-copy priors so log updates don't mutate the module-level dict
        self._stats: Dict[str, Dict[str, Dict[str, float]]] = {
            qtype: {cfg: dict(vals) for cfg, vals in configs.items()}
            for qtype, configs in _PRIORS.items()
        }
        self._ingest_logs()

    def _ingest_logs(self) -> None:
        """Parse log files in logs_dir and update running quality means."""
        if not self._logs_dir.exists():
            return

        log_files = sorted(self._logs_dir.glob("chat_*.json"))
        for log_file in log_files:
            try:
                self._ingest_one(log_file)
            except Exception:
                pass

    def _ingest_one(self, log_file: Path) -> None:
        with open(log_file, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        query = data.get("query", "")
        if not query:
            return

        config_state = data.get("config_state", {})
        weights = config_state.get("ranker_weights", {})
        if not weights:
            return

        retrieved = data.get("retrieved_chunks", [])
        if not retrieved:
            return

        config_name = self._match_config(weights)
        if config_name is None:
            return

        scores = [c.get("score", 0.0) for c in retrieved if isinstance(c, dict)]
        if not scores:
            return
        quality = sum(scores) / len(scores)
        quality = min(1.0, max(0.0, quality / max(quality, 1.0)))

        query_type = self.classify(query)

        stats = self._stats[query_type][config_name]
        old_n = stats["n"]
        stats["quality"] = (stats["quality"] * old_n + quality) / (old_n + 1)
        stats["n"] = old_n + 1

    @staticmethod
    def _match_config(weights: dict) -> str | None:
        """Return the name of the nearest candidate configuration."""
        f = float(weights.get("faiss", 0.0))
        b = float(weights.get("bm25",  0.0))
        best_name, best_dist = None, float("inf")
        for name, (cf, cb) in CANDIDATE_CONFIGS.items():
            dist = abs(f - cf) + abs(b - cb)
            if dist < best_dist:
                best_dist, best_name = dist, name
        return best_name if best_dist < 0.25 else None

    def plan(self, query: str) -> RAGConfig:
        query_type = self.classify(query)
        best_config = self._best_config(query_type)
        faiss_w, bm25_w = CANDIDATE_CONFIGS[best_config]

        cfg = deepcopy(self.base_cfg)
        cfg.ranker_weights = {
            "faiss": faiss_w,
            "bm25": bm25_w,
            "index_keywords": 0.0,
        }
        if query_type == "procedural":
            cfg.num_candidates = max(cfg.num_candidates, cfg.top_k * 5)

        print(
            f"[{self.name}] query_type={query_type}, "
            f"selected={best_config} "
            f"(estimated quality={self._stats[query_type][best_config]['quality']:.3f}, "
            f"n={self._stats[query_type][best_config]['n']})"
        )
        self._log_decision(cfg)
        return cfg

    def _best_config(self, query_type: str) -> str:
        """Return the config name with the highest estimated quality for query_type."""
        configs = self._stats.get(query_type, self._stats["explanatory"])
        return max(configs, key=lambda name: configs[name]["quality"])

    def get_quality_table(self) -> Dict[str, Dict[str, float]]:
        """Return the current quality estimates (useful for report/logging)."""
        return {
            qtype: {cfg: round(vals["quality"], 4) for cfg, vals in cfgs.items()}
            for qtype, cfgs in self._stats.items()
        }
