"""
Unit tests for the HeuristicQueryPlanner.

Verifies that:
  - Each query type is classified correctly
  - plan() returns a valid RAGConfig with appropriate weight adjustments
  - Weights always sum to 1.0 (required by EnsembleRanker)
  - The procedural branch adjusts num_candidates, not a nonexistent pool_size
  - The planner does not mutate the base config
"""

import pytest
from copy import deepcopy

from src.config import RAGConfig
from src.planning.heuristics import (
    HeuristicQueryPlanner,
    QUERY_TYPE_WEIGHTS,
    CLASSIFICATION_KEYWORDS,
)
from src.ranking.ranker import EnsembleRanker


@pytest.fixture
def base_cfg():
    return RAGConfig()


@pytest.fixture
def planner(base_cfg):
    return HeuristicQueryPlanner(base_cfg)


# ---------- classification tests ----------

CLASSIFY_CASES = [
    ("What is a B+ tree?", "definition"),
    ("Define normalization", "definition"),
    ("What is the definition of ACID?", "definition"),
    ("What is the meaning of serializability?", "definition"),
    ("Why does two-phase locking prevent deadlocks?", "explanatory"),
    ("Explain the write-ahead log protocol", "explanatory"),
    ("How to perform a checkpoint in ARIES?", "procedural"),
    ("What are the steps for query optimization?", "procedural"),
    ("Describe the algorithm for B+ tree insertion", "procedural"),
    ("Contrast OLTP and analytics workloads", "comparison"),
    ("Compare hash join versus sort-merge join", "comparison"),
    ("What is the difference between 2PL and timestamp ordering?", "comparison"),
    ("Tell me about the authors of the book", "explanatory"),
]


@pytest.mark.parametrize("query, expected_type", CLASSIFY_CASES)
def test_classify(planner, query, expected_type):
    assert planner.classify(query) == expected_type


# ---------- plan() produces valid configs ----------

def test_plan_returns_ragconfig(planner):
    cfg = planner.plan("What is a foreign key?")
    assert isinstance(cfg, RAGConfig)


def test_plan_weights_sum_to_one(planner):
    for query, _ in CLASSIFY_CASES:
        cfg = planner.plan(query)
        total = sum(cfg.ranker_weights.values())
        assert abs(total - 1.0) < 1e-9, f"Weights sum to {total} for query: {query}"


def test_plan_weights_match_query_type(planner):
    for query, expected_type in CLASSIFY_CASES:
        cfg = planner.plan(query)
        expected_weights = QUERY_TYPE_WEIGHTS[expected_type]
        assert cfg.ranker_weights == expected_weights, (
            f"For '{query}' (type={expected_type}): "
            f"got {cfg.ranker_weights}, expected {expected_weights}"
        )


def test_definition_favours_bm25(planner):
    cfg = planner.plan("What is BCNF?")
    assert cfg.ranker_weights["bm25"] > cfg.ranker_weights["faiss"]


def test_explanatory_favours_faiss(planner):
    cfg = planner.plan("Explain the ARIES recovery algorithm")
    assert cfg.ranker_weights["faiss"] > cfg.ranker_weights["bm25"]


def test_procedural_expands_candidates(planner):
    cfg = planner.plan("How to insert into a B+ tree?")
    assert cfg.num_candidates >= cfg.top_k * 5


def test_comparison_uses_index_keywords(planner):
    cfg = planner.plan("Compare hash join versus sort-merge join")
    assert cfg.ranker_weights.get("index_keywords", 0) > 0


# ---------- ranker compatibility ----------

def test_planned_config_builds_valid_ranker(planner):
    """Ensure the adapted weights can construct an EnsembleRanker without error."""
    for query, _ in CLASSIFY_CASES:
        cfg = planner.plan(query)
        ranker = EnsembleRanker(
            ensemble_method=cfg.ensemble_method,
            weights=cfg.ranker_weights,
            rrf_k=int(cfg.rrf_k),
        )
        assert ranker is not None


# ---------- immutability ----------

def test_planner_does_not_mutate_base(base_cfg):
    original_weights = deepcopy(base_cfg.ranker_weights)
    original_candidates = base_cfg.num_candidates

    planner = HeuristicQueryPlanner(base_cfg)
    planner.plan("How to perform a checkpoint?")

    assert base_cfg.ranker_weights == original_weights
    assert base_cfg.num_candidates == original_candidates


# ---------- to_dict / get_config_state ----------

def test_ragconfig_to_dict(base_cfg):
    d = base_cfg.to_dict()
    assert isinstance(d, dict)
    assert "ranker_weights" in d
    assert "top_k" in d
    assert "chunk_config" not in d


def test_to_dict_matches_get_config_state(base_cfg):
    assert base_cfg.to_dict() == base_cfg.get_config_state()
