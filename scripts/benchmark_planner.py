"""Run TokenSmith benchmarks across all retrieval configurations and print a comparison table.

Outputs per-benchmark scores to console and saves a JSON summary to
tests/results/planner_full_comparison.json.

Usage:
    python scripts/benchmark_planner.py
    python scripts/benchmark_planner.py --configs baseline heuristic cost_model
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.config import RAGConfig
from src.instrumentation.logging import get_logger
from src.main import get_answer
from src.planning import (
    AblationQueryPlanner,
    CostModelQueryPlanner,
    HeuristicQueryPlanner,
)
from src.planning.cost_model import CANDIDATE_CONFIGS
from src.ranking.ranker import EnsembleRanker
from src.retriever import (
    BM25Retriever,
    FAISSRetriever,
    IndexKeywordRetriever,
    load_artifacts,
)

def _semantic_score(answer: str, expected: str) -> float:
    """Cosine similarity between sentence-transformer embeddings."""
    try:
        from sentence_transformers import SentenceTransformer, util
        model = _get_st_model()
        embs = model.encode([answer, expected], convert_to_tensor=True)
        return float(util.cos_sim(embs[0], embs[1]))
    except Exception:
        return 0.0

_st_model_cache = None
def _get_st_model():
    global _st_model_cache
    if _st_model_cache is None:
        from sentence_transformers import SentenceTransformer
        _st_model_cache = SentenceTransformer("all-MiniLM-L6-v2")
    return _st_model_cache


def _keyword_score(answer: str, keywords: List[str]) -> float:
    if not keywords:
        return 0.0
    ans_lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in ans_lower)
    return hits / len(keywords)


def _final_score(sem: float, kw: float) -> float:
    return 0.5 * sem + 0.3 * kw


def build_artifacts(cfg: RAGConfig, index_prefix: str) -> dict:
    artifacts_dir = cfg.get_artifacts_directory()
    faiss_index, bm25_index, chunks, sources, metadata = load_artifacts(
        artifacts_dir=artifacts_dir, index_prefix=index_prefix
    )
    retrievers = [
        FAISSRetriever(faiss_index, cfg.embed_model),
        BM25Retriever(bm25_index),
    ]
    if cfg.ranker_weights.get("index_keywords", 0) > 0:
        retrievers.append(
            IndexKeywordRetriever(cfg.extracted_index_path, cfg.page_to_chunk_map_path)
        )
    ranker = EnsembleRanker(
        ensemble_method=cfg.ensemble_method,
        weights=cfg.ranker_weights,
        rrf_k=int(cfg.rrf_k),
    )
    return {
        "chunks": chunks,
        "sources": sources,
        "retrievers": retrievers,
        "ranker": ranker,
        "metadata": metadata,
    }


def run_single(
    question: str,
    cfg: RAGConfig,
    mock_args,
    artifacts: dict,
    planner=None,
) -> Tuple[str, Optional[list], float]:
    logger = get_logger()
    t0 = time.perf_counter()
    result = get_answer(
        question=question,
        cfg=cfg,
        args=mock_args,
        logger=logger,
        console=None,
        artifacts=artifacts,
        is_test_mode=True,
        planner=planner,
    )
    elapsed = time.perf_counter() - t0
    if isinstance(result, tuple):
        answer_text, chunks_info, _ = result
    else:
        answer_text, chunks_info = result, None
    return answer_text, chunks_info, elapsed


def make_cfg_and_planner(base_cfg: RAGConfig, config_name: str):
    """Return (cfg, planner) for each named configuration."""
    cfg = deepcopy(base_cfg)
    planner = None

    if config_name == "baseline":
        cfg.ranker_weights = {"faiss": 1.0, "bm25": 0.0, "index_keywords": 0.0}

    elif config_name == "bm25_only":
        cfg.ranker_weights = {"faiss": 0.0, "bm25": 1.0, "index_keywords": 0.0}

    elif config_name == "balanced":
        cfg.ranker_weights = {"faiss": 0.5, "bm25": 0.5, "index_keywords": 0.0}

    elif config_name == "heuristic":
        cfg.ranker_weights = {"faiss": 1.0, "bm25": 0.0, "index_keywords": 0.0}
        planner = HeuristicQueryPlanner(cfg)

    elif config_name == "ablation":
        cfg.ranker_weights = {"faiss": 1.0, "bm25": 0.0, "index_keywords": 0.0}
        planner = AblationQueryPlanner(cfg)

    elif config_name == "cost_model":
        cfg.ranker_weights = {"faiss": 1.0, "bm25": 0.0, "index_keywords": 0.0}
        planner = CostModelQueryPlanner(cfg)

    else:
        raise ValueError(f"Unknown config: {config_name}")

    return cfg, planner


ALL_CONFIGS = ["baseline", "bm25_only", "balanced", "heuristic", "ablation", "cost_model"]


def main():
    parser = argparse.ArgumentParser(description="Full benchmark comparison across planner configurations")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--index-prefix", default="textbook_index")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=ALL_CONFIGS,
        choices=ALL_CONFIGS,
        help="Which configurations to run (default: all)",
    )
    parser.add_argument(
        "--no-scores",
        action="store_true",
        help="Skip semantic scoring (faster; only reports latency)",
    )
    parser.add_argument(
        "--benchmark-ids",
        default=None,
        help="Comma-separated benchmark IDs to run (e.g. 'database_schema,sql_isolation')",
    )
    cli = parser.parse_args()

    base_cfg = RAGConfig.from_yaml(cli.config)

    bm_path = Path(__file__).resolve().parent.parent / "tests" / "benchmarks.yaml"
    with open(bm_path) as f:
        benchmarks = yaml.safe_load(f)["benchmarks"]

    if cli.benchmark_ids:
        id_set = {s.strip() for s in cli.benchmark_ids.split(",")}
        benchmarks = [b for b in benchmarks if b["id"] in id_set]
        if not benchmarks:
            print(f"No benchmarks matched IDs: {id_set}")
            sys.exit(1)
        print(f"Running {len(benchmarks)} selected benchmark(s): {id_set}\n")

    mock_args = argparse.Namespace(
        index_prefix=cli.index_prefix,
        model_path=base_cfg.gen_model,
        system_prompt_mode=base_cfg.system_prompt_mode,
        use_planner=False,
    )

    print("Loading artifacts...")
    artifacts = build_artifacts(base_cfg, cli.index_prefix)
    print(f"Loaded {len(artifacts['chunks'])} chunks.\n")

    selected = cli.configs
    compute_scores = not cli.no_scores

    # results[config_name][bm_id] = {sem, kw, final, latency}
    results: Dict[str, Dict[str, dict]] = {c: {} for c in selected}

    for bm in benchmarks:
        qid = bm["id"]
        question = bm["question"]
        expected = bm["expected_answer"]
        keywords = bm.get("keywords", [])

        print(f"--- {qid} ---")
        print(f"    Q: {question[:80]}")

        for config_name in selected:
            cfg, planner = make_cfg_and_planner(base_cfg, config_name)
            answer_text, _, elapsed = run_single(question, cfg, mock_args, artifacts, planner)

            if compute_scores:
                sem = _semantic_score(answer_text, expected)
                kw  = _keyword_score(answer_text, keywords)
                fin = _final_score(sem, kw)
            else:
                sem = kw = fin = 0.0

            results[config_name][qid] = {
                "sem": sem, "kw": kw, "final": fin, "latency": elapsed,
            }
            tag = f"[{config_name:<12}]"
            print(f"    {tag} final={fin:.3f}  sem={sem:.3f}  kw={kw:.3f}  t={elapsed:.1f}s")

        print()

    col_w = 12
    header_cols = ["Config", "Avg Final", "Avg Sem", "Avg KW", "Avg Lat(s)"]
    header = "  ".join(f"{h:<{col_w}}" for h in header_cols)
    print("=" * len(header))
    print("  SUMMARY")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    summary = {}
    for config_name in selected:
        rows = results[config_name]
        n = len(rows)
        if n == 0:
            continue
        avg_fin = sum(r["final"]   for r in rows.values()) / n
        avg_sem = sum(r["sem"]     for r in rows.values()) / n
        avg_kw  = sum(r["kw"]      for r in rows.values()) / n
        avg_lat = sum(r["latency"] for r in rows.values()) / n
        summary[config_name] = {
            "avg_final": avg_fin, "avg_sem": avg_sem,
            "avg_kw": avg_kw, "avg_latency": avg_lat,
        }
        row_str = "  ".join(
            f"{v:<{col_w}}"
            for v in [config_name, f"{avg_fin:.3f}", f"{avg_sem:.3f}",
                      f"{avg_kw:.3f}", f"{avg_lat:.1f}"]
        )
        print(row_str)

    print("=" * len(header))

    print("\n  PER QUERY TYPE BREAKDOWN")
    print("-" * len(header))

    # Derive query type from heuristic classifier
    _tmp_planner = HeuristicQueryPlanner(base_cfg)
    types_map = {bm["id"]: (bm.get("query_type") or _tmp_planner.classify(bm["question"]))
                 for bm in benchmarks}

    for qtype in ["definition", "explanatory", "procedural", "comparison"]:
        ids = [bid for bid, qt in types_map.items() if qt == qtype]
        if not ids:
            continue
        print(f"\n  [{qtype.upper()}]  ({len(ids)} questions)")
        for config_name in selected:
            rows = [results[config_name].get(bid, {}) for bid in ids if bid in results[config_name]]
            if not rows:
                continue
            avg_fin = sum(r.get("final", 0) for r in rows) / len(rows)
            avg_sem = sum(r.get("sem", 0)   for r in rows) / len(rows)
            print(f"    {config_name:<14}: final={avg_fin:.3f}  sem={avg_sem:.3f}")

    out_path = Path("tests/results/planner_full_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "summary": summary,
        "per_benchmark": {
            config_name: results[config_name] for config_name in selected
        },
        "query_types": types_map,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nDetailed results saved to {out_path}")


if __name__ == "__main__":
    main()
