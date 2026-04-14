"""
benchmark_planner.py
====================
Run the TokenSmith benchmark suite twice — once with the fixed baseline
config and once with the HeuristicQueryPlanner — then print a
side-by-side comparison table.

Usage (from project root, with the tokensmith conda env active):

    python scripts/benchmark_planner.py

Requirements: indexed artifacts must already exist (run `make run-index`
first).
"""

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RAGConfig
from src.planning.heuristics import HeuristicQueryPlanner
from src.ranking.ranker import EnsembleRanker
from src.retriever import BM25Retriever, FAISSRetriever, IndexKeywordRetriever, load_artifacts
from src.instrumentation.logging import get_logger
from src.main import get_answer

import yaml


def load_benchmarks():
    bm_path = Path(__file__).resolve().parent.parent / "tests" / "benchmarks.yaml"
    with open(bm_path) as f:
        return yaml.safe_load(f)["benchmarks"]


def build_artifacts(cfg, index_prefix):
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


def run_single(question, cfg, args, artifacts, planner=None):
    logger = get_logger()
    t0 = time.perf_counter()
    result = get_answer(
        question=question,
        cfg=cfg,
        args=args,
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


def chunk_recall(ideal_ids, chunks_info):
    if not ideal_ids or not chunks_info:
        return 0.0
    retrieved_ids = {c["chunk_id"] for c in chunks_info}
    hits = len(set(ideal_ids) & retrieved_ids)
    return hits / len(ideal_ids)


def main():
    parser = argparse.ArgumentParser(description="Compare baseline vs planner on benchmarks")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--index-prefix", default="textbook_index")
    cli = parser.parse_args()

    cfg = RAGConfig.from_yaml(cli.config)
    benchmarks = load_benchmarks()

    mock_args = argparse.Namespace(
        index_prefix=cli.index_prefix,
        model_path=cfg.gen_model,
        system_prompt_mode=cfg.system_prompt_mode,
        use_planner=False,
    )

    print("Loading artifacts...")
    artifacts = build_artifacts(cfg, cli.index_prefix)
    planner = HeuristicQueryPlanner(cfg)

    results = []
    header = f"{'ID':<25} {'Type':<14} {'Recall(base)':<14} {'Recall(plan)':<14} {'T(base)':<10} {'T(plan)':<10}"
    print(f"\n{header}")
    print("-" * len(header))

    for bm in benchmarks:
        qid = bm["id"]
        question = bm["question"]
        ideal = bm.get("ideal_retrieved_chunks", [])

        _, info_base, t_base = run_single(question, deepcopy(cfg), mock_args, artifacts, planner=None)
        _, info_plan, t_plan = run_single(question, deepcopy(cfg), mock_args, artifacts, planner=planner)

        r_base = chunk_recall(ideal, info_base)
        r_plan = chunk_recall(ideal, info_plan)
        qtype = planner.classify(question)

        row = {
            "id": qid, "question": question, "type": qtype,
            "recall_baseline": r_base, "recall_planner": r_plan,
            "time_baseline": t_base, "time_planner": t_plan,
        }
        results.append(row)
        print(f"{qid:<25} {qtype:<14} {r_base:<14.3f} {r_plan:<14.3f} {t_base:<10.2f} {t_plan:<10.2f}")

    # Averages
    avg_rb = sum(r["recall_baseline"] for r in results) / len(results)
    avg_rp = sum(r["recall_planner"] for r in results) / len(results)
    avg_tb = sum(r["time_baseline"] for r in results) / len(results)
    avg_tp = sum(r["time_planner"] for r in results) / len(results)

    print("-" * len(header))
    print(f"{'AVERAGE':<25} {'':<14} {avg_rb:<14.3f} {avg_rp:<14.3f} {avg_tb:<10.2f} {avg_tp:<10.2f}")

    out_path = Path("tests/results/planner_comparison.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {out_path}")


if __name__ == "__main__":
    main()
