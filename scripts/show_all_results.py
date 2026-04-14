"""Print full metric breakdown for baseline and planner results."""
import json
from pathlib import Path

def load_results(path):
    results = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            results[r["test_id"]] = r["scores"]
    return results

base_path = Path("tests/results/benchmark_results_noplanner.json")
plan_path = Path("tests/results/benchmark_results.json")

base = load_results(base_path)
plan = load_results(plan_path)

metrics = ["final_score", "semantic_similarity", "nli_similarity", "keyword_similarity", "chunk_retrieval_similarity"]
short = ["Final", "Semantic", "NLI", "Keyword", "ChunkRet"]

print("=== BASELINE ===")
header = f"{'ID':<28} " + " ".join(f"{s:<10}" for s in short)
print(header)
print("-" * len(header))
for tid, s in base.items():
    vals = " ".join(f"{s.get(m, 0):<10.3f}" for m in metrics)
    print(f"{tid:<28} {vals}")

print(f"\n=== PLANNER ===")
print(header)
print("-" * len(header))
for tid, s in plan.items():
    vals = " ".join(f"{s.get(m, 0):<10.3f}" for m in metrics)
    print(f"{tid:<28} {vals}")

print(f"\n=== DELTAS (Planner - Baseline) ===")
header2 = f"{'ID':<28} " + " ".join(f"{s:<10}" for s in short)
print(header2)
print("-" * len(header2))
for tid in base:
    if tid in plan:
        bs, ps = base[tid], plan[tid]
        vals = " ".join(f"{ps.get(m,0) - bs.get(m,0):+<10.3f}" for m in metrics)
        print(f"{tid:<28} {vals}")

# Averages
print(f"\n=== AVERAGES ===")
for label, data in [("Baseline", base), ("Planner", plan)]:
    avgs = []
    for m in metrics:
        avg = sum(s.get(m, 0) for s in data.values()) / len(data)
        avgs.append(f"{avg:.3f}")
    print(f"{label:<12} " + "  ".join(f"{s}: {a}" for s, a in zip(short, avgs)))
