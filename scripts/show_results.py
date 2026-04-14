"""Print a summary table of benchmark results."""
import json
from pathlib import Path

results_file = Path("tests/results/benchmark_results.json")
if not results_file.exists():
    print("No results file found. Run benchmarks first.")
    raise SystemExit(1)

with open(results_file, encoding="utf-8") as f:
    lines = [line.strip() for line in f if line.strip()]

header = f"{'ID':<28} {'Pass':<6} {'Final':<8} {'Semantic':<10} {'NLI':<8} {'Keyword':<10} {'ChunkRet':<10}"
print(header)
print("-" * len(header))

for line in lines:
    r = json.loads(line)
    s = r["scores"]
    passed = "Y" if r["passed"] else "N"
    print(
        f"{r['test_id']:<28} {passed:<6} "
        f"{s['final_score']:<8.3f} "
        f"{s.get('semantic_similarity', 0):<10.3f} "
        f"{s.get('nli_similarity', 0):<8.3f} "
        f"{s.get('keyword_similarity', 0):<10.3f} "
        f"{s.get('chunk_retrieval_similarity', 0):<10.3f}"
    )
