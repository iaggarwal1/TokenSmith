#!/usr/bin/env bash
# Runs all six benchmark configurations and saves results to notes/benchmark_runs/.
# Quality metrics come from pytest (tests/metrics/); benchmark_planner.py is used
# only for latency timing. Expected runtime: 2-4 hours.
#
# Usage: conda activate tokensmith && bash scripts/run_all_benchmarks.sh

set -e
cd "$(dirname "$0")/.."

# Force UTF-8 output so emoji in conftest.py don't crash on Windows cp1252
export PYTHONIOENCODING=utf-8

RESULTS_DIR="notes/benchmark_runs"
mkdir -p "$RESULTS_DIR"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
MASTER_LOG="$RESULTS_DIR/run_${TIMESTAMP}.log"

log() {
    echo "[$(date '+%H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

log "TokenSmith full benchmark run — $TIMESTAMP"
log "Results: $RESULTS_DIR/"

log ""
log "STEP 1: Latency timing across all 6 configurations"

python scripts/benchmark_planner.py \
    --configs baseline bm25_only balanced ablation heuristic cost_model \
    --no-scores \
    2>&1 | tee -a "$MASTER_LOG"

cp tests/results/planner_full_comparison.json \
   "$RESULTS_DIR/latency_all_configs_${TIMESTAMP}.json" 2>/dev/null || true

log "STEP 1 complete."

run_pytest() {
    local config_name="$1"
    local config_file="$2"
    local extra_flags="$3"

    log ""
    log "STEP 2 [${config_name}]: pytest test_benchmarks.py --config ${config_file} ${extra_flags}"

    pytest tests/test_benchmarks.py -s \
        --config "$config_file" \
        $extra_flags \
        2>&1 | tee -a "$MASTER_LOG" || true

    if [ -f "tests/results/benchmark_results.json" ]; then
        cp "tests/results/benchmark_results.json" \
           "$RESULTS_DIR/quality_${config_name}_${TIMESTAMP}.json"
        log "Saved -> $RESULTS_DIR/quality_${config_name}_${TIMESTAMP}.json"
    fi
}

run_pytest "baseline"    "config/config.yaml"          ""
run_pytest "bm25_only"   "config/config_bm25_only.yaml" ""
run_pytest "balanced"    "config/config_balanced.yaml"  ""
run_pytest "ablation"    "config/config.yaml"           "--use-ablation"
run_pytest "heuristic"   "config/config.yaml"           "--use-planner"
run_pytest "cost_model"  "config/config.yaml"           "--use-cost-model"

log ""
log "All benchmarks complete. Results in $RESULTS_DIR/"
log "  Quality runs:"
ls "$RESULTS_DIR"/quality_*_${TIMESTAMP}.json 2>/dev/null | tee -a "$MASTER_LOG"
log "  Latency:"
ls "$RESULTS_DIR"/latency_*_${TIMESTAMP}.json 2>/dev/null | tee -a "$MASTER_LOG"
log "  Master log: $MASTER_LOG"
