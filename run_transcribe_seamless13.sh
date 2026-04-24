#!/usr/bin/env bash
# Benchmark seamless-only alignments on the 13 additional languages.
# No --strict — that requires an intersection across aligners, and these
# languages only have seamless outputs. bench_alignment.py's auto-discovery
# picks up whichever meta.{aligner}.csv files are present.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$HERE/cache/data/fleurs"
GPU=0
BATCH=64
SLICES='-s "1,-1"'

# Workaround for cuDNN not initializing when another large process (vLLM etc.)
# is holding handles on the same GPU. Whisper's encoder is conv-heavy so this
# matters here too; modest slowdown, no correctness impact.
export ALIGNERS_DISABLE_CUDNN=1

LANGS=(pt nl pl uk ro vi fi sv da cs sk tr id)

for lang in "${LANGS[@]}"; do
    test_dir="$DATA_DIR/$lang/test"
    if [[ ! -f "$test_dir/meta.csv" ]]; then
        echo "SKIP: $test_dir/meta.csv not found"
        continue
    fi
    if [[ ! -f "$test_dir/meta.seamless.csv" ]]; then
        echo "SKIP: $test_dir/meta.seamless.csv not found (run run_aligners_seamless13.sh first)"
        continue
    fi
    echo "=== Benchmarking: $lang ==="
    eval python "$HERE/bench_alignment.py" "$test_dir" -l "$lang" -g $GPU -b $BATCH $SLICES --filter-perfect
done
