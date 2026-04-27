#!/bin/bash
set -euo pipefail

# DATA_DIR="./cache/data/fleurs"
# SCRIPT="python bench_alignment.py"
# GPU=0
# BATCH=64
# # SLICES='-s "1,-1" -s "2,-2" -s "None,-1" -s "1,None"'
# SLICES='-s "1,-1"'

# for lang_dir in "$DATA_DIR"/*/; do
#     lang=$(basename "$lang_dir")
#     test_dir="${lang_dir}test"

#     if [ ! -f "${test_dir}/meta.csv" ]; then
#         echo "SKIP: ${test_dir}/meta.csv not found"
#         continue
#     fi

#     echo "=== Benchmarking: $lang ==="
#     eval $SCRIPT "$test_dir" -l "$lang" -g $GPU -b $BATCH $SLICES
# done


DATA_DIR="./cache/data/fleurs"
SCRIPT="python bench_alignment.py"
GPU=0
BATCH=64
# SLICES='-s "1,-1" -s "2,-2" -s "None,-1" -s "1,None"'
SLICES='-s "1,-1"'

for lang_dir in "$DATA_DIR"/*/; do
    lang=$(basename "$lang_dir")
    test_dir="${lang_dir}test"

    if [ ! -f "${test_dir}/meta.csv" ]; then
        echo "SKIP: ${test_dir}/meta.csv not found"
        continue
    fi

    if [[ "$lang" == "ko" || "$lang" == "ja" || "$lang" == "zh" ]]; then
        METRIC_FLAG="--metric cer"
    else
        METRIC_FLAG=""
    fi
    echo "=== Benchmarking: $lang | metric=${METRIC_FLAG:-wer} ==="
    eval $SCRIPT "$test_dir" -l "$lang" -g $GPU -b $BATCH $SLICES --filter-perfect --strict $METRIC_FLAG
done
