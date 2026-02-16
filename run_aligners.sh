#!/bin/bash
set -euo pipefail

DATA_DIR="./cache/data/fleurs"
SCRIPT="python extract_alignment.py"
GPUS="-g 0"
PROCS="-p 3"

ALIGNERS=("qwen3" "whisperx" "seamless")

for lang_dir in "$DATA_DIR"/*/; do
    lang=$(basename "$lang_dir")
    meta="${lang_dir}test/meta.csv"

    if [ ! -f "$meta" ]; then
        echo "SKIP: $meta not found"
        continue
    fi

    for aligner in "${ALIGNERS[@]}"; do
        echo "=== $aligner | $lang | $meta ==="
        $SCRIPT "$meta" -a "$aligner" -l "$lang" $GPUS $PROCS
    done
done
