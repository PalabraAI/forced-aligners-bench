#!/usr/bin/env bash
# Seamless-only re-extraction + bench for the 9 original languages,
# now under the TN-applied pipeline. Matches run_*_seamless13.sh style.
#
# Target: 1 x L40 GPU.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$HERE/cache/data/fleurs"
GPUS="-g 0"
PROCS="-p 1"
BATCH=64
GPU=0
SLICES='-s "1,-1"'

export ALIGNERS_DISABLE_CUDNN=1

# tr is already done via the 13-lang batch; included here is a no-op if
# meta.seamless.csv already exists (extract_alignment.py overwrites).
# If you want to skip tr entirely, drop it from this list.
LANGS=(en es fr ru ko de hi ja)

echo "=== Phase 1: seamless extraction ==="
for lang in "${LANGS[@]}"; do
    meta="$DATA_DIR/$lang/test/meta.csv"
    if [[ ! -f "$meta" ]]; then
        echo "SKIP: $meta not found"
        continue
    fi
    echo "=== extract | $lang ==="
    python "$HERE/extract_alignment.py" "$meta" -a seamless -l "$lang" $GPUS $PROCS
done

echo "=== Phase 2: bench ==="
for lang in "${LANGS[@]}"; do
    test_dir="$DATA_DIR/$lang/test"
    if [[ ! -f "$test_dir/meta.seamless.csv" ]]; then
        echo "SKIP: $test_dir/meta.seamless.csv not found"
        continue
    fi
    # ko/ja/zh: no reliable whitespace word boundaries (eojeol/particle splits
    # for ko, no spaces at all for ja/zh). Score char-level (CER) — same
    # convention Whisper's own FLEURS results use for ja/zh/th.
    if [[ "$lang" == "ko" || "$lang" == "ja" || "$lang" == "zh" ]]; then
        METRIC_FLAG="--metric cer"
    else
        METRIC_FLAG=""
    fi
    echo "=== bench | $lang | metric=${METRIC_FLAG:-wer} ==="
    eval python "$HERE/bench_alignment.py" "$test_dir" -l "$lang" -g $GPU -b $BATCH $SLICES --filter-perfect $METRIC_FLAG
done
