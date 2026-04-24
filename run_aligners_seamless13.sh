#!/usr/bin/env bash
# Seamless-only alignment extraction on the 13 additional languages.
# Does NOT touch qwen3 or whisperx outputs for any language, and does NOT
# re-extract on the original 5 (en es fr ru ko).
#
# Target: 1 × L40 GPU (shared — use a modest procs-per-gpu).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="$HERE/cache/data/fleurs"
GPUS="-g 0"
PROCS="-p 1"

# Workaround for cuDNN not initializing when another large process (vLLM etc.)
# is holding handles on the same GPU. Modest slowdown; correctness unaffected.
export ALIGNERS_DISABLE_CUDNN=1

LANGS=(pt nl pl uk ro vi fi sv da cs sk tr id)

for lang in "${LANGS[@]}"; do
    meta="$DATA_DIR/$lang/test/meta.csv"
    if [[ ! -f "$meta" ]]; then
        echo "SKIP: $meta not found"
        continue
    fi
    echo "=== seamless | $lang | $meta ==="
    python "$HERE/extract_alignment.py" "$meta" -a seamless -l "$lang" $GPUS $PROCS
done
