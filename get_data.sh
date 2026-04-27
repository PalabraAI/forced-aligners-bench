# !/usr/bin/env bash
# Downloads FLEURS test split for 22 languages (5 original + 13 new seamless-supported + de/hi/ja/zh).
# Loads GEMINI_API_KEY from .env (if present) so load_fleurs.py can run LLM
# text normalization at data-prep time; skipped silently if no key or no ICL.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$HERE/.env" ]]; then
    set -a; . "$HERE/.env"; set +a
fi

python -m dataprep.load_fleurs \
    --output_dir ./cache/data \
    --languages en es ru fr ko pt nl pl uk ro vi fi sv da cs sk tr id de hi ja zh \
    --partitions test
