#!/usr/bin/env bash
# One-time ICL bootstrapping for the 10 locales that aren't in the
# vendored llm_api_tn seed set. Outputs are committed under
# llm_api_tn/icl/{locale}/{rules.yaml,examples.jsonl} — reproducible
# without repeat API calls thereafter.
#
# Prereq: GEMINI_API_KEY exported (or in aligners_bench/.env).
set -euo pipefail

cd "$(dirname "$0")/llm_api_tn"

# Load .env if present
if [[ -f ../.env ]]; then
    set -a; . ../.env; set +a
fi

specs=(
    "uk-UA Ukrainian"
    "ro-RO Romanian"
    "vi-VN Vietnamese"
    "fi-FI Finnish"
    "sv-SE Swedish"
    "da-DK Danish"
    "cs-CZ Czech"
    "sk-SK Slovak"
    "id-ID Indonesian"
    "ko-KR Korean"
    "hi-IN Hindi"
)

max_attempts=3
for spec in "${specs[@]}"; do
    lang="${spec%% *}"
    name="${spec#* }"
    if [[ -d "icl/${lang}" ]]; then
        echo "[skip] ${lang} already present"
        continue
    fi
    # Retry on transient failures (Gemini occasionally returns malformed JSON)
    for attempt in $(seq 1 $max_attempts); do
        echo "[generate] ${lang} (${name}) attempt ${attempt}/${max_attempts}"
        if python run.py generate-icl --lang "${lang}" --language-name "${name}"; then
            break
        fi
        if [[ $attempt -eq $max_attempts ]]; then
            echo "[fail] ${lang} after ${max_attempts} attempts — skipping"
        fi
    done
done
