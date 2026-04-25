"""Per-language Whisper-finetune registry.

Single source of truth used by both the FLEURS-baseline eval
(`eval_whisper_baseline.py`) and the bench (`bench_alignment.py`) when a
non-default ASR is requested for the re-transcription step.

Only languages with a measured improvement over Whisper-large-v3 should be
crop-benched; the registry just declares which models exist for which
language.
"""

from __future__ import annotations

WHISPER_FINETUNES: dict[str, dict[str, str]] = {
    "vi": {
        "hf": "vinai/PhoWhisper-large",
        "slug": "phowhisper",
        "short": "PhoWhisper-large",
    },
    "hi": {
        "hf": "ARTPARK-IISc/whisper-large-v3-vaani-hindi",
        "slug": "vaani",
        "short": "Vaani-hi",
    },
    "da": {
        "hf": "CoRal-project/roest-v3-whisper-1.5b",
        "slug": "coral",
        "short": "CoRal-da",
    },
}


def finetune_for(lang: str) -> dict[str, str] | None:
    return WHISPER_FINETUNES.get(lang)
