"""LLM-based multilingual text normalization via Gemini Batch API."""

from llm_api_tn.prompt import (
    Mode,
    VALID_MODES,
    build_prompt,
    load_icl_examples,
    load_system_prompt,
)
from llm_api_tn.batch import (
    build_batch_jsonl,
    submit_batch,
    poll_batch,
    download_results,
    parse_responses,
    run_batch_pipeline,
    normalize_sync,
    repair_unaligned,
    flatten_sync_results,
    SyncChunkResult,
)
from llm_api_tn.validate import (
    ValidationResult,
    strip_preamble,
    check_line_count,
    check_length_ratio,
    residual_symbols,
    phonemize_check,
    validate_pair,
    compute_wer,
    compute_cer,
    evaluate_holdout,
)
from llm_api_tn.fleurs import (
    FLEURS_LOCALE_MAP,
    FLEURS_ROOT_DEFAULT,
    read_fleurs_tsv,
    write_fleurs_normalized_tsv,
)

__all__ = [
    # Prompt
    "Mode",
    "VALID_MODES",
    "build_prompt",
    "load_icl_examples",
    "load_system_prompt",
    # Batch / sync
    "build_batch_jsonl",
    "submit_batch",
    "poll_batch",
    "download_results",
    "parse_responses",
    "run_batch_pipeline",
    "normalize_sync",
    "repair_unaligned",
    "flatten_sync_results",
    "SyncChunkResult",
    # Validate / eval
    "ValidationResult",
    "strip_preamble",
    "check_line_count",
    "check_length_ratio",
    "residual_symbols",
    "phonemize_check",
    "validate_pair",
    "compute_wer",
    "compute_cer",
    "evaluate_holdout",
    # FLEURS
    "FLEURS_LOCALE_MAP",
    "FLEURS_ROOT_DEFAULT",
    "read_fleurs_tsv",
    "write_fleurs_normalized_tsv",
]
