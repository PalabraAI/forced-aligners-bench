#!/usr/bin/env python3
"""CLI for the llm_api_tn text-normalization service.

Subcommands:
    normalize     Normalize an input text file via Gemini Batch API.
    evaluate      Run the eval holdout through the pipeline and report WER/CER.
    generate-icl  Meta-prompt a new language's ICL + run validation pipeline.
    list-langs    Show the languages registered in config.yaml.
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import typer
import yaml
from loguru import logger

# Load .env if present (do not require python-dotenv)
_ENV_PATH = Path(__file__).parent / ".env"
if _ENV_PATH.exists():
    for line in _ENV_PATH.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

# Ensure we can import llm_api_tn/ as a package when running this file directly
sys.path.insert(0, str(Path(__file__).parent))

from llm_api_tn.batch import (  # noqa: E402
    flatten_sync_results,
    normalize_sync,
    repair_unaligned,
    run_batch_pipeline,
)
from llm_api_tn.fleurs import (  # noqa: E402
    FLEURS_LOCALE_MAP,
    FLEURS_ROOT_DEFAULT,
    read_fleurs_tsv,
    write_fleurs_normalized_tsv,
)
from llm_api_tn.generate_icl import (  # noqa: E402
    generate_icl as generate_icl_fn,
    validate_icl as validate_icl_fn,
)
from llm_api_tn.prompt import PROJECT_ROOT, load_icl_examples  # noqa: E402
from llm_api_tn.validate import evaluate_holdout, validate_pair  # noqa: E402

# Back-compat aliases for scripts that imported these names from run.py
_read_fleurs_tsv = read_fleurs_tsv
_write_fleurs_normalized_tsv = write_fleurs_normalized_tsv

app = typer.Typer(
    name="tn",
    help="LLM-based multilingual text normalization.",
    no_args_is_help=True,
)

CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── normalize ────────────────────────────────────────────────────────────────

@app.command()
def normalize(
    lang: str = typer.Option(..., "--lang", "-l", help="Locale code, e.g. en-US"),
    input: Path = typer.Option(..., "--input", "-i", help="Input text file, one sentence per line"),
    output: Path = typer.Option(..., "--output", "-o", help="Output text file"),
    work_dir: Path = typer.Option(Path("./work"), "--work-dir", help="Scratch dir for JSONL/results"),
    model: str | None = typer.Option(None, "--model", help="Override batch model"),
    chunk_size: int | None = typer.Option(None, "--chunk-size", help="Sentences per request"),
    validate: bool = typer.Option(True, "--validate/--no-validate", help="Apply runtime validation"),
    mode: str = typer.Option("full", "--mode", help="full | light | lightest"),
):
    """Normalize a file of sentences using Gemini Batch API."""
    cfg = _load_config()
    model = model or cfg["models"]["batch"]
    chunk_size = chunk_size or cfg["batch"]["chunk_size"]
    poll = cfg["batch"]["poll_interval_seconds"]

    sentences = [l.strip() for l in input.read_text().splitlines() if l.strip()]
    logger.info(f"Read {len(sentences)} sentences from {input}")

    parsed = run_batch_pipeline(
        lang=lang,
        sentences=sentences,
        work_dir=work_dir,
        model=model,
        chunk_size=chunk_size,
        poll_interval_seconds=poll,
        mode=mode,
    )

    # Reassemble outputs in input order
    all_norm: list[str] = []
    flagged: list[dict] = []
    for key in sorted(parsed.keys()):
        entry = parsed[key]
        originals = entry["originals"]
        normalized = entry["normalized"]
        if normalized is None:
            # Emit originals as fallback + record error
            for orig in originals:
                all_norm.append(orig)
                flagged.append({"key": key, "error": entry.get("error"), "original": orig})
            continue
        for orig, norm in zip(originals, normalized):
            if validate:
                result = validate_pair(orig, norm, mode=mode)
                all_norm.append(result.cleaned)
                if result.flags:
                    flagged.append({
                        "key": key,
                        "flags": result.flags,
                        "original": orig,
                        "normalized": result.cleaned,
                    })
            else:
                all_norm.append(norm)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(all_norm) + "\n")
    logger.info(f"Wrote {len(all_norm)} normalized lines to {output}")

    if flagged:
        flag_path = output.with_suffix(output.suffix + ".flagged.jsonl")
        with open(flag_path, "w", encoding="utf-8") as f:
            for entry in flagged:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.warning(f"{len(flagged)} flagged items written to {flag_path}")


# ── evaluate ─────────────────────────────────────────────────────────────────

@app.command()
def evaluate(
    lang: str = typer.Option(..., "--lang", "-l"),
    work_dir: Path = typer.Option(Path("./work"), "--work-dir"),
    model: str | None = typer.Option(None, "--model"),
    chunk_size: int | None = typer.Option(None, "--chunk-size"),
    phonemize: bool = typer.Option(False, "--phonemize/--no-phonemize"),
    mode: str = typer.Option("full", "--mode", help="full | light | lightest"),
):
    """Run the eval holdout through the pipeline and report metrics.

    The `--mode` flag controls both how the model is prompted AND which
    residual tokens count as flags — so evaluating under `lightest` gives
    metrics appropriate to that mode's contract.
    """
    cfg = _load_config()
    model = model or cfg["models"]["batch"]
    chunk_size = chunk_size or cfg["batch"]["chunk_size"]
    poll = cfg["batch"]["poll_interval_seconds"]

    eval_examples = load_icl_examples(lang, split="eval")
    if not eval_examples:
        typer.echo(f"No eval examples for {lang}", err=True)
        raise typer.Exit(code=1)

    originals = [ex.original for ex in eval_examples]
    references = [ex.normalized for ex in eval_examples]

    parsed = run_batch_pipeline(
        lang=lang,
        sentences=originals,
        work_dir=work_dir,
        model=model,
        chunk_size=chunk_size,
        poll_interval_seconds=poll,
        mode=mode,
    )

    # Reconstruct predictions in original order
    key_to_entry = parsed
    # Request keys are assigned sequentially; flatten in sorted order by key
    predictions: list[str] = []
    for key in sorted(key_to_entry.keys()):
        entry = key_to_entry[key]
        norm = entry["normalized"] or []
        if len(norm) != len(entry["originals"]):
            norm = (norm + [""] * len(entry["originals"]))[:len(entry["originals"])]
        predictions.extend(norm)

    if len(predictions) != len(references):
        logger.warning(
            f"Prediction count {len(predictions)} != reference count {len(references)}; "
            "truncating/padding"
        )
        predictions = (predictions + [""] * len(references))[:len(references)]

    from llm_api_tn.prompt import load_rules
    voice = load_rules(lang).get("espeak_voice") if phonemize else None
    report = evaluate_holdout(
        lang=lang,
        predictions=predictions,
        references=references,
        originals=originals,
        espeak_voice=voice,
        mode=mode,
    )

    typer.echo(json.dumps(asdict(report), ensure_ascii=False, indent=2))


# ── generate-icl ─────────────────────────────────────────────────────────────

@app.command("generate-icl")
def generate_icl_cmd(
    lang: str = typer.Option(..., "--lang", "-l", help="Target locale code, e.g. pl-PL"),
    language_name: str = typer.Option(..., "--language-name", help="Full language name, e.g. Polish"),
    meta_model: str | None = typer.Option(None, "--meta-model"),
    validator_model: str | None = typer.Option(None, "--validator-model"),
    validate: bool = typer.Option(
        True, "--validate/--no-validate",
        help="Run cross-model + phonemize validation after generation",
    ),
):
    """Generate ICL artifacts for a new language and (optionally) validate."""
    cfg = _load_config()
    meta_model = meta_model or cfg["models"]["meta_prompt"]
    validator_model = validator_model or cfg["models"]["validation"]
    reference_langs = cfg["meta_prompt"]["reference_languages"]

    report = generate_icl_fn(
        target_language=language_name,
        target_locale=lang,
        meta_model=meta_model,
        validator_model=validator_model,
        reference_langs=reference_langs,
        validate=validate,
    )
    typer.echo(json.dumps(asdict(report), ensure_ascii=False, indent=2))


# ── validate-icl ─────────────────────────────────────────────────────────────

@app.command("validate-icl")
def validate_icl_cmd(
    lang: str = typer.Option(..., "--lang", "-l"),
):
    """Re-run the validation pipeline on an existing locale."""
    report = validate_icl_fn(lang)
    typer.echo(json.dumps(asdict(report), ensure_ascii=False, indent=2))


# ── list-langs ───────────────────────────────────────────────────────────────

@app.command("list-langs")
def list_langs():
    """Show the languages registered in config.yaml."""
    cfg = _load_config()
    langs = cfg.get("languages", {})
    typer.echo(f"{'locale':<10} {'status':<16} {'name'}")
    typer.echo("-" * 60)
    for locale, entry in langs.items():
        status = entry.get("status", "?")
        name = entry.get("language_name", "?")
        typer.echo(f"{locale:<10} {status:<16} {name}")


# ── normalize-fleurs ─────────────────────────────────────────────────────────


@app.command("normalize-fleurs")
def normalize_fleurs_cmd(
    fleurs_locale: str = typer.Option(
        ..., "--fleurs-locale", "-L",
        help="FLEURS directory name, e.g. en_us, de_de, pl_pl",
    ),
    split: str = typer.Option("test", "--split", help="train|dev|test"),
    fleurs_root: Path = typer.Option(FLEURS_ROOT_DEFAULT, "--fleurs-root"),
    out_path: Path | None = typer.Option(
        None, "--out",
        help="Output TSV path. Default: {root}/{locale}/{split}_normalized.tsv",
    ),
    model: str | None = typer.Option(None, "--model"),
    chunk_size: int | None = typer.Option(None, "--chunk-size"),
    concurrency: int = typer.Option(8, "--concurrency", "-j"),
    limit: int | None = typer.Option(
        None, "--limit", help="Process only first N rows (for smoke testing)",
    ),
    repair: bool = typer.Option(
        True, "--repair/--no-repair",
        help="Re-submit unaligned chunks one sentence at a time",
    ),
    mode: str = typer.Option(
        "full", "--mode",
        help="Normalization mode: full | light | lightest",
    ),
):
    """Normalize a FLEURS TSV and write a new TSV with text_normalized_full appended.

    Output schema (8 cols, tab-separated, no header):
      0-6: original FLEURS columns (id, filename, text, text_normalized,
           phonemes, duration_samples, gender)
        7: text_normalized_full (fully expanded TN of col 2)
    """
    cfg = _load_config()
    model = model or cfg["models"]["batch"]
    chunk_size = chunk_size or cfg["batch"]["chunk_size"]

    if fleurs_locale not in FLEURS_LOCALE_MAP:
        typer.echo(
            f"Unknown FLEURS locale: {fleurs_locale}. "
            f"Known: {sorted(FLEURS_LOCALE_MAP.keys())}",
            err=True,
        )
        raise typer.Exit(code=1)
    icl_locale = FLEURS_LOCALE_MAP[fleurs_locale]

    tsv_path = fleurs_root / fleurs_locale / f"{split}.tsv"
    if not tsv_path.exists():
        typer.echo(f"TSV not found: {tsv_path}", err=True)
        raise typer.Exit(code=1)

    rows = _read_fleurs_tsv(tsv_path)
    if limit:
        rows = rows[:limit]
    texts = [r[2] for r in rows]
    logger.info(
        f"FLEURS {fleurs_locale} ({icl_locale}) {split}: "
        f"{len(rows)} rows from {tsv_path}"
    )

    if out_path is None:
        out_path = fleurs_root / fleurs_locale / f"{split}_normalized.tsv"

    t0 = time.time()

    def _progress(done: int, total: int):
        if done % max(1, total // 20) == 0 or done == total:
            elapsed = time.time() - t0
            rate = done / max(elapsed, 1e-6)
            eta = (total - done) / max(rate, 1e-6)
            logger.info(
                f"  progress: {done}/{total} chunks ({rate:.1f}/s, ETA {eta:.0f}s)"
            )

    results = normalize_sync(
        lang=icl_locale,
        sentences=texts,
        model=model,
        chunk_size=chunk_size,
        concurrency=concurrency,
        progress_cb=_progress,
        mode=mode,
    )

    n_failed = sum(1 for r in results if r.error)
    logger.info(
        f"Sync pass done: {len(results)} chunks, {n_failed} with errors. "
        f"Elapsed: {time.time() - t0:.1f}s"
    )

    if repair and n_failed:
        logger.info(f"Repairing {n_failed} unaligned chunks...")
        results = repair_unaligned(icl_locale, results, model=model, mode=mode)

    originals, normalized, flags = flatten_sync_results(results)
    assert len(normalized) == len(rows)

    # Apply deterministic validation (strip preamble, flag residuals, etc.)
    # Residual-flagging is mode-aware so lightest/light runs don't get false
    # positives on URLs, hashes, and other symbols preserved by design.
    cleaned: list[str] = []
    val_flags: list[dict] = []
    for i, (orig, norm) in enumerate(zip(originals, normalized)):
        result = validate_pair(orig, norm, mode=mode)
        cleaned.append(result.cleaned)
        if result.flags:
            val_flags.append({
                "row": i, "flags": result.flags,
                "original": orig, "normalized": result.cleaned,
            })

    _write_fleurs_normalized_tsv(out_path, rows, cleaned)
    logger.info(f"Wrote {len(cleaned)} normalized rows → {out_path}")

    flag_path = out_path.with_suffix(".flagged.jsonl")
    all_flags = flags + val_flags
    if all_flags:
        with open(flag_path, "w", encoding="utf-8") as f:
            for entry in all_flags:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.warning(f"{len(all_flags)} flagged rows → {flag_path}")

    typer.echo(json.dumps({
        "locale": icl_locale,
        "fleurs_locale": fleurs_locale,
        "split": split,
        "n_rows": len(rows),
        "n_chunks": len(results),
        "n_chunk_errors": n_failed,
        "n_validation_flags": len(val_flags),
        "out_path": str(out_path),
        "elapsed_seconds": round(time.time() - t0, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    app()
