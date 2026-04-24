"""Meta-prompt ICL generation + cross-model validation for new languages.

Covers sections 6.2 and 7 of text-normalization-design-v2.md.

Pipeline for a new locale X:
    1. Load reference ICL (en-US, de-DE, ja-JP, fr-FR) and fill meta-prompt
    2. Call Gemini 2.5 Pro → parse JSON → write icl/X/rules.yaml + examples.jsonl
    3. Cross-model check: use generated ICL to normalize eval pairs with
       Gemini 2.5 Flash; compare outputs against meta-generated expected.
    4. Back-translation check for disagreements
    5. Phonemization gate
    6. Emit validation report + update config.yaml status
"""

from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import yaml
from loguru import logger

from llm_api_tn.prompt import (
    PROJECT_ROOT,
    ICLExample,
    build_prompt,
    load_icl_examples,
    load_rules,
    load_system_prompt,
)
from llm_api_tn.validate import (
    compute_wer,
    phonemize_check,
    residual_symbols,
    strip_preamble,
)

META_PROMPT_PATH = PROJECT_ROOT / "prompts" / "meta.txt"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# ── Gemini client helpers ────────────────────────────────────────────────────

def _get_client():
    from google import genai  # type: ignore
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required")
    return genai.Client(api_key=api_key)


def _generate_content(
    model: str,
    system_prompt: str,
    user_message: str,
    temperature: float = 0.0,
    max_output_tokens: int = 8192,
    response_mime_type: str | None = None,
) -> str:
    """Synchronous Gemini generate_content call. Returns the response text."""
    from google.genai import types  # type: ignore
    client = _get_client()

    cfg_kwargs = dict(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        system_instruction=system_prompt,
    )
    if response_mime_type:
        cfg_kwargs["response_mime_type"] = response_mime_type

    response = client.models.generate_content(
        model=model,
        contents=user_message,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    # .text convenience accessor is present on v1 SDK; fall back to manual extraction.
    text = getattr(response, "text", None)
    if text is None:
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            parts = getattr(candidates[0].content, "parts", [])
            text = "".join(getattr(p, "text", "") for p in parts)
    if text is None:
        raise RuntimeError(f"Empty response from {model}")
    return text


# ── Meta-prompt rendering ────────────────────────────────────────────────────

def _format_reference_examples(examples: list[ICLExample], n: int = 20) -> str:
    """Pick `n` diverse examples (spread across categories) and format them."""
    by_cat: dict[str, list[ICLExample]] = {}
    for ex in examples:
        by_cat.setdefault(ex.category, []).append(ex)
    # Round-robin across categories
    picks: list[ICLExample] = []
    idx = 0
    cats = list(by_cat.keys())
    while len(picks) < n and cats:
        cat = cats[idx % len(cats)]
        if by_cat[cat]:
            picks.append(by_cat[cat].pop(0))
        else:
            cats.remove(cat)
            continue
        idx += 1
    lines = []
    for ex in picks[:n]:
        lines.append(f"[{ex.category}] IN: {ex.original}")
        lines.append(f"[{ex.category}] OUT: {ex.normalized}")
    return "\n".join(lines)


def build_meta_prompt(
    target_language: str,
    target_locale: str,
    reference_langs: list[str],
) -> str:
    """Render prompts/meta.txt with reference language data filled in.

    Currently hard-wired for 4 references: en, de, ja, fr (as the template
    expects). If `reference_langs` has fewer/more, we still only fill the 4
    placeholder slots.
    """
    template = META_PROMPT_PATH.read_text()

    # Reference locales must be en-US, de-DE, ja-JP, fr-FR for this template
    ref_map = {
        "en-US": ("en_rules", "en_examples"),
        "de-DE": ("de_rules", "de_examples"),
        "ja-JP": ("ja_rules", "ja_examples"),
        "fr-FR": ("fr_rules", "fr_examples"),
    }
    kwargs: dict[str, str] = {
        "target_language": target_language,
        "target_locale": target_locale,
    }
    for locale in reference_langs:
        if locale not in ref_map:
            logger.warning(f"Reference locale {locale} has no slot in meta.txt; skipping")
            continue
        rules_key, examples_key = ref_map[locale]
        rules = load_rules(locale)
        icl = load_icl_examples(locale, split="icl")
        kwargs[rules_key] = rules["rules"].rstrip()
        kwargs[examples_key] = _format_reference_examples(icl, n=20)

    return template.format(**kwargs)


# ── Meta-prompt call + JSON parse ────────────────────────────────────────────

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_json(text: str) -> dict:
    """Best-effort JSON extraction from an LLM response (handles code fences)."""
    # Strip code fences if present
    text = re.sub(r"^\s*```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```\s*$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fall back: grab the outermost { ... }
        m = _JSON_BLOCK_RE.search(text)
        if m:
            return json.loads(m.group(0))
        raise


def call_meta_prompt(
    target_language: str,
    target_locale: str,
    reference_langs: list[str] | None = None,
    model: str = "gemini-2.5-pro",
) -> dict:
    """Call the meta-prompt and return the parsed {rules, examples, eval} dict."""
    reference_langs = reference_langs or ["en-US", "de-DE", "ja-JP", "fr-FR"]
    user_message = build_meta_prompt(target_language, target_locale, reference_langs)
    system_prompt = (
        "You are a linguistics expert. Respond with a single valid JSON object "
        "matching the exact schema requested. Output JSON only, no prose."
    )
    logger.info(f"Calling {model} to generate ICL for {target_language} ({target_locale})")
    text = _generate_content(
        model=model,
        system_prompt=system_prompt,
        user_message=user_message,
        temperature=0.2,
        max_output_tokens=16384,
        response_mime_type="application/json",
    )
    data = _extract_json(text)
    _validate_meta_schema(data)
    return data


def _validate_meta_schema(data: dict) -> None:
    """Sanity-check the meta-prompt output structure."""
    for key in ("rules", "examples", "eval"):
        if key not in data:
            raise ValueError(f"Meta-prompt output missing required key: {key}")
    rules = data["rules"]
    for key in ("language_name", "locale_code", "rules"):
        if key not in rules:
            raise ValueError(f"rules is missing required field: {key}")
    for section in ("examples", "eval"):
        for ex in data[section]:
            for key in ("category", "original", "normalized"):
                if key not in ex:
                    raise ValueError(f"{section} entry missing field: {key}")


# ── Persisting generated ICL ─────────────────────────────────────────────────

def write_icl_artifacts(locale: str, data: dict) -> Path:
    """Write rules.yaml and examples.jsonl for a newly generated locale."""
    locale_dir = PROJECT_ROOT / "icl" / locale
    locale_dir.mkdir(parents=True, exist_ok=True)

    with open(locale_dir / "rules.yaml", "w", encoding="utf-8") as f:
        yaml.dump(
            data["rules"],
            f,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        )

    with open(locale_dir / "examples.jsonl", "w", encoding="utf-8") as f:
        for ex in data["examples"]:
            record = {
                "category": ex["category"],
                "split": "icl",
                "original": ex["original"],
                "normalized": ex["normalized"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        for ex in data["eval"]:
            record = {
                "category": ex["category"],
                "split": "eval",
                "original": ex["original"],
                "normalized": ex["normalized"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    logger.info(f"Wrote ICL artifacts to {locale_dir}")
    return locale_dir


# ── Cross-model validation (Stage 1) ─────────────────────────────────────────

@dataclass
class CrossModelCheck:
    category: str
    original: str
    expected: str   # meta-generated normalized
    validator: str  # output from validation model
    exact_match: bool
    wer: float


def cross_model_validate(
    locale: str,
    validator_model: str = "gemini-2.5-flash",
    chunk_size: int = 10,
    wer_threshold: float = 0.05,
    mode: str = "full",
) -> list[CrossModelCheck]:
    """Have `validator_model` normalize the eval pairs using the generated ICL.

    The generated ICL is the one just written by write_icl_artifacts.
    Compare validator output with meta-generated expected output.

    `mode` selects which prompt template is used (default "full" — the meta
    prompt generates examples under full-mode conventions, so validation
    should exercise the same contract).
    """
    eval_examples = load_icl_examples(locale, split="eval")
    if not eval_examples:
        logger.warning(f"No eval examples for {locale}")
        return []

    results: list[CrossModelCheck] = []
    for start in range(0, len(eval_examples), chunk_size):
        chunk = eval_examples[start:start + chunk_size]
        originals = [ex.original for ex in chunk]
        system_prompt, user_message = build_prompt(locale, originals, mode=mode)
        text = _generate_content(
            model=validator_model,
            system_prompt=system_prompt,
            user_message=user_message,
            temperature=0.0,
            max_output_tokens=2048,
        )
        text = strip_preamble(text)
        out_lines = [l[4:].strip() for l in text.splitlines()
                     if l.strip().upper().startswith("OUT:")]
        if len(out_lines) != len(chunk):
            logger.warning(
                f"Validator output line mismatch: got {len(out_lines)}, expected {len(chunk)}"
            )
            # Pad/truncate to align for reporting
            out_lines = (out_lines + [""] * len(chunk))[:len(chunk)]

        for ex, validator_output in zip(chunk, out_lines):
            wer = compute_wer([validator_output], [ex.normalized])
            results.append(CrossModelCheck(
                category=ex.category,
                original=ex.original,
                expected=ex.normalized,
                validator=validator_output,
                exact_match=validator_output.strip() == ex.normalized.strip(),
                wer=wer,
            ))
    return results


def agreement_rate(checks: list[CrossModelCheck], wer_threshold: float = 0.05) -> float:
    if not checks:
        return 0.0
    n_pass = sum(1 for c in checks if c.exact_match or c.wer < wer_threshold)
    return n_pass / len(checks)


# ── Stage 2: back-translation tie-breaker ───────────────────────────────────

def back_translation_check(
    language_name: str,
    original: str,
    normalized_a: str,
    normalized_b: str,
    model: str = "gemini-2.5-pro",
) -> str:
    """Ask the model which of two candidate normalizations is more natural.

    Returns: "A", "B", or "NEITHER".
    """
    system_prompt = (
        f"You are a native {language_name} speaker. You will be shown a written "
        "sentence and two candidate spoken-form normalizations. Answer with "
        "exactly one token: A, B, or NEITHER."
    )
    user_message = (
        f"Original: {original}\n\n"
        f"Candidate A: {normalized_a}\n"
        f"Candidate B: {normalized_b}\n\n"
        "Which candidate is the natural way a native speaker would read the "
        "original aloud? Respond with A, B, or NEITHER."
    )
    text = _generate_content(
        model=model,
        system_prompt=system_prompt,
        user_message=user_message,
        temperature=0.0,
        max_output_tokens=8,
    ).strip().upper()
    for token in ("NEITHER", "A", "B"):
        if token in text:
            return token
    return "NEITHER"


# ── Stage 3: phonemization gate ──────────────────────────────────────────────

def phonemize_gate(locale: str) -> dict[str, list[str]]:
    """Run every ICL+eval example through espeak-ng. Returns {'failed': [...]}"""
    rules = load_rules(locale)
    voice = rules.get("espeak_voice")
    failed: list[str] = []
    if not voice:
        logger.warning(f"No espeak_voice configured for {locale}; skipping gate")
        return {"failed": failed, "skipped": True}

    all_examples = load_icl_examples(locale, split=None)
    for ex in all_examples:
        ok, reason = phonemize_check(ex.normalized, voice)
        if not ok:
            failed.append(f"[{ex.category}/{ex.split}] {reason}: {ex.normalized[:80]}")
    return {"failed": failed, "skipped": False}


# ── Orchestration ────────────────────────────────────────────────────────────

@dataclass
class ValidationReport:
    locale: str
    generated_by: str
    cross_model_agreement: float
    n_cross_model_checks: int
    n_phonemize_failures: int
    status: str  # "auto-validated" | "partial" | "flagged"


def generate_icl(
    target_language: str,
    target_locale: str,
    meta_model: str = "gemini-2.5-pro",
    validator_model: str = "gemini-2.5-flash",
    reference_langs: list[str] | None = None,
    out_dir: Path | None = None,
    validate: bool = True,
) -> ValidationReport:
    """End-to-end: generate ICL for a new locale, validate it, emit a report.

    If `validate` is False, skips cross-model validation, phonemize gate, and
    back-translation — writes the artifacts with status="unvalidated".
    """
    data = call_meta_prompt(
        target_language=target_language,
        target_locale=target_locale,
        reference_langs=reference_langs,
        model=meta_model,
    )
    write_icl_artifacts(target_locale, data)

    if not validate:
        logger.info("Skipping validation (validate=False)")
        report = ValidationReport(
            locale=target_locale,
            generated_by=meta_model,
            cross_model_agreement=float("nan"),
            n_cross_model_checks=0,
            n_phonemize_failures=0,
            status="unvalidated",
        )
        _update_language_registry(target_locale, target_language, report, meta_model)
        return report

    logger.info(f"Running cross-model validation with {validator_model}...")
    checks = cross_model_validate(target_locale, validator_model=validator_model)
    agreement = agreement_rate(checks)
    logger.info(
        f"Cross-model agreement: {agreement:.2%} ({len(checks)} eval pairs)"
    )

    logger.info("Running phonemization gate...")
    phon = phonemize_gate(target_locale)
    n_phon_fail = len(phon["failed"])
    logger.info(f"Phonemization failures: {n_phon_fail}")

    cfg = _load_config()
    thresh_auto = cfg["validation"]["cross_model_agreement_auto"]
    thresh_partial = cfg["validation"]["cross_model_agreement_partial"]
    if agreement >= thresh_auto:
        status = "auto-validated"
    elif agreement >= thresh_partial:
        status = "partial"
    else:
        status = "flagged"

    report = ValidationReport(
        locale=target_locale,
        generated_by=meta_model,
        cross_model_agreement=agreement,
        n_cross_model_checks=len(checks),
        n_phonemize_failures=n_phon_fail,
        status=status,
    )

    # Persist report + update config
    out_dir = out_dir or (PROJECT_ROOT / "icl" / target_locale)
    out_dir = Path(out_dir)
    with open(out_dir / "validation_report.json", "w", encoding="utf-8") as f:
        json.dump({
            "report": asdict(report),
            "checks": [asdict(c) for c in checks],
            "phonemize": phon,
        }, f, ensure_ascii=False, indent=2)

    _update_language_registry(target_locale, target_language, report, meta_model)
    return report


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _update_language_registry(
    locale: str,
    language_name: str,
    report: ValidationReport,
    meta_model: str,
) -> None:
    """Append/update the language entry in config.yaml."""
    cfg = _load_config()
    cfg.setdefault("languages", {})
    cfg["languages"][locale] = {
        "status": report.status,
        "language_name": language_name,
        "generated_by": meta_model,
        "cross_model_agreement": round(report.cross_model_agreement, 4),
    }
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    logger.info(f"Updated config.yaml: {locale} → {report.status}")


def validate_icl(locale: str) -> ValidationReport:
    """Re-run validation on an already-generated (or seed) locale."""
    rules = load_rules(locale)
    checks = cross_model_validate(locale)
    agreement = agreement_rate(checks)
    phon = phonemize_gate(locale)

    cfg = _load_config()
    thresh_auto = cfg["validation"]["cross_model_agreement_auto"]
    thresh_partial = cfg["validation"]["cross_model_agreement_partial"]
    if agreement >= thresh_auto:
        status = "auto-validated"
    elif agreement >= thresh_partial:
        status = "partial"
    else:
        status = "flagged"

    return ValidationReport(
        locale=locale,
        generated_by=cfg.get("languages", {}).get(locale, {}).get("generated_by", "seed"),
        cross_model_agreement=agreement,
        n_cross_model_checks=len(checks),
        n_phonemize_failures=len(phon["failed"]),
        status=status,
    )
