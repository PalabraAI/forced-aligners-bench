"""Deterministic output validation + evaluation metrics.

Covers section 9 (runtime validation) and section 10 (eval) of the design doc.

Validation checks are cheap, deterministic, and applied to every normalized
sentence. Failures are either auto-fixed (preamble stripping), flagged for
review, or trigger individual re-submission.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Mode = Literal["full", "light", "lightest"]

# ── Preamble detection ───────────────────────────────────────────────────────

# Common conversational preambles models emit before the actual output.
_PREAMBLE_PATTERNS = [
    r"^\s*(sure|certainly|of course|alright|okay|ok|absolutely|got it|understood|"
    r"here(?:'s| is|'s the| is the| are| are the)?|i'?ll|i will|i can|"
    r"let me|no problem|great|perfect)[,!.:\s].*?[:\n]",
    r"^\s*```[a-zA-Z]*\s*",  # code fences
    r"^\s*<[a-zA-Z/][^>]*>\s*",  # stray tags
]
_PREAMBLE_RE = re.compile(
    "|".join(_PREAMBLE_PATTERNS), re.IGNORECASE | re.DOTALL
)


def strip_preamble(text: str) -> str:
    """Remove conversational preambles/filler from the start of `text`."""
    text = text.strip()
    # Trailing code fences
    text = re.sub(r"\s*```\s*$", "", text)
    # Leading preamble, up to first OUT: line if present
    m = re.search(r"(?:^|\n)\s*OUT:", text)
    if m and m.start() > 0:
        # Drop anything before the first OUT:
        text = text[m.start():].lstrip("\n ")
    else:
        # Strip known preamble patterns
        text = _PREAMBLE_RE.sub("", text, count=1).lstrip()
    return text.strip()


# ── Structural checks ────────────────────────────────────────────────────────

def check_line_count(originals: list[str], normalized: list[str]) -> bool:
    """True iff input and output counts match."""
    return len(originals) == len(normalized)


def check_length_ratio(
    original: str,
    normalized: str,
    low: float = 0.5,
    high: float = 5.0,
) -> bool:
    """True iff len(norm)/len(orig) is within [low, high]. Empty originals pass iff norm is also empty."""
    if not original:
        return not normalized
    ratio = len(normalized) / len(original)
    return low <= ratio <= high


# Residual unexpanded material — mode-specific, because each mode has a
# different contract about what should be preserved vs expanded.
#
#   full:     digits + currency + percent + common operators ALL flagged
#   light:    digits + currency + percent flagged; operators kept (URLs, hashes, ops)
#   lightest: ONLY digits flagged; currency/percent/operators preserved by design
_RESIDUAL_RE_FULL = re.compile(
    r"[0-9]"               # digits should always be expanded
    r"|[$€£¥₽₹₩]"          # currency symbols
    r"|%"                  # percent sign
    r"|[@#&+=<>/\\~^*]"    # common unexpanded operators
)
_RESIDUAL_RE_LIGHT = re.compile(
    r"[0-9]"
    r"|[$€£¥₽₹₩]"
    r"|%"
)
_RESIDUAL_RE_LIGHTEST = re.compile(r"[0-9]")

_RESIDUAL_REGEXES: dict[str, re.Pattern] = {
    "full": _RESIDUAL_RE_FULL,
    "light": _RESIDUAL_RE_LIGHT,
    "lightest": _RESIDUAL_RE_LIGHTEST,
}


def residual_symbols(text: str, mode: Mode = "full") -> list[str]:
    """Return the individual residual tokens the given mode would flag.

    In "lightest" mode only true digits are flagged — URLs, hashes, and
    operators are preserved by design and should not generate noise flags.
    """
    regex = _RESIDUAL_REGEXES.get(mode, _RESIDUAL_RE_FULL)
    return regex.findall(text)


# ── Phonemization gate ───────────────────────────────────────────────────────

def phonemize_check(text: str, voice: str, timeout: float = 5.0) -> tuple[bool, str]:
    """Run espeak-ng -v {voice} --ipa -q "text" and return (ok, stderr_snippet).

    Returns (True, "") if espeak succeeds and produces non-empty IPA.
    Returns (False, reason) on any failure: missing binary, non-zero exit,
    language fallback warning, timeout, or empty IPA.
    """
    if not shutil.which("espeak-ng"):
        return False, "espeak-ng binary not found"
    try:
        proc = subprocess.run(
            ["espeak-ng", "-v", voice, "--ipa", "-q", text],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except OSError as e:
        return False, f"os_error: {e}"

    if proc.returncode != 0:
        return False, f"nonzero_exit: {proc.stderr.strip()[:200]}"
    if "fall back" in (proc.stderr or "").lower():
        return False, "language_fallback"
    if not proc.stdout.strip():
        return False, "empty_ipa"
    return True, ""


# ── Full validation ──────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    ok: bool
    cleaned: str
    flags: list[str] = field(default_factory=list)


def validate_pair(
    original: str,
    normalized: str,
    espeak_voice: str | None = None,
    length_ratio_min: float = 0.5,
    length_ratio_max: float = 5.0,
    phonemize: bool = False,
    mode: Mode = "full",
) -> ValidationResult:
    """Validate a single (original, normalized) pair.

    Applies: preamble strip, length ratio, residual symbols, optional phonemize.
    `flags` lists all issues detected (empty = clean).

    The `mode` parameter controls which residual tokens are flagged — see
    `residual_symbols` for details.
    """
    cleaned = strip_preamble(normalized)
    flags: list[str] = []

    if not check_length_ratio(original, cleaned, length_ratio_min, length_ratio_max):
        flags.append("length_ratio")

    residuals = residual_symbols(cleaned, mode=mode)
    if residuals:
        flags.append(f"residual_symbols:{''.join(sorted(set(residuals)))}")

    if phonemize and espeak_voice:
        ok, reason = phonemize_check(cleaned, espeak_voice)
        if not ok:
            flags.append(f"phonemize_fail:{reason}")

    return ValidationResult(ok=not flags, cleaned=cleaned, flags=flags)


# ── Evaluation metrics ───────────────────────────────────────────────────────

def compute_wer(predictions: list[str], references: list[str]) -> float:
    """Word Error Rate. Uses jiwer; falls back to a minimal Python impl if missing."""
    try:
        import jiwer  # type: ignore
        return float(jiwer.wer(references, predictions))
    except ImportError:
        return _edit_rate(predictions, references, tokenize=str.split)


def compute_cer(predictions: list[str], references: list[str]) -> float:
    """Character Error Rate. Uses jiwer's cer; falls back to a minimal impl."""
    try:
        import jiwer  # type: ignore
        return float(jiwer.cer(references, predictions))
    except ImportError:
        return _edit_rate(predictions, references, tokenize=list)


def _edit_rate(predictions, references, tokenize):
    """Minimal Levenshtein-based error rate over concatenated token streams."""
    total_ref = 0
    total_edits = 0
    for pred, ref in zip(predictions, references):
        pt, rt = tokenize(pred), tokenize(ref)
        total_ref += len(rt)
        total_edits += _levenshtein(pt, rt)
    return total_edits / max(total_ref, 1)


def _levenshtein(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            curr.append(min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + (ca != cb),  # substitution
            ))
        prev = curr
    return prev[-1]


@dataclass
class EvalReport:
    lang: str
    n: int
    wer: float
    cer: float
    exact_match_rate: float
    flag_rate: float
    residual_symbol_rate: float


def evaluate_holdout(
    lang: str,
    predictions: list[str],
    references: list[str],
    originals: list[str] | None = None,
    espeak_voice: str | None = None,
    mode: Mode = "full",
) -> EvalReport:
    """Compute WER/CER + qualitative flags over a holdout set.

    `predictions` and `references` must be the same length. If `originals` is
    provided, length-ratio flags are included; otherwise skipped.

    The `mode` parameter is forwarded to `validate_pair` / `residual_symbols`
    so that flag rates reflect the contract of the mode being evaluated.
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions ({len(predictions)}) and references ({len(references)}) "
            f"must have the same length"
        )

    wer = compute_wer(predictions, references)
    cer = compute_cer(predictions, references)
    exact = sum(p.strip() == r.strip() for p, r in zip(predictions, references))

    flagged = 0
    residual = 0
    for i, pred in enumerate(predictions):
        orig = originals[i] if originals else pred
        result = validate_pair(
            original=orig,
            normalized=pred,
            espeak_voice=espeak_voice,
            phonemize=False,
            mode=mode,
        )
        if result.flags:
            flagged += 1
        if residual_symbols(result.cleaned, mode=mode):
            residual += 1

    n = len(predictions)
    return EvalReport(
        lang=lang,
        n=n,
        wer=wer,
        cer=cer,
        exact_match_rate=exact / n if n else 0.0,
        flag_rate=flagged / n if n else 0.0,
        residual_symbol_rate=residual / n if n else 0.0,
    )
