"""Tests for the deterministic validation functions in llm_api_tn.validate."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_api_tn.batch import parse_out_lines  # noqa: E402
from llm_api_tn.validate import (  # noqa: E402
    check_length_ratio,
    check_line_count,
    compute_cer,
    compute_wer,
    residual_symbols,
    strip_preamble,
    validate_pair,
)


# ── strip_preamble ───────────────────────────────────────────────────────────

def test_strip_preamble_sure_prefix():
    text = "Sure! Here is the normalization:\nOUT: hello world"
    cleaned = strip_preamble(text)
    assert cleaned.startswith("OUT:")


def test_strip_preamble_no_preamble():
    text = "OUT: hello world"
    assert strip_preamble(text) == "OUT: hello world"


def test_strip_preamble_code_fence():
    text = "```\nOUT: foo\n```"
    cleaned = strip_preamble(text)
    assert "```" not in cleaned
    assert "OUT: foo" in cleaned


def test_strip_preamble_plain_text():
    text = "This is already the answer."
    assert strip_preamble(text).strip() == "This is already the answer."


# ── check_line_count ─────────────────────────────────────────────────────────

def test_check_line_count_match():
    assert check_line_count(["a", "b"], ["x", "y"]) is True


def test_check_line_count_mismatch():
    assert check_line_count(["a", "b"], ["x"]) is False


# ── check_length_ratio ───────────────────────────────────────────────────────

def test_length_ratio_within_bounds():
    assert check_length_ratio("hello", "hello world") is True


def test_length_ratio_too_long():
    assert check_length_ratio("hi", "hi " * 100) is False


def test_length_ratio_too_short():
    assert check_length_ratio("hello world this is a long input", "x") is False


def test_length_ratio_empty_original():
    assert check_length_ratio("", "") is True
    assert check_length_ratio("", "something") is False


# ── residual_symbols ────────────────────────────────────────────────────────

def test_residual_digits():
    syms = residual_symbols("I have 3 apples")
    assert "3" in syms


def test_residual_currency():
    syms = residual_symbols("twenty $ please")
    assert "$" in syms


def test_no_residuals():
    assert residual_symbols("hello world") == []


def test_residual_percent():
    assert "%" in residual_symbols("fifty %")


# ── residual_symbols mode awareness ─────────────────────────────────────────

def test_residual_mode_full_flags_operators():
    """Full mode flags digits AND operators like /, #, @, etc."""
    syms = residual_symbols("visit https://example.com/page", mode="full")
    assert "/" in syms
    assert "#" in residual_symbols("use #hashtag", mode="full")


def test_residual_mode_light_ignores_operators():
    """Light mode flags digits + currency + %, but not URL slashes or hashes."""
    # URL slashes should NOT be flagged in light mode
    syms = residual_symbols("see /path/to/file", mode="light")
    assert "/" not in syms
    # # is preserved in light mode (hashtags kept as-is)
    assert "#" not in residual_symbols("use #hashtag", mode="light")
    # But digits are still flagged
    assert "5" in residual_symbols("5 items", mode="light")
    # Currency and percent still flagged
    assert "$" in residual_symbols("cost $", mode="light")
    assert "%" in residual_symbols("fifty %", mode="light")


def test_residual_mode_lightest_only_digits():
    """Lightest mode flags ONLY digits — currency/%/operators all preserved."""
    # Only digits flagged
    assert "5" in residual_symbols("5 items", mode="lightest")
    # Currency, percent, operators are NOT flagged
    assert "$" not in residual_symbols("cost $", mode="lightest")
    assert "%" not in residual_symbols("fifty %", mode="lightest")
    assert "/" not in residual_symbols("a/b/c", mode="lightest")
    assert "#" not in residual_symbols("#tag", mode="lightest")


def test_validate_pair_respects_mode():
    """Lightest mode should NOT flag URLs as residual symbols."""
    from llm_api_tn.validate import validate_pair
    # In full mode, URL slashes trigger residual_symbols flag
    result_full = validate_pair(
        "See https://a.com/b.",
        "See https://a.com/b.",
        mode="full",
    )
    assert any("residual" in f for f in result_full.flags)
    # In lightest mode, URLs are preserved by design → no flag
    result_lightest = validate_pair(
        "See https://a.com/b.",
        "See https://a.com/b.",
        mode="lightest",
    )
    assert not any("residual" in f for f in result_lightest.flags)


# ── validate_pair ────────────────────────────────────────────────────────────

def test_validate_pair_clean():
    result = validate_pair("I have 3 apples.", "I have three apples.")
    assert result.ok
    assert result.flags == []


def test_validate_pair_with_residuals():
    result = validate_pair("I have 3 apples.", "I have 3 apples.")
    assert not result.ok
    assert any(f.startswith("residual_symbols") for f in result.flags)


def test_validate_pair_strips_preamble():
    result = validate_pair("I have 3 apples.", "Sure! OUT: I have three apples.")
    assert "OUT:" in result.cleaned or result.cleaned.startswith("I have three")


# ── parse_out_lines ──────────────────────────────────────────────────────────

def test_parse_out_lines_basic():
    text = "OUT: hello\nOUT: world"
    lines = parse_out_lines(text)
    assert lines == ["hello", "world"]


def test_parse_out_lines_mixed_case():
    text = "out: lower\nOUT: upper"
    lines = parse_out_lines(text)
    assert lines == ["lower", "upper"]


def test_parse_out_lines_no_markers():
    text = "plain line 1\nplain line 2"
    lines = parse_out_lines(text)
    assert lines == ["plain line 1", "plain line 2"]


def test_parse_out_lines_with_preamble():
    text = "Sure, here you go:\nOUT: apple\nOUT: banana"
    lines = parse_out_lines(text)
    # Preamble line is discarded when OUT: markers appear
    assert lines == ["apple", "banana"]


def test_parse_out_lines_echoed_in_lines():
    """Regression: some models echo the IN: lines between OUT: responses.

    Those IN: lines (and any other non-OUT lines) must be discarded — NOT
    appended to the previous OUT entry.
    """
    text = (
        "OUT: first normalized.\n"
        "IN: second input echoed by model\n"
        "OUT: second normalized.\n"
        "IN: third input echoed\n"
        "OUT: third normalized."
    )
    lines = parse_out_lines(text)
    assert lines == [
        "first normalized.",
        "second normalized.",
        "third normalized.",
    ]


# ── metrics ──────────────────────────────────────────────────────────────────

def test_wer_perfect():
    assert compute_wer(["hello world"], ["hello world"]) == 0.0


def test_wer_one_sub():
    # One substitution in one reference of length 2 → WER = 0.5
    wer = compute_wer(["hello there"], ["hello world"])
    assert 0.4 <= wer <= 0.6


def test_cer_perfect():
    assert compute_cer(["hello"], ["hello"]) == 0.0
