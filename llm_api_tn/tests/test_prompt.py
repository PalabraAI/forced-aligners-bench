"""Tests for prompt construction: mode selection, ICL filtering, acronym injection."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from llm_api_tn.prompt import (  # noqa: E402
    LIGHTEST_ICL_CATEGORIES,
    VALID_MODES,
    build_prompt,
    format_icl_block,
    load_icl_examples,
    load_rules,
    load_system_prompt,
)


# ── Mode validation ─────────────────────────────────────────────────────────

def test_valid_modes():
    assert VALID_MODES == ("full", "light", "lightest")


def test_load_system_prompt_invalid_mode():
    with pytest.raises(ValueError, match="Invalid mode"):
        load_system_prompt("en-US", mode="bogus")


def test_build_prompt_invalid_mode():
    with pytest.raises(ValueError, match="Invalid mode"):
        build_prompt("en-US", ["hello"], mode="bogus")


# ── Template selection ──────────────────────────────────────────────────────

def test_full_mode_uses_system_txt():
    """Full mode should NOT mention the light/lightest specialization."""
    prompt = load_system_prompt("en-US", mode="full")
    assert "LIGHT touch" not in prompt
    assert "MINIMAL touch" not in prompt


def test_light_mode_mentions_acronym_lists():
    prompt = load_system_prompt("en-US", mode="light")
    assert "LIGHT touch" in prompt
    # Acronym lists are injected into the light prompt
    assert "acronyms" in prompt.lower() or "AS WORDS" in prompt
    # At least one known as-word and one letter-by-letter entry
    assert "NASA" in prompt
    assert "FBI" in prompt


def test_lightest_mode_says_minimal():
    prompt = load_system_prompt("en-US", mode="lightest")
    assert "MINIMAL touch" in prompt
    # Lightest does not inject acronym lists — the template has no placeholder
    # for them, so the prompt should not contain a large comma-separated list
    # of acronyms. Just a spot check that it differs from light mode:
    light = load_system_prompt("en-US", mode="light")
    assert prompt != light


def test_rules_get_interpolated_into_all_modes():
    """Each mode's prompt should contain the language_name and a rules line."""
    for mode in VALID_MODES:
        p = load_system_prompt("en-US", mode=mode)
        assert "American English" in p
        assert "en-US" in p
        # One of the language-specific rules from the en-US rules.yaml
        assert "MM/DD/YYYY" in p or "three point five" in p or "Decimal" in p


# ── ICL filtering ───────────────────────────────────────────────────────────

def test_lightest_icl_filter_categories():
    """LIGHTEST_ICL_CATEGORIES should hold the digit/abbrev subset only."""
    # Must include core digit categories
    for cat in ("cardinal", "date", "time", "decimal", "abbreviation", "roman_numeral"):
        assert cat in LIGHTEST_ICL_CATEGORIES
    # Must NOT include acronym-expansion, symbols, or structure categories
    for cat in ("acronym", "symbol", "electronic", "chemical_formula",
                "mathematical_expression", "address"):
        assert cat not in LIGHTEST_ICL_CATEGORIES


def test_load_icl_filtered_by_category():
    cats = frozenset({"cardinal", "date"})
    examples = load_icl_examples("en-US", split="icl", categories=cats)
    assert len(examples) > 0
    for ex in examples:
        assert ex.category in cats


def test_load_icl_no_filter_returns_all_74():
    """en-US seed ICL has exactly 74 examples."""
    examples = load_icl_examples("en-US", split="icl")
    assert len(examples) == 74


def test_load_icl_eval_split():
    """en-US eval split has a non-trivial number of holdout pairs."""
    examples = load_icl_examples("en-US", split="eval")
    assert len(examples) > 100  # seed has ~466


# ── build_prompt end-to-end ─────────────────────────────────────────────────

def test_build_prompt_lightest_excludes_acronym_category():
    """Lightest-mode ICL block should NOT contain the '## Acronym' header."""
    _, user = build_prompt("en-US", ["hello"], mode="lightest")
    assert "## Acronym" not in user
    assert "## Symbol" not in user
    assert "## Electronic" not in user


def test_build_prompt_full_includes_acronym_category():
    """Full-mode ICL block SHOULD contain acronym examples."""
    _, user = build_prompt("en-US", ["hello"], mode="full")
    assert "## Acronym" in user


def test_build_prompt_light_includes_acronym_category():
    """Light-mode ICL block still contains all 74 ICL examples."""
    _, user = build_prompt("en-US", ["hello"], mode="light")
    assert "## Acronym" in user


def test_build_prompt_contains_input_lines():
    """User message should contain the input sentences as 'IN:' lines."""
    sentences = ["First sentence.", "Second sentence with 3 items."]
    _, user = build_prompt("en-US", sentences)
    for s in sentences:
        assert f"IN: {s}" in user


def test_build_prompt_returns_two_strings():
    system, user = build_prompt("en-US", ["hello world"])
    assert isinstance(system, str) and len(system) > 100
    assert isinstance(user, str) and len(user) > 100
    assert "IN: hello world" in user


# ── format_icl_block ────────────────────────────────────────────────────────

def test_format_icl_block_groups_by_category():
    from llm_api_tn.prompt import ICLExample
    examples = [
        ICLExample("cardinal", "icl", "1", "one"),
        ICLExample("date", "icl", "1/1/23", "January first twenty twenty three"),
        ICLExample("cardinal", "icl", "2", "two"),
    ]
    block = format_icl_block(examples)
    # Each category appears once as a header
    assert block.count("## Cardinal") == 1
    assert block.count("## Date") == 1
    # Both cardinal examples appear under the single header
    assert "IN: 1\nOUT: one" in block
    assert "IN: 2\nOUT: two" in block


# ── Rules loading ───────────────────────────────────────────────────────────

def test_rules_yaml_has_required_fields():
    """Every seed locale's rules.yaml has the core metadata fields."""
    for locale in ("en-US", "de-DE", "fr-FR", "ja-JP", "ru-RU"):
        rules = load_rules(locale)
        assert "language_name" in rules
        assert "locale_code" in rules
        assert "rules" in rules
        assert "espeak_voice" in rules


def test_acronym_lists_present_for_fleurs_languages():
    """FLEURS languages should have the acronym keep/expand lists populated."""
    for locale in ("en-US", "de-DE", "fr-FR", "ru-RU", "es-MX"):
        rules = load_rules(locale)
        assert "acronyms_as_words" in rules
        assert "acronyms_letter_by_letter" in rules
        assert len(rules["acronyms_as_words"]) > 0
        assert len(rules["acronyms_letter_by_letter"]) > 0
