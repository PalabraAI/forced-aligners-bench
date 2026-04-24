"""Prompt construction for text normalization requests.

Loads the system prompt template, per-language rules, and per-language ICL
examples, and assembles them into the `(system_prompt, user_message)` pair
that is sent to Gemini.

Supports three normalization modes:
  - "full":     aggressive; expand everything (current seed behavior)
  - "light":    digits + abbrevs + dotted acronyms; keep word-acronyms
  - "lightest": ONLY digits + word-abbrevs; keep ALL acronyms (even dotted)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

Mode = Literal["full", "light", "lightest"]
VALID_MODES: tuple[Mode, ...] = ("full", "light", "lightest")

# For "lightest" mode, restrict ICL examples to categories whose normalization
# is strictly digit-expansion or word-abbreviation (keep everything else).
LIGHTEST_ICL_CATEGORIES: frozenset[str] = frozenset({
    "cardinal", "date", "time", "decimal", "fraction",
    "currency", "unit", "ordinal", "version_number", "telephone",
    "isbn", "abbreviation", "roman_numeral", "geographic_coordinates",
    "sports_score",  # scores have digits — should be expanded
})

_TEMPLATE_FILE: dict[Mode, str] = {
    "full": "system.txt",
    "light": "system_light.txt",
    "lightest": "system_lightest.txt",
}


@dataclass(frozen=True)
class ICLExample:
    category: str
    split: str  # "icl" or "eval"
    original: str
    normalized: str


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_rules(lang: str, project_root: Path = PROJECT_ROOT) -> dict:
    """Load rules.yaml for a locale."""
    rules_path = project_root / "icl" / lang / "rules.yaml"
    with open(rules_path) as f:
        return yaml.safe_load(f)


def _format_acronym_list(items: list[str] | None) -> str:
    if not items:
        return "(none specified — use general judgement)"
    return ", ".join(items)


def load_system_prompt(
    lang: str,
    mode: Mode = "full",
    project_root: Path = PROJECT_ROOT,
) -> str:
    """Render the system prompt by merging the template with language rules."""
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; must be one of {VALID_MODES}")
    template = (project_root / "prompts" / _TEMPLATE_FILE[mode]).read_text()
    rules = load_rules(lang, project_root)

    kwargs: dict[str, str] = {
        "language_name": rules["language_name"],
        "locale_code": rules["locale_code"],
        "language_specific_rules": rules["rules"].rstrip(),
    }
    if mode == "light":
        kwargs["acronyms_as_words"] = _format_acronym_list(rules.get("acronyms_as_words"))
        kwargs["acronyms_letter_by_letter"] = _format_acronym_list(
            rules.get("acronyms_letter_by_letter")
        )
    return template.format(**kwargs)


def load_icl_examples(
    lang: str,
    split: str | None = "icl",
    project_root: Path = PROJECT_ROOT,
    categories: frozenset[str] | None = None,
) -> list[ICLExample]:
    """Load examples for a locale, optionally filtered by split and/or category."""
    examples_path = project_root / "icl" / lang / "examples.jsonl"
    out: list[ICLExample] = []
    with open(examples_path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if split is not None and d["split"] != split:
                continue
            if categories is not None and d["category"] not in categories:
                continue
            out.append(ICLExample(
                category=d["category"],
                split=d["split"],
                original=d["original"],
                normalized=d["normalized"],
            ))
    return out


# ── Formatting ────────────────────────────────────────────────────────────────

def _format_category_title(category: str) -> str:
    """acronym → Acronym; mathematical_expression → Mathematical Expression."""
    return category.replace("_", " ").title()


def format_icl_block(examples: list[ICLExample]) -> str:
    """Group examples by category and render as '## Category\\nIN: ...\\nOUT: ...' blocks."""
    # Preserve first-seen order of categories
    by_category: dict[str, list[ICLExample]] = {}
    for ex in examples:
        by_category.setdefault(ex.category, []).append(ex)

    sections = []
    for category, cat_examples in by_category.items():
        lines = [f"## {_format_category_title(category)}"]
        for ex in cat_examples:
            lines.append(f"IN: {ex.original}")
            lines.append(f"OUT: {ex.normalized}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def build_prompt(
    lang: str,
    sentences: list[str],
    project_root: Path = PROJECT_ROOT,
    mode: Mode = "full",
) -> tuple[str, str]:
    """Build (system_prompt, user_message) for a batch of sentences.

    In "lightest" mode, the ICL block is filtered to categories whose
    normalization is digit-expansion or word-abbreviation only — so the
    model doesn't see (and thus doesn't pattern-match off of) acronym
    letter-spacing examples.
    """
    if mode not in VALID_MODES:
        raise ValueError(f"Invalid mode {mode!r}; must be one of {VALID_MODES}")

    rules = load_rules(lang, project_root)
    system = load_system_prompt(lang, mode=mode, project_root=project_root)

    icl_filter = LIGHTEST_ICL_CATEGORIES if mode == "lightest" else None
    icl = load_icl_examples(
        lang, split="icl", project_root=project_root, categories=icl_filter,
    )
    icl_block = format_icl_block(icl)

    input_lines = "\n".join(f"IN: {s}" for s in sentences)
    user_message = (
        f"Here are examples of how text should be normalized "
        f"in {rules['language_name']}:\n\n"
        f"{icl_block}\n\n"
        f"---\n"
        f"Now normalize the following:\n\n"
        f"{input_lines}"
    )
    return system, user_message
