#!/usr/bin/env python3
"""One-time script to build seed ICL artifacts from the PolyNorm benchmark.

Downloads apple/ml-speech-polynorm-bench and splits each language's data into
ICL examples (used in prompts) and eval pairs (holdout for testing).

Usage:
    python build_seed_icl.py --polynorm-dir /path/to/ml-speech-polynorm-bench/polynorm_bench
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

try:
    import typer
except ImportError:
    typer = None

# ── Category mapping: PolyNorm benchmark name → internal name ────────────────

CATEGORY_MAP: dict[str, str] = {
    # Core categories — benchmark names vary across languages (singular/plural)
    "Cardinal": "cardinal",
    "Cardinals": "cardinal",
    "Cardinal numbers": "cardinal",
    "Date": "date",
    "Dates": "date",
    "Decimal": "decimal",
    "Decimals": "decimal",
    "Decimal numbers": "decimal",
    "Ordinal": "ordinal",
    "Ordinals": "ordinal",
    "Ordinal numbers": "ordinal",
    "Fractions": "fraction",
    "Time": "time",
    "Times": "time",
    "Currency": "currency",
    "Currencies": "currency",
    "Unit": "unit",
    "Units": "unit",
    "Address": "address",
    "Initialism or Acronym": "acronym",
    "Initialisms or Acronyms": "acronym",
    "Phone Number": "telephone",
    "Phone Numbers": "telephone",
    "Phone numbers": "telephone",
    "Hashtag or Mention": "symbol",
    "Hashtags or Mentions": "symbol",
    "Abbreviation": "abbreviation",
    "Abbreviations": "abbreviation",
    "Roman Numeral": "roman_numeral",
    "Roman Numerals": "roman_numeral",
    "Sports score": "sports_score",
    "Sports Score": "sports_score",
    "Sports Scores": "sports_score",
    "Mathematical Expression": "mathematical_expression",
    "Mathematical Expressions": "mathematical_expression",
    "Chemical Formula": "chemical_formula",
    "Chemical Formulas": "chemical_formula",
    "URL or Email": "electronic",
    "URLs or Emails": "electronic",
    "URLs or emails": "electronic",
    "Websites": "electronic",
    "Version Number": "version_number",
    "Version Numbers": "version_number",
    "Geographic Coordinates": "geographic_coordinates",
    # Niche categories
    "ISBN": "isbn",
    "Biological Classification": "biological_classification",
    "Biological Classifications": "biological_classification",
    "Legal Reference": "legal_reference",
    "Legal References": "legal_reference",
    "Vehicle or Product Code": "vehicle_product_code",
    "Vehicle or Product Codes": "vehicle_product_code",
    "License Plate or Serial Numbers": "license_serial_number",
    "License Plates or Serial Numbers": "license_serial_number",
    "License Plate or Serial Number": "license_serial_number",
    "Musical Notation": "musical_notation",
    "Stock Ticker": "stock_ticker",
    "Stock Tickers": "stock_ticker",
}

CORE_CATEGORIES = {
    "cardinal", "date", "decimal", "ordinal", "fraction", "time",
    "currency", "unit", "address", "acronym", "telephone", "symbol",
    "abbreviation", "roman_numeral", "sports_score", "mathematical_expression",
    "chemical_formula", "electronic", "version_number", "geographic_coordinates",
}

NICHE_CATEGORIES = {
    "isbn", "biological_classification", "legal_reference",
    "vehicle_product_code", "license_serial_number", "musical_notation",
    "stock_ticker",
}

# ── Language-specific rules (hand-authored linguistic knowledge) ──────────────

LANGUAGE_RULES: dict[str, dict] = {
    "en-US": {
        "language_name": "American English",
        "locale_code": "en-US",
        "script": "Latin",
        "espeak_voice": "en-us",
        "rules": (
            "- Dates: MM/DD/YYYY or Month Day, Year "
            "(05/20/2023 → May twentieth twenty twenty three)\n"
            "- Decimal separator: period (3.5 → three point five)\n"
            "- Thousands separator: comma (1,000 → one thousand)\n"
            "- Currency: symbol before number ($20 → twenty dollars)\n"
            "- Ordinals: -th/-st/-nd/-rd suffix (1st → first, 2nd → second)\n"
            "- Time: 12-hour with AM/PM (3:30 PM → three thirty PM)\n"
            "- Phone numbers: digit groups "
            "(555-123-4567 → five five five one two three four five six seven)"
        ),
    },
    "de-DE": {
        "language_name": "German",
        "locale_code": "de-DE",
        "script": "Latin",
        "espeak_voice": "de",
        "rules": (
            "- Dates: DD.MM.YYYY → day month year "
            "(15.03.2024 → fünfzehnter März zweitausendvierundzwanzig)\n"
            "- Decimal separator: comma (3,5 → drei Komma fünf)\n"
            "- Thousands separator: period (1.000 → eintausend)\n"
            "- Currency: symbol after number (20 € → zwanzig Euro)\n"
            "- Compound numbers: ones before tens (21 → einundzwanzig)\n"
            "- Ordinals: inflected with -te/-ste suffix\n"
            "- Time: 24-hour common (15:30 → fünfzehn Uhr dreißig)"
        ),
    },
    "fr-FR": {
        "language_name": "French",
        "locale_code": "fr-FR",
        "script": "Latin",
        "espeak_voice": "fr",
        "rules": (
            "- Dates: DD/MM/YYYY → day month year "
            "(15/03/2024 → le quinze mars deux mille vingt-quatre)\n"
            "- Decimal separator: comma (3,5 → trois virgule cinq)\n"
            "- Thousands separator: space (1 000 → mille)\n"
            "- Currency: symbol after number (20 € → vingt euros)\n"
            "- Ordinals: -ième suffix, except premier/première for 1st\n"
            "- Time: 24-hour (15h30 → quinze heures trente)\n"
            "- Vigesimal numbers: 70 = soixante-dix, 80 = quatre-vingts, "
            "90 = quatre-vingt-dix"
        ),
    },
    "es-MX": {
        "language_name": "Mexican Spanish",
        "locale_code": "es-MX",
        "script": "Latin",
        "espeak_voice": "es-419",
        "rules": (
            "- Dates: DD/MM/YYYY → day de month de year "
            "(15/03/2024 → quince de marzo de dos mil veinticuatro)\n"
            "- Decimal separator: period (3.5 → tres punto cinco)\n"
            "- Thousands separator: comma (1,000 → mil)\n"
            "- Currency: symbol before number ($20 → veinte pesos)\n"
            "- Ordinals: -o/-a suffix with gender agreement (1° → primero)\n"
            "- Time: 12-hour common (3:30 PM → tres y media de la tarde)\n"
            "- Phone numbers: groups of 2-4 digits"
        ),
    },
    "it-IT": {
        "language_name": "Italian",
        "locale_code": "it-IT",
        "script": "Latin",
        "espeak_voice": "it",
        "rules": (
            "- Dates: DD/MM/YYYY → day month year "
            "(15/03/2024 → quindici marzo duemilaventiquattro)\n"
            "- Decimal separator: comma (3,5 → tre virgola cinque)\n"
            "- Thousands separator: period (1.000 → mille)\n"
            "- Currency: symbol after number (20 € → venti euro)\n"
            "- Ordinals: -esimo suffix (3° → terzo)\n"
            "- Time: 24-hour (15:30 → le quindici e trenta)\n"
            "- Articles with numbers: l'uno, il due, il tre..."
        ),
    },
    "lt-LT": {
        "language_name": "Lithuanian",
        "locale_code": "lt-LT",
        "script": "Latin",
        "espeak_voice": "lt",
        "rules": (
            "- Dates: YYYY-MM-DD or YYYY m. month d. "
            "(2024-03-15 → du tūkstančiai dvidešimt ketvirtų metų kovo "
            "penkiolikta diena)\n"
            "- Decimal separator: comma (3,5 → trys kablelis penki)\n"
            "- Thousands separator: space (1 000 → tūkstantis)\n"
            "- Currency: after number (20 € → dvidešimt eurų)\n"
            "- Numbers: highly inflected, case depends on syntactic role\n"
            "- Ordinals: inflected for gender, number, and case\n"
            "- Time: 24-hour (15:30 → penkiolika valandų trisdešimt minučių)"
        ),
    },
    "ja-JP": {
        "language_name": "Japanese",
        "locale_code": "ja-JP",
        "script": "CJK",
        "espeak_voice": "ja",
        "rules": (
            "- Dates: YYYY年MM月DD日 "
            "(2024年3月15日 → にせんにじゅうよねんさんがつじゅうごにち)\n"
            "- Decimal: period or 点 (3.5 → さんてんご)\n"
            "- Currency: ¥ or 円 (¥1000 → せんえん)\n"
            "- Counters: use appropriate counter suffix (本, 枚, 個, etc.)\n"
            "- Katakana: foreign loanwords remain in katakana\n"
            "- Large numbers: 万(10K), 億(100M), 兆(1T)\n"
            "- Time: 午前/午後 + hours + 時 + minutes + 分"
        ),
    },
    "zh-CN": {
        "language_name": "Mandarin Chinese",
        "locale_code": "zh-CN",
        "script": "CJK",
        "espeak_voice": "cmn",
        "rules": (
            "- Dates: YYYY年MM月DD日 (2024年3月15日 → 二零二四年三月十五日)\n"
            "- Decimal: period or 点 (3.5 → 三点五)\n"
            "- Currency: ¥ or 元 (¥100 → 一百元)\n"
            "- Large numbers: 万(10K), 亿(100M) system\n"
            "- Phone numbers: digit by digit "
            "(138-1234-5678 → 一三八一二三四五六七八)\n"
            "- Percentages: 百分之 before number (50% → 百分之五十)\n"
            "- Time: 上午/下午 + hours + 点 + minutes + 分"
        ),
    },
}

LOCALES = list(LANGUAGE_RULES.keys())

PROJECT_ROOT = Path(__file__).parent


def load_polynorm_language(polynorm_dir: Path, locale: str) -> list[dict]:
    """Load all examples for a locale from the PolyNorm benchmark."""
    fpath = polynorm_dir / locale / f"{locale}_groundtruth.jsonl"
    examples = []
    with open(fpath) as f:
        for line in f:
            raw = json.loads(line)
            internal_cat = CATEGORY_MAP.get(raw["category"])
            if internal_cat is None:
                print(f"  Warning: unmapped category '{raw['category']}' — skipping")
                continue
            examples.append({
                "category": internal_cat,
                "original": raw["original_text"],
                "normalized": raw["normalized_text"],
            })
    return examples


def split_icl_eval(examples: list[dict]) -> list[dict]:
    """Assign split=icl or split=eval based on category type and position."""
    by_category: dict[str, list[dict]] = {}
    for ex in examples:
        by_category.setdefault(ex["category"], []).append(ex)

    result = []
    for cat, cat_examples in by_category.items():
        if cat in CORE_CATEGORIES:
            n_icl = 3
        elif cat in NICHE_CATEGORIES:
            n_icl = 2
        else:
            n_icl = 2

        for i, ex in enumerate(cat_examples):
            result.append({
                "category": ex["category"],
                "split": "icl" if i < n_icl else "eval",
                "original": ex["original"],
                "normalized": ex["normalized"],
            })
    return result


def build_seed_data(polynorm_dir: Path) -> None:
    """Process all seed languages from PolyNorm benchmark."""
    polynorm_dir = Path(polynorm_dir)
    icl_dir = PROJECT_ROOT / "icl"

    for locale in LOCALES:
        print(f"Processing {locale}...")
        locale_dir = icl_dir / locale
        locale_dir.mkdir(parents=True, exist_ok=True)

        # Write rules.yaml
        rules_data = LANGUAGE_RULES[locale]
        with open(locale_dir / "rules.yaml", "w") as f:
            yaml.dump(rules_data, f, allow_unicode=True, default_flow_style=False,
                      sort_keys=False)

        # Load and split examples
        examples = load_polynorm_language(polynorm_dir, locale)
        split_examples = split_icl_eval(examples)

        # Write examples.jsonl
        with open(locale_dir / "examples.jsonl", "w") as f:
            for ex in split_examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

        n_icl = sum(1 for ex in split_examples if ex["split"] == "icl")
        n_eval = sum(1 for ex in split_examples if ex["split"] == "eval")
        print(f"  → {n_icl} ICL + {n_eval} eval examples")

    print("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build seed ICL from PolyNorm benchmark")
    parser.add_argument(
        "--polynorm-dir",
        type=Path,
        default=Path("/tmp/ml-speech-polynorm-bench/polynorm_bench"),
        help="Path to polynorm_bench/ directory",
    )
    args = parser.parse_args()
    build_seed_data(args.polynorm_dir)
