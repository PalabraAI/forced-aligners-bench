# llm_api_tn

Multilingual forward text normalization (written → spoken form) via the
Gemini API, following the PolyNorm paradigm (instruction prompt + curated
in-context examples per language).

Built for preparing TTS / ASR / forced-alignment training data across
20–30 languages with minimal per-language engineering.

## Modes

Three normalization intensities, selectable with `--mode`:

| Mode        | Behavior                                                                    | Use case                        |
| ----------- | --------------------------------------------------------------------------- | ------------------------------- |
| `full`      | Aggressive: expand digits, abbrevs, acronyms (letter-spaced), symbols       | TTS frontend targets            |
| `light`     | Digits + abbrevs + **dotted** acronyms; keep word-acronyms (NASA, ASUS)     | Balanced / general use          |
| `lightest`  | **Only** digits + word-abbrevs; keep ALL acronyms including dotted (U.S.)   | Forced-alignment targets        |

Per-language acronym keep/expand lists live in `icl/{locale}/rules.yaml` and
drive the `light` prompt.

## Project structure

```
llm_api_tn/
├── config.yaml                # models, batch params, language registry
├── .env.example               # GEMINI_API_KEY placeholder
├── prompts/
│   ├── system.txt             # full-mode system prompt
│   ├── system_light.txt       # light-mode system prompt
│   ├── system_lightest.txt    # lightest-mode system prompt
│   └── meta.txt               # meta-prompt for new-language ICL generation
├── icl/{locale}/              # per-locale ICL artifacts
│   ├── rules.yaml             # language-specific rules + acronym lists
│   └── examples.jsonl         # ICL (split=icl) + eval (split=eval) pairs
├── llm_api_tn/                # Python package
│   ├── prompt.py              # build_prompt(lang, sentences, mode)
│   ├── batch.py               # batch + parallel-sync Gemini calls
│   ├── validate.py            # runtime validation + WER/CER eval
│   └── generate_icl.py        # meta-prompt pipeline + cross-model validation
├── run.py                     # Typer CLI
├── build_seed_icl.py          # one-time: PolyNorm benchmark → seed ICL
├── add_acronym_lists.py       # patch rules.yaml with acronym keep/expand lists
├── generate_missing_icl.py    # batch-generate ICL for new locales
├── run_fleurs_test.py         # normalize all 10 FLEURS test splits
└── tests/test_validate.py
```

## CLI

```bash
# Set API key
cp .env.example .env && $EDITOR .env

# List registered languages
python run.py list-langs

# Normalize a text file (one sentence per line)
python run.py normalize --lang en-US \
    --input sentences.txt --output out.txt --mode light

# Evaluate on the eval holdout
python run.py evaluate --lang en-US

# Generate ICL for a new locale (meta-prompt → optional validation)
python run.py generate-icl --lang pl-PL --language-name Polish
python run.py generate-icl --lang pl-PL --language-name Polish --no-validate

# Normalize a FLEURS TSV (adds text_normalized_full as column 7)
python run.py normalize-fleurs --fleurs-locale en_us --split test --mode lightest
```

## Supported languages

8 seed locales from the PolyNorm benchmark (`apple/ml-speech-polynorm-bench`):
en-US, de-DE, fr-FR, es-MX, it-IT, lt-LT, ja-JP, zh-CN.

Additional locales can be added via `generate-icl`; no per-language engineering
required beyond optional human review.

## Bootstrapping

```bash
# Install deps
pip install google-genai pyyaml typer loguru jiwer

# Build seed ICL from PolyNorm benchmark (one-time)
git clone https://github.com/apple/ml-speech-polynorm-bench /tmp/polynorm
python build_seed_icl.py --polynorm-dir /tmp/polynorm/polynorm_bench

# Patch rules.yaml with per-language acronym lists
python add_acronym_lists.py
```

## Design doc

See `text-normalization-design-v2.md` for the full architecture rationale,
prompt layout, cost analysis, and validation pipeline.
