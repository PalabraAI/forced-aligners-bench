# Text Normalization Service — Technical Design

**Status:** Draft v2  
**Author:** Ivan Yakovlev  
**Date:** April 2026  

---

## 1. Problem

Forward text normalization (written → spoken form) is a prerequisite for TTS, ASR training data preparation, and phonemization pipelines. Rule-based systems (WFST grammars, NeMo Text Processing) cover ~10 languages with high engineering cost per language and poor handling of contextual ambiguity. We need a general-purpose, multilingual TN module covering 20–30 languages with minimal per-language engineering effort.

## 2. Approach

LLM-based few-shot text normalization following the PolyNorm paradigm (Apple, EMNLP 2025 Industry Track). Core idea: structured instruction prompt + curated in-context learning (ICL) examples per language, submitted via Gemini Batch API.

**Reference results (PolyNorm paper, 8 languages):**

| Model | WER range |
|---|---|
| Production WFST baseline | 9.72% – 17.49% |
| GPT-4o-mini | 6.60% – 11.19% |
| GPT-4o | 4.17% – 7.88% |

## 3. Scope

- **Languages:** 8 seed (PolyNorm-Benchmark) + 10–20 generated
- **Throughput:** ~100K sentences (initial)
- **Priority:** Balance cost + coverage

## 4. Model Selection

**Primary: Gemini 2.5 Flash** via Gemini Developer API, batch mode.

| | Flash | Flash-Lite |
|---|---|---|
| Input (batch, 50% off) | $0.15/M tokens | $0.05/M tokens |
| Output (batch, 50% off) | $1.25/M tokens | $0.20/M tokens |

Start with Flash. Run a head-to-head on PolyNorm-Benchmark before considering Flash-Lite — if WER delta is <2% for relevant categories, switch to save ~3×.

**For meta-prompt ICL generation:** Gemini 2.5 Pro or Claude Opus (one-time, quality > cost).  
**For cross-model validation:** Claude Sonnet (independent model family avoids shared biases).

## 5. Prompt Design

### 5.1 Layout (Option A: Fixed Full Prompt)

At 100K sentences, the full ICL set costs ~$9 total in batch mode. No routing or category-adaptive logic — simplicity wins. Revisit at 1M+.

```
SYSTEM:
  [instruction prompt + language-specific rules]          ~200 tokens

USER:
  Here are examples of how text should be normalized
  in {language_name}:

  ## Numbers                                              ─┐
  IN: ...                                                  │
  OUT: ...                                                 │
  IN: ...                                                  │ ~3000 tokens
  OUT: ...                                                 │ (74 examples)
                                                           │
  ## Dates                                                 │
  IN: ...                                                  │
  OUT: ...                                                 │
  ...                                                     ─┘

  ---
  Now normalize the following:

  IN: {sentence_1}                                        ─┐
  IN: {sentence_2}                                         │ 5-10 sentences
  ...                                                      │ per request
  IN: {sentence_N}                                        ─┘
```

**Total per request:** ~3500–4000 input tokens, ~200–500 output tokens.  
**At 100K sentences / 10 per request = 10K requests → ~$9 in batch mode.**

### 5.2 ICL Example Budget

3 examples per core category (20) + 2 per niche category (7) = **74 examples total**.

Core (3 each): cardinal, date, decimal, ordinal, fraction, time, currency, unit, address, acronym, telephone, symbol, abbreviation, Roman numeral, sports score, mathematical expression, chemical formula, electronic (URL/email), version number, geographic coordinates.

Niche (2 each): ISBN, biological classification, legal reference, vehicle/product code, license/serial number, musical notation, stock ticker.

### 5.3 System Prompt Template (`prompts/system.txt`)

```
You are a text normalization engine for {language_name} ({locale_code}).
Convert written text into its fully spoken form, exactly as a native
speaker would read it aloud.

Rules:
- Expand ALL numbers, dates, currencies, units, abbreviations, symbols,
  and special characters into spoken word equivalents.
- Preserve original word order and sentence structure.
- Do NOT translate, paraphrase, summarize, or add any text.
- Do NOT add conversational filler or commentary.
- Output ONLY the normalized text.
- When ambiguous, use the most natural reading for the context.

{language_specific_rules}

Format: respond with one OUT: line per IN: line. Nothing else.
```

### 5.4 Language-Specific Rules (`icl/{locale}/rules.yaml`)

```yaml
language_name: German
locale_code: de-DE
script: Latin
espeak_voice: de
rules: |
  - Dates: DD.MM.YYYY → day month year (e.g., 15.03.2024 → fünfzehnter März zweitausendvierundzwanzig)
  - Decimal separator: comma (3,5 → drei Komma fünf)
  - Currency: symbol after number (20€ → zwanzig Euro)
  - Compound numbers: standard German (21 → einundzwanzig)
  - Ordinals: inflected with -te/-ste suffix
```

### 5.5 ICL Example Format (`icl/{locale}/examples.jsonl`)

```json
{"category": "cardinal", "split": "icl", "original": "Ich habe 3 Katzen.", "normalized": "Ich habe drei Katzen."}
{"category": "cardinal", "split": "eval", "original": "Es gibt 42 Teilnehmer.", "normalized": "Es gibt zweiundvierzig Teilnehmer."}
```

Single file per language. `split` field: `icl` (used in prompts) or `eval` (holdout for testing).

## 6. ICL Artifacts

### 6.1 Seed Languages

From `apple/ml-speech-polynorm-bench` — 540 (original, normalized) pairs per language × 8 languages × 27 categories. We split per category: 3 for ICL, remaining for eval.

| Locale | Language |
|---|---|
| en-US | American English |
| de-DE | German |
| fr-FR | French |
| es-MX | Mexican Spanish |
| it-IT | Italian |
| lt-LT | Lithuanian |
| ja-JP | Japanese |
| zh-CN | Mandarin Chinese |

**Note:** PolyNorm-Benchmark is the evaluation set, not Apple's actual ICL prompts (those aren't published). Our ICL examples are selected from the benchmark, with the remainder reserved for eval.

### 6.2 Meta-Prompt: New Language ICL Generation

For languages beyond the seed 8, a reasoning model generates the full ICL artifact (rules + examples + eval pairs) in one shot.

#### What the meta-prompt generates

Three outputs per language:

1. **`rules.yaml`** — language-specific rules block (date format, decimal separator, currency position, number system, morphological notes)
2. **ICL examples** — 3 per core category + 2 per niche = 74 examples
3. **Eval pairs** — 2 additional per category = 54 pairs (not shown during inference, used for validation)

#### Meta-prompt structure (`prompts/meta.txt`)

```
You are a linguistics expert creating text normalization data for TTS.

Below are complete ICL example sets for 4 reference languages. Each set
shows how written text is converted to its natural spoken form.

Your task: generate an equivalent set for {target_language} ({target_locale}).

Output format — return a single JSON object:
{
  "rules": { ... },          // rules.yaml content
  "examples": [ ... ],       // 74 ICL examples
  "eval": [ ... ]            // 54 eval pairs
}

Requirements:
- Each example: {"category": "...", "original": "...", "normalized": "..."}
- Culturally and linguistically natural for {target_language}
- Use locale-appropriate conventions
- Normalized form = exactly how a native speaker reads the original aloud
- If a category doesn't apply to {target_language}, include 1 example
  with a note explaining why and adapt to the closest equivalent

Reference languages:

=== ENGLISH (en-US) ===
Rules: {en_rules}
Examples (20 representative):
{en_examples}

=== GERMAN (de-DE) ===
Rules: {de_rules}
Examples (20 representative):
{de_examples}

=== JAPANESE (ja-JP) ===
Rules: {ja_rules}
Examples (20 representative):
{ja_examples}

=== FRENCH (fr-FR) ===
Rules: {fr_rules}
Examples (20 representative):
{fr_examples}
```

**Why these 4 reference languages:** English (baseline, analytic), German (inflected, compound numbers), Japanese (CJK, non-whitespace, katakana output), French (Romance, post-positioned currency, comma decimals). Covers the main axes of variation without blowing up context.

## 7. Automated ICL Validation Pipeline

For each auto-generated language, run a 3-stage validation before accepting into production. Goal: accept >90% agreement automatically, flag the rest.

### Stage 1: Cross-Model Check

Use the generated ICL examples as a prompt for a different model family (Claude Sonnet). Normalize the eval pairs. Compare outputs.

```
For each eval pair:
  1. Build prompt with generated ICL examples
  2. Send eval pair's "original" to Claude Sonnet
  3. Compare Sonnet's output to meta-generated "normalized"
  4. Score: exact match or WER < 5% = pass
```

**Threshold:** >90% agreement → auto-accept language. 70–90% → accept passing examples, drop failing ones. <70% → flag for human review.

### Stage 2: Back-Translation Check

For examples that disagree in Stage 1, ask a third model:

```
Is "{normalized}" the natural way a native {language} speaker
would read "{original}" aloud? Answer YES or NO with a brief
explanation if NO.
```

If back-translation confirms the meta-generated version, keep it. If it confirms the cross-model version, replace. If neither is confident, drop the example.

### Stage 3: Phonemization Gate

Run all normalized examples through espeak-ng (where supported):

```python
espeak-ng -v {voice} --ipa -q "{normalized}"
```

Failures (OOV markers, language fallback, timeout) → flag that example.

### Validation Status in Config

```yaml
# config.yaml (languages section)
languages:
  en-US:
    status: seed
  pl-PL:
    status: auto-validated
    generated_by: gemini-2.5-pro
    cross_model_agreement: 0.94
  ar-SA:
    status: flagged
    generated_by: gemini-2.5-pro
    cross_model_agreement: 0.71
```

## 8. Batch Inference Pipeline

### 8.1 JSONL Generation

Each line = one Gemini `GenerateContentRequest` containing 5–10 sentences:

```json
{
  "key": "en-US_batch001_chunk042",
  "request": {
    "contents": [
      {
        "role": "user",
        "parts": [{"text": "Here are examples...\n\n---\nNow normalize:\n\nIN: ...\nIN: ..."}]
      }
    ],
    "system_instruction": {
      "parts": [{"text": "You are a text normalization engine..."}]
    },
    "generation_config": {
      "temperature": 0.0,
      "max_output_tokens": 2048
    }
  }
}
```

### 8.2 Submit / Poll / Download

```python
client = genai.Client()  # API key from .env

uploaded = client.files.upload(file="batch_input.jsonl")
job = client.batches.create(
    model="gemini-2.5-flash",
    src=uploaded,
    config={"display_name": f"tn-{lang}-{run_id}"}
)

while job.state not in TERMINAL_STATES:
    time.sleep(30)
    job = client.batches.get(name=job.name)
```

### 8.3 Response Parsing

Extract `OUT:` lines from each response, align with input `IN:` lines by position. If line count mismatches, flag and re-submit those sentences individually.

## 9. Output Validation (Runtime)

Applied to every normalized sentence, zero LLM cost:

| Check | Logic | Action on failure |
|---|---|---|
| Preamble detection | regex for "Sure", "Here", "I'll", etc. | Strip and re-validate |
| Line count | IN count == OUT count | Re-submit individually |
| Length ratio | 0.5 < len(norm)/len(orig) < 5.0 | Flag for review |
| Residual symbols | digits or unexpanded symbols in output | Flag; optionally re-submit |
| Phonemization | espeak-ng produces clean IPA | Flag on failure |

## 10. Evaluation

Per-language qualification before production use:

1. Run eval holdout through the pipeline
2. Compute WER (or CER for CJK) + BLEU against expected normalizations
3. Target: **WER < 10%** (matches PolyNorm baseline-beating threshold)
4. Report residual symbol rate and flag rate

## 11. Project Structure

```
text-normalization/
│
├── .env                       # GEMINI_API_KEY, CLAUDE_API_KEY
├── config.yaml                # model IDs, batch params, language registry
│
├── prompts/
│   ├── system.txt             # instruction template
│   └── meta.txt               # meta-prompt for new language generation
│
├── icl/                       # one dir per locale, version-controlled
│   ├── en-US/
│   │   ├── rules.yaml         # language-specific rules
│   │   └── examples.jsonl     # ICL + eval pairs (split field)
│   ├── de-DE/
│   │   └── ...
│   └── ...
│
├── tn/
│   ├── prompt.py              # build_prompt(lang, sentences) → full prompt
│   ├── batch.py               # JSONL build, Gemini submit/poll/download, parse
│   ├── validate.py            # deterministic filters + phonemize check + eval
│   └── generate_icl.py        # meta-prompt generation + cross-model validation
│
├── run.py                     # CLI: normalize / evaluate / generate-icl
└── tests/
    └── test_validate.py
```

### CLI Interface

```bash
# Normalize a file
python run.py normalize --lang en-US --input sentences.txt --output normalized.txt

# Generate ICL for a new language
python run.py generate-icl --lang pl-PL

# Evaluate against holdout
python run.py evaluate --lang en-US
```

## 12. Cost Estimate

**100K sentences, 20 languages:**

| Component | Estimate |
|---|---|
| Gemini 2.5 Flash batch (100K sentences) | ~$9 |
| Meta-prompt generation (12 new languages) | ~$5 |
| Cross-model validation (12 × Claude Sonnet) | ~$3 |
| **Total (fully automated)** | **~$17** |
| Optional: native speaker spot-check (12 langs × 15min × $50/h) | +$150 |

Compare: WFST grammar engineering for 12 languages ≈ 6 person-months.

## 13. Open Questions

1. **Flash vs. Flash-Lite:** head-to-head benchmark needed before committing
2. **ICL versioning:** how to handle updates when normalization conventions change?
3. **Context caching:** not needed at 100K; revisit if scaling to 1M+
4. **Self-consistency voting:** reserved for new-language qualification runs, not bulk production — 5× cost not justified at current quality levels
