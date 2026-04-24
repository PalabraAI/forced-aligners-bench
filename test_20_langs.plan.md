# Plan: Seamless-aligner benchmark on 13 FLEURS languages with text normalization

## Context

`test_20_langs.md` defines three coupled tasks. The larger purpose: **FLEURS ground-truth transcripts are in text form (e.g. "2025") while Whisper re-transcription outputs spoken form (e.g. "twenty twenty five"), which inflates WER and obscures real aligner quality differences.** Adding LLM text normalization (lightest mode) to the data-prep step closes that gap, then benchmarking seamless across 13 additional FLEURS languages expands coverage beyond the current 5 (en/es/fr/ru/ko).

**User-locked decisions (from Q&A):**

1. Language scope: the 16 listed minus 3 unsupported by seamless (hu, he, kk) → **13 langs**: pt, nl, pl, uk, ro, vi, fi, sv, da, cs, sk, tr, id.
2. Provider: **Gemini-only** (`llm_api_tn` is Gemini-only; no Speechmatics).
3. ICL: **generate for every missing locale** (9 new + ko = 10 total).
4. Normalization: **at data-prep time** inside `load_fleurs.py`. Overwrite `transcription` with normalized; preserve original as `transcription_raw`.
5. Vendoring: **top-level** `aligners_bench/llm_api_tn/`.
6. Scope: **normalize all 18** (existing 5 + new 13).
7. Hyp-side WER: **keep jiwer-only** (no llm normalization on Whisper output).

## Task 1 — Document seamless language count

**File:** `aligners/seamless/README.md`

Add a "Supported languages" section listing the 38 ISO-639-3 codes defined in `seamless_unity_aligner/deps/seamless_communication/cards/nar_t2u_aligner.yaml` (lines 13–52, `unit_langs:` field):

`arb, ben, cat, ces, cmn, cym, dan, deu, eng, est, fin, fra, hin, ind, ita, jpn, kan, kor, mlt, nld, pes, pol, por, ron, rus, slk, spa, swe, swh, tam, tel, tgl, tha, tur, ukr, urd, uzn, vie`

Cite the yaml file path as source of truth so future edits update one place.

## Task 2 — Vendor `llm_api_tn` and wire into dataprep

### 2a. Copy the package

```bash
cp -r /mnt/diarnfs/code/data_pipes/audio_data_pipeline/processors/llm_api_tn \
      /mnt/diarnfs/code/aligners_bench/llm_api_tn
rm -rf /mnt/diarnfs/code/aligners_bench/llm_api_tn/.git  # if present
```

Package layout after copy: `/mnt/diarnfs/code/aligners_bench/llm_api_tn/llm_api_tn/__init__.py` (inner pkg) + `run.py` (CLI) + `pyproject.toml` + `config.yaml` + `icl/` + `prompts/` + `tests/`.

### 2b. Install as a package

Extend `/mnt/diarnfs/code/aligners_bench/pyproject.toml` (hatchling):

- Add `"llm_api_tn"` to the packages list (sibling of `aligners/`, `dataprep/`).
- Add runtime deps: `google-genai>=1.0.0`, `pyyaml>=6.0`, `typer>=0.9.0`, `loguru>=0.7.0`. (`jiwer` already present.)

Verification: `python -c "from llm_api_tn import normalize_sync; print('ok')"` from repo root.

### 2c. `.env.example` + `.gitignore`

Create `/mnt/diarnfs/code/aligners_bench/.env.example`:

```
GEMINI_API_KEY=
```

Verify `.env` is already in `.gitignore` (the Plan-agent exploration confirmed it is). If not, add it.

### 2d. Locale mapping

Add a module-level constant in `dataprep/load_fleurs.py`:

```python
WHISPER_TO_BCP47_TN = {
    "en": "en-US", "es": "es-MX", "ru": "ru-RU", "fr": "fr-FR", "ko": "ko-KR",
    "pt": "pt-BR", "nl": "nl-NL", "pl": "pl-PL", "tr": "tr-TR",
    "uk": "uk-UA", "ro": "ro-RO", "vi": "vi-VN", "fi": "fi-FI",
    "sv": "sv-SE", "da": "da-DK", "cs": "cs-CZ", "sk": "sk-SK", "id": "id-ID",
}
```

### 2e. Inject normalization in `dataprep/load_fleurs.py`

Insertion point: **after `df["whisper_code"] = whisper_code` (≈ line 303) and before `meta_out = out_root / "meta.csv"` (≈ line 307)** in `reorganize_to_final`. One batched Gemini call per (language, partition):

```python
df["transcription_raw"] = df["transcription"]
bcp47 = WHISPER_TO_BCP47_TN.get(whisper_code)
icl_dir = Path(__file__).resolve().parents[1] / "llm_api_tn" / "icl" / (bcp47 or "")
if bcp47 and icl_dir.exists() and os.environ.get("GEMINI_API_KEY"):
    from llm_api_tn import normalize_sync
    from llm_api_tn.batch import flatten_sync_results
    sentences = df["transcription"].tolist()
    results = normalize_sync(lang=bcp47, sentences=sentences, mode="lightest")
    _orig, normalized, _flags = flatten_sync_results(results)
    assert len(normalized) == len(df), f"TN count mismatch for {whisper_code}"
    df["transcription"] = [n if n else o for n, o in zip(normalized, sentences)]
else:
    logger.warning(f"[{whisper_code}] skipping TN (no ICL or no GEMINI_API_KEY)")
```

**Safety**: if TN skipped, `transcription_raw == transcription`; downstream is unchanged. Assertion fails loudly on count mismatch.

### 2f. Generate ICL for 10 missing locales

One-time prerequisite. Run from `aligners_bench/llm_api_tn/` with `GEMINI_API_KEY` set:

```bash
for spec in "uk-UA Ukrainian" "ro-RO Romanian" "vi-VN Vietnamese" \
            "fi-FI Finnish"    "sv-SE Swedish"  "da-DK Danish"      \
            "cs-CZ Czech"      "sk-SK Slovak"   "id-ID Indonesian"  \
            "ko-KR Korean"; do
    lang=${spec% *}; name=${spec#* }
    python run.py generate-icl --lang "$lang" --language-name "$name"
done
```

Outputs land in `llm_api_tn/icl/{locale}/{rules.yaml,examples.jsonl}`. Commit these so the benchmark is reproducible without repeat API calls. Encode the above as a new `setup_icl.sh` at repo root.

### 2g. Root `README.md` updates

- Under "Download data" (~line 54): brief block stating LLM text normalization (lightest mode) is applied to FLEURS transcripts at data-prep time; `transcription` is normalized, `transcription_raw` preserves original; requires `GEMINI_API_KEY` in `.env`; once-per-locale ICL generation is a prerequisite (point to `setup_icl.sh`).
- New "Benchmark languages" section: the 13 newly tested langs + link to `aligners/seamless/README.md` for the full 38-language seamless support list.

## Task 3 — Run seamless benchmark on 13 languages

### 3a. Extend `get_data.sh`

Replace the current language list (`en es ru fr ko`) with all 18: `en es ru fr ko pt nl pl uk ro vi fi sv da cs sk tr id`. Cached audio is not re-downloaded; only new ones fetch. Re-runs produce normalized `meta.csv` for every language.

### 3b. Run data-prep (writes normalized `meta.csv` for all 18)

```bash
bash get_data.sh   # reuses cached audio; rewrites meta.csv with normalized + _raw columns
```

### 3c. Extract seamless alignment on the 13 new langs

Add `run_aligners_seamless13.sh` (new file — leaves existing `run_aligners.sh` untouched):

```bash
#!/usr/bin/env bash
set -euo pipefail
for lang in pt nl pl uk ro vi fi sv da cs sk tr id; do
    python extract_alignment.py cache/data/fleurs/$lang/test/meta.csv \
        -a seamless -l $lang -g 0 -g 1 -p 3
done
```

(GPU/proc counts to be adjusted by the user.)

**Do NOT re-extract qwen3/whisperx on any language** — user-explicit scope. Existing en/es/fr/ru/ko non-seamless CSVs stay in place; they are internally consistent because `bench_alignment.py` reads `transcription` from each `meta.{aligner}.csv` (snapshot at extract time), not from `meta.csv`.

### 3d. Benchmark (no `--strict` for new 13)

Add `run_transcribe_seamless13.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
for lang in pt nl pl uk ro vi fi sv da cs sk tr id; do
    python bench_alignment.py cache/data/fleurs/$lang/test/ \
        -s "1,-1" -l $lang --batch-size 64 --filter-perfect
done
```

`--strict` is dropped because only seamless has alignments for these languages (strict = intersection across aligners). `bench_alignment.py` already picks up only the present `meta.seamless.csv` (auto-discovery via `ALIGNER_TYPES`).

### 3e. Aggregate results

Add a small `aggregate_results.py` that reads `cache/data/fleurs/*/test/bench_results*.csv`, computes mean WER per (language, aligner, slice), and writes a markdown table to `RESULTS_13LANGS.md` at repo root. Link from main README.

## Critical files to create or edit

| File | Action |
|---|---|
| `aligners/seamless/README.md` | Add "Supported languages" section (38 codes) |
| `llm_api_tn/` (entire subtree) | New — copy from data_pipes |
| `pyproject.toml` | Add `llm_api_tn` package + deps |
| `.env.example` | New — `GEMINI_API_KEY=` |
| `setup_icl.sh` | New — one-time ICL generation |
| `dataprep/load_fleurs.py` | Inject TN call + locale map + `transcription_raw` |
| `get_data.sh` | Expand language list to 18 |
| `run_aligners_seamless13.sh` | New — seamless-only extraction on 13 |
| `run_transcribe_seamless13.sh` | New — benchmark seamless on 13 |
| `aggregate_results.py` | New — build `RESULTS_13LANGS.md` |
| `README.md` | TN section + 13-lang benchmark pointer |
| `RESULTS_13LANGS.md` | New (generated) — per-language WER table |

## Reuse (no new code needed)

- `llm_api_tn.normalize_sync` + `llm_api_tn.batch.flatten_sync_results` — public API.
- `llm_api_tn/run.py generate-icl` — for ICL bootstrapping.
- `dataprep/load_fleurs.py::reorganize_to_final` — existing data-prep entry; we inject one block.
- `extract_alignment.py` + `ALIGNER_REGISTRY["seamless"]` — unchanged.
- `bench_alignment.py` + auto-discovery of `meta.{aligner}.csv` — unchanged.

## Out of scope (explicit non-goals)

- Do **not** re-extract qwen3 / whisperx for any language.
- Do **not** modify `bench_alignment.py`'s jiwer pipeline or its `--strict` logic.
- Do **not** run `--strict` on the 13 new languages.
- Do **not** add Speechmatics (not supported by `llm_api_tn`).
- Do **not** add Hungarian / Hebrew / Kazakh (seamless unsupported).
- Do **not** commit `.env`; only `.env.example`.
- Do **not** touch `aligners/seamless/seamless_unity_aligner/deps/` (vendored, licensed scope).

## Risks & mitigations

- **Gemini quota during data-prep**: fold the TN call into a cached sidecar (optional enhancement; not blocking). Without a cache, re-runs re-call Gemini.
- **Count mismatch in TN output**: assertion guards it; on failure, log and keep raw (do not corrupt).
- **Missing ICL locale**: guarded by `icl_dir.exists()`; warns and skips TN for that language.
- **Stale non-seamless CSVs for en/es/fr/ru/ko**: they already snapshot raw transcription inside `meta.{aligner}.csv`, and `bench_alignment.py` reads them directly — so `--strict` across aligners on the old 5 still works without re-extraction. Flag this behavior in the README so a reader knows the old-5 numbers are pre-normalization.
- **Korean ICL quality**: Korean is in our list but has no existing ICL; the generate-icl step produces it via gemini-2.5-pro. If quality looks off, we can regenerate with more examples; not blocking.

## Verification

1. **Import smoke:** `python -c "from llm_api_tn import normalize_sync; print('ok')"` from repo root.
2. **Dataprep one language:** run `get_data.sh` for `pt` only; open `cache/data/fleurs/pt/test/meta.csv` — verify `transcription` has spelled-out numbers and `transcription_raw` has the original text form.
3. **Extract one language:** `python extract_alignment.py cache/data/fleurs/pt/test/meta.csv -a seamless -l pt -g 0` — exits 0 and writes `meta.seamless.csv` with an `alignment` JSON column.
4. **Bench one language:** `python bench_alignment.py cache/data/fleurs/pt/test/ -s "1,-1" -l pt --filter-perfect` — writes `bench_results.filtered.csv`; inspect that mean WER is plausible (<0.3 for seamless on pt).
5. **Cross-check old 5:** `git diff cache/data/fleurs/en/test/meta.seamless.csv` — no diff (not re-extracted).
6. **ICL coverage:** `ls llm_api_tn/icl/` shows directories for all 18 BCP-47 locales.
7. **Seamless README:** renders a 38-code list with yaml source citation.
8. **Aggregate:** `RESULTS_13LANGS.md` contains a table with 13 rows, each with a WER number and utterance count.
