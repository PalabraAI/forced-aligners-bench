#!/usr/bin/env python3
"""
Download FLEURS dataset for specified languages and partitions.
Uses Whisper language codes as the primary interface, maps to FLEURS codes internally.

Usage:
    python load_fleurs.py --output_dir ./data --languages en es --partitions dev test
    python load_fleurs.py --output_dir ./data --languages all --partitions dev
    python load_fleurs.py --output_dir ./data --languages en fr de --partitions all

Output structure:
    <output_dir>/fleurs/<whisper_code>/<partition>/meta.csv
    <output_dir>/fleurs/<whisper_code>/<partition>/wavs/...
"""
import os
import sys
import json
import argparse
import shutil
import numpy as np
import pandas as pd
import soundfile as sf
from pathlib import Path
from typing import List, Dict, Tuple
from collections import OrderedDict

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dataprep.utils.load_hf import (
    make_url,
    get_files_hf_dataset,
    download_and_extract_if_needed,
)
from dataprep.transcript_norm import normalize_for_alignment

# ---------------------------------------------------------------------------
# Language mapping via language_maps_unified.json
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent


def load_language_maps(path: Path | None = None) -> dict:
    fp = path or (SCRIPT_DIR / 'utils' / "lang_remap.json")
    if not fp.exists():
        raise FileNotFoundError(
            f"language_maps_unified.json not found at {fp}\n"
            "Place it next to this script or pass --language_maps_path"
        )
    return json.loads(fp.read_text())


def build_whisper_to_fleurs(language_maps: dict) -> Dict[str, str]:
    """Build whisper_code -> fleurs_code mapping using language name as bridge."""
    fleurs_map = language_maps["fleurs"]  # fleurs_code -> language_name
    # Reverse: language_name_lower -> fleurs_code
    name_to_fleurs = {v.lower(): k for k, v in fleurs_map.items()}

    # Whisper language codes (from openai/whisper tokenizer)
    _WHISPER_LANGUAGES = {
        "en": "English", "zh": "Chinese", "de": "German", "es": "Spanish",
        "ru": "Russian", "ko": "Korean", "fr": "French", "ja": "Japanese",
        "pt": "Portuguese", "tr": "Turkish", "pl": "Polish", "ca": "Catalan",
        "nl": "Dutch", "ar": "Arabic", "sv": "Swedish", "it": "Italian",
        "id": "Indonesian", "hi": "Hindi", "fi": "Finnish", "vi": "Vietnamese",
        "he": "Hebrew", "uk": "Ukrainian", "el": "Greek", "ms": "Malay",
        "cs": "Czech", "ro": "Romanian", "da": "Danish", "hu": "Hungarian",
        "ta": "Tamil", "no": "Norwegian Bokmål", "th": "Thai", "ur": "Urdu",
        "hr": "Croatian", "bg": "Bulgarian", "lt": "Lithuanian", "la": "Latin",
        "mi": "Maori", "ml": "Malayalam", "cy": "Welsh", "sk": "Slovak",
        "te": "Telugu", "fa": "Persian", "lv": "Latvian", "bn": "Bengali",
        "sr": "Serbian", "az": "Azerbaijani", "sl": "Slovenian", "kn": "Kannada",
        "et": "Estonian", "mk": "Macedonian", "br": "Breton", "eu": "Basque",
        "is": "Icelandic", "hy": "Armenian", "ne": "Nepali", "mn": "Mongolian",
        "bs": "Bosnian", "kk": "Kazakh", "sq": "Albanian", "sw": "Swahili",
        "gl": "Galician", "mr": "Marathi", "pa": "Punjabi", "si": "Sinhala",
        "km": "Khmer", "sn": "Shona", "yo": "Yoruba", "so": "Somali",
        "af": "Afrikaans", "oc": "Occitan", "ka": "Georgian", "be": "Belarusian",
        "tg": "Tajik", "sd": "Sindhi", "gu": "Gujarati", "am": "Amharic",
        "yi": "Yiddish", "lo": "Lao", "uz": "Uzbek", "fo": "Faroese",
        "ht": "Haitian Creole", "ps": "Pashto", "tk": "Turkmen", "nn": "Nynorsk",
        "mt": "Maltese", "sa": "Sanskrit", "lb": "Luxembourgish", "my": "Burmese",
        "bo": "Tibetan", "tl": "Tagalog", "mg": "Malagasy", "as": "Assamese",
        "tt": "Tatar", "haw": "Hawaiian", "ln": "Lingala", "ha": "Hausa",
        "ba": "Bashkir", "jw": "Javanese", "su": "Sundanese", "yue": "Cantonese",
    }

    mapping = {}
    for w_code, w_name in _WHISPER_LANGUAGES.items():
        fleurs_code = name_to_fleurs.get(w_name.lower())
        if fleurs_code:
            mapping[w_code] = fleurs_code
    return mapping


def get_available_languages(language_maps: dict) -> Tuple[Dict[str, str], List[str]]:
    """Returns (whisper_to_fleurs mapping, sorted list of available whisper codes)."""
    w2f = build_whisper_to_fleurs(language_maps)
    return w2f, sorted(w2f.keys())


# ---------------------------------------------------------------------------
# FLEURS metadata constants (for parsing .tsv files)
# ---------------------------------------------------------------------------

FLEURS_DATASET_ID = "google/fleurs"

_FLEURS_LANG_TO_ID = OrderedDict([
    ("Afrikaans", "af"), ("Amharic", "am"), ("Arabic", "ar"), ("Armenian", "hy"),
    ("Assamese", "as"), ("Asturian", "ast"), ("Azerbaijani", "az"), ("Belarusian", "be"),
    ("Bengali", "bn"), ("Bosnian", "bs"), ("Bulgarian", "bg"), ("Burmese", "my"),
    ("Catalan", "ca"), ("Cebuano", "ceb"), ("Mandarin Chinese", "cmn_hans"),
    ("Cantonese Chinese", "yue_hant"), ("Croatian", "hr"), ("Czech", "cs"),
    ("Danish", "da"), ("Dutch", "nl"), ("English", "en"), ("Estonian", "et"),
    ("Filipino", "fil"), ("Finnish", "fi"), ("French", "fr"), ("Fula", "ff"),
    ("Galician", "gl"), ("Ganda", "lg"), ("Georgian", "ka"), ("German", "de"),
    ("Greek", "el"), ("Gujarati", "gu"), ("Hausa", "ha"), ("Hebrew", "he"),
    ("Hindi", "hi"), ("Hungarian", "hu"), ("Icelandic", "is"), ("Igbo", "ig"),
    ("Indonesian", "id"), ("Irish", "ga"), ("Italian", "it"), ("Japanese", "ja"),
    ("Javanese", "jv"), ("Kabuverdianu", "kea"), ("Kamba", "kam"), ("Kannada", "kn"),
    ("Kazakh", "kk"), ("Khmer", "km"), ("Korean", "ko"), ("Kyrgyz", "ky"),
    ("Lao", "lo"), ("Latvian", "lv"), ("Lingala", "ln"), ("Lithuanian", "lt"),
    ("Luo", "luo"), ("Luxembourgish", "lb"), ("Macedonian", "mk"), ("Malay", "ms"),
    ("Malayalam", "ml"), ("Maltese", "mt"), ("Maori", "mi"), ("Marathi", "mr"),
    ("Mongolian", "mn"), ("Nepali", "ne"), ("Northern-Sotho", "nso"),
    ("Norwegian", "nb"), ("Nyanja", "ny"), ("Occitan", "oc"), ("Oriya", "or"),
    ("Oromo", "om"), ("Pashto", "ps"), ("Persian", "fa"), ("Polish", "pl"),
    ("Portuguese", "pt"), ("Punjabi", "pa"), ("Romanian", "ro"), ("Russian", "ru"),
    ("Serbian", "sr"), ("Shona", "sn"), ("Sindhi", "sd"), ("Slovak", "sk"),
    ("Slovenian", "sl"), ("Somali", "so"), ("Sorani-Kurdish", "ckb"),
    ("Spanish", "es"), ("Swahili", "sw"), ("Swedish", "sv"), ("Tajik", "tg"),
    ("Tamil", "ta"), ("Telugu", "te"), ("Thai", "th"), ("Turkish", "tr"),
    ("Ukrainian", "uk"), ("Umbundu", "umb"), ("Urdu", "ur"), ("Uzbek", "uz"),
    ("Vietnamese", "vi"), ("Welsh", "cy"), ("Wolof", "wo"), ("Xhosa", "xh"),
    ("Yoruba", "yo"), ("Zulu", "zu"),
])
_FLEURS_LANG_SHORT_TO_LONG = {v: k for k, v in _FLEURS_LANG_TO_ID.items()}

_FLEURS_LANG = sorted([
    "af_za", "am_et", "ar_eg", "as_in", "ast_es", "az_az", "be_by", "bn_in",
    "bs_ba", "ca_es", "ceb_ph", "cmn_hans_cn", "yue_hant_hk", "cs_cz", "cy_gb",
    "da_dk", "de_de", "el_gr", "en_us", "es_419", "et_ee", "fa_ir", "ff_sn",
    "fi_fi", "fil_ph", "fr_fr", "ga_ie", "gl_es", "gu_in", "ha_ng", "he_il",
    "hi_in", "hr_hr", "hu_hu", "hy_am", "id_id", "ig_ng", "is_is", "it_it",
    "ja_jp", "jv_id", "ka_ge", "kam_ke", "kea_cv", "kk_kz", "km_kh", "kn_in",
    "ko_kr", "ckb_iq", "ky_kg", "lb_lu", "lg_ug", "ln_cd", "lo_la", "lt_lt",
    "luo_ke", "lv_lv", "mi_nz", "mk_mk", "ml_in", "mn_mn", "mr_in", "ms_my",
    "mt_mt", "my_mm", "nb_no", "ne_np", "nl_nl", "nso_za", "ny_mw", "oc_fr",
    "om_et", "or_in", "pa_in", "pl_pl", "ps_af", "pt_br", "ro_ro", "ru_ru",
    "bg_bg", "sd_in", "sk_sk", "sl_si", "sn_zw", "so_so", "sr_rs", "sv_se",
    "sw_ke", "ta_in", "te_in", "tg_tj", "th_th", "tr_tr", "uk_ua", "umb_ao",
    "ur_pk", "uz_uz", "vi_vn", "wo_sn", "xh_za", "yo_ng", "zu_za",
])

_FLEURS_LONG_TO_LANG = {
    _FLEURS_LANG_SHORT_TO_LONG["_".join(k.split("_")[:-1]) or k]: k
    for k in _FLEURS_LANG
}
_FLEURS_LANG_TO_LONG = {v: k for k, v in _FLEURS_LONG_TO_LANG.items()}

_FLEURS_GROUP_TO_LONG = OrderedDict({
    "western_european_we": ["Asturian", "Bosnian", "Catalan", "Croatian", "Danish", "Dutch", "English", "Finnish", "French", "Galician", "German", "Greek", "Hungarian", "Icelandic", "Irish", "Italian", "Kabuverdianu", "Luxembourgish", "Maltese", "Norwegian", "Occitan", "Portuguese", "Spanish", "Swedish", "Welsh"],
    "eastern_european_ee": ["Armenian", "Belarusian", "Bulgarian", "Czech", "Estonian", "Georgian", "Latvian", "Lithuanian", "Macedonian", "Polish", "Romanian", "Russian", "Serbian", "Slovak", "Slovenian", "Ukrainian"],
    "central_asia_middle_north_african_cmn": ["Arabic", "Azerbaijani", "Hebrew", "Kazakh", "Kyrgyz", "Mongolian", "Pashto", "Persian", "Sorani-Kurdish", "Tajik", "Turkish", "Uzbek"],
    "sub_saharan_african_ssa": ["Afrikaans", "Amharic", "Fula", "Ganda", "Hausa", "Igbo", "Kamba", "Lingala", "Luo", "Northern-Sotho", "Nyanja", "Oromo", "Shona", "Somali", "Swahili", "Umbundu", "Wolof", "Xhosa", "Yoruba", "Zulu"],
    "south_asian_sa": ["Assamese", "Bengali", "Gujarati", "Hindi", "Kannada", "Malayalam", "Marathi", "Nepali", "Oriya", "Punjabi", "Sindhi", "Tamil", "Telugu", "Urdu"],
    "south_east_asian_sea": ["Burmese", "Cebuano", "Filipino", "Indonesian", "Javanese", "Khmer", "Lao", "Malay", "Maori", "Thai", "Vietnamese"],
    "chinese_japanase_korean_cjk": ["Mandarin Chinese", "Cantonese Chinese", "Japanese", "Korean"],
})
_FLEURS_LONG_TO_GROUP = {a: k for k, v in _FLEURS_GROUP_TO_LONG.items() for a in v}
_FLEURS_LANG_TO_GROUP = {_FLEURS_LONG_TO_LANG[k]: v for k, v in _FLEURS_LONG_TO_GROUP.items()}

ALL_PARTITIONS = ["train", "dev", "test"]

# ---------------------------------------------------------------------------
# Locale mapping for LLM-based text normalization (whisper_code -> BCP-47 locale)
# Keys here are the langs wired for TN; omitted langs skip normalization.
# ---------------------------------------------------------------------------

WHISPER_TO_BCP47_TN = {
    "en": "en-US", "es": "es-MX", "ru": "ru-RU", "fr": "fr-FR", "ko": "ko-KR",
    "pt": "pt-BR", "nl": "nl-NL", "pl": "pl-PL", "tr": "tr-TR",
    "uk": "uk-UA", "ro": "ro-RO", "vi": "vi-VN", "fi": "fi-FI",
    "sv": "sv-SE", "da": "da-DK", "cs": "cs-CZ", "sk": "sk-SK", "id": "id-ID",
    "de": "de-DE", "ja": "ja-JP", "hi": "hi-IN", "zh": "zh-CN",
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def get_file_duration(file_path: str) -> float:
    info = sf.info(file_path)
    return info.frames / info.samplerate


def get_filtered_urls(
    languages: List[str],
    partition: str,
    repo_id: str = FLEURS_DATASET_ID,
    hf_token: str | None = None,
) -> List[str]:
    """Filter HF repo files for given FLEURS language codes and partition."""
    files = get_files_hf_dataset(repo_id=repo_id, hf_token=hf_token)
    filtered = []
    for fp in files:
        for lang in languages:
            if f"data/{lang}" in fp and f"{partition}." in fp:
                filtered.append(fp)
    return filtered


def download_fleurs_raw(
    target_dir: Path,
    fleurs_codes: List[str],
    partition: str,
    hf_token: str | None = None,
):
    """Download raw FLEURS tar files and extract into target_dir."""
    target_dir.mkdir(exist_ok=True, parents=True)
    ffiles = get_filtered_urls(
        languages=fleurs_codes,
        partition=partition,
        hf_token=hf_token,
    )
    for fp in ffiles:
        target_loc_dir = target_dir / Path(fp).parent
        print(f"  download: {fp} -> {target_loc_dir}")
        download_and_extract_if_needed(
            hf_url=make_url(FLEURS_DATASET_ID, fp),
            hf_token=hf_token,
            target_dir=str(target_loc_dir),
        )


def parse_fleurs_tsv(meta_fp: Path, audio_root: Path) -> pd.DataFrame:
    """Parse a single FLEURS .tsv metadata file into a DataFrame."""
    lang_id = meta_fp.parent.name   # e.g. "en_us"
    partition = meta_fp.stem         # e.g. "dev"

    gender_map = {"MALE": "m", "FEMALE": "f", "OTHER": np.nan}
    rows = []
    for line in meta_fp.read_text().splitlines():
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        parts = line.strip().split("\t")
        if len(parts) < 7:
            continue
        _id, file_name, raw_transcription, transcription, _, num_samples, gender = parts

        audio_path = audio_root / file_name
        if not audio_path.exists():
            print(f"  [warn] audio not found, skipping: {audio_path}")
            continue

        duration = get_file_duration(str(audio_path))
        rows.append({
            "id": Path(file_name).stem,
            "file_name": file_name,
            "path_abs": str(audio_path.resolve()),
            "path_rel": f"wavs/{file_name}",
            "transcription": transcription,
            "raw_transcription": raw_transcription,
            "num_samples": int(num_samples),
            "duration": round(duration, 4),
            "gender": gender_map.get(gender, np.nan),
            "lang_id": lang_id,
            "language": _FLEURS_LANG_TO_LONG.get(lang_id, lang_id),
            "partition": partition,
        })
    return pd.DataFrame.from_records(rows)


def reorganize_to_final(
    raw_dir: Path,
    final_dir: Path,
    fleurs_code: str,
    whisper_code: str,
    partition: str,
) -> pd.DataFrame | None:
    """
    Take raw downloaded FLEURS structure and reorganize into:
        final_dir/fleurs/<whisper_code>/<partition>/meta.csv
        final_dir/fleurs/<whisper_code>/<partition>/wavs/...
    """
    # Find the tsv metadata file in raw download
    meta_candidates = list(raw_dir.rglob(f"**/{fleurs_code}/{partition}.tsv"))
    if not meta_candidates:
        print(f"  [warn] no .tsv found for {fleurs_code}/{partition}")
        return None
    meta_fp = meta_candidates[0]

    # Find audio directory
    audio_candidates = list(raw_dir.rglob(f"**/{fleurs_code}/audio/{partition}"))
    if not audio_candidates:
        print(f"  [warn] no audio dir found for {fleurs_code}/{partition}")
        return None
    audio_src = audio_candidates[0]

    # Setup final paths — use whisper_code for folder name
    out_root = final_dir / "fleurs" / whisper_code / partition
    wavs_dir = out_root / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    # Copy audio files
    for src_file in audio_src.iterdir():
        if src_file.is_file():
            dst = wavs_dir / src_file.name
            if not dst.exists():
                shutil.copy2(src_file, dst)

    # Parse metadata with audio pointing to final location
    df = parse_fleurs_tsv(meta_fp, wavs_dir)
    if df.empty:
        return None

    # Add whisper code column
    df["whisper_code"] = whisper_code

    # ------------------------------------------------------------------
    # LLM-based text normalization (lightest mode) via Gemini.
    # Overwrites `transcription` with normalized; preserves original
    # under `transcription_raw`. Skipped silently if no API key or no ICL.
    # ------------------------------------------------------------------
    df["transcription_raw"] = df["transcription"]
    bcp47 = WHISPER_TO_BCP47_TN.get(whisper_code)
    icl_dir = Path(__file__).resolve().parents[1] / "llm_api_tn" / "icl" / (bcp47 or "")
    if bcp47 and icl_dir.exists() and os.environ.get("GEMINI_API_KEY"):
        from llm_api_tn import normalize_sync
        from llm_api_tn.batch import flatten_sync_results

        sentences = df["transcription"].tolist()
        logger.info(f"[{whisper_code}] normalizing {len(sentences)} sentences via Gemini (lightest, {bcp47})")
        results = normalize_sync(lang=bcp47, sentences=sentences, mode="lightest")
        _orig, normalized, flags = flatten_sync_results(results)
        assert len(normalized) == len(df), (
            f"TN count mismatch for {whisper_code}: got {len(normalized)} normalized for {len(df)} rows"
        )
        df["transcription"] = [n if n else o for n, o in zip(normalized, sentences)]
        if flags:
            logger.warning(f"[{whisper_code}] {len(flags)} TN sentence-level flags (see log)")
    else:
        reason = (
            "no GEMINI_API_KEY" if not os.environ.get("GEMINI_API_KEY")
            else "ICL missing" if bcp47 else "locale not mapped"
        )
        logger.warning(f"[{whisper_code}] skipping TN ({reason}); transcription_raw == transcription")

    # Language-specific transcript normalization for forced alignment
    # (identity for everything except vi and hi).
    df["transcription"] = [
        normalize_for_alignment(t, whisper_code) for t in df["transcription"]
    ]

    # Write meta.csv
    meta_out = out_root / "meta.csv"
    df.to_csv(meta_out, index=False)
    print(f"  wrote {meta_out}  ({len(df)} utterances)")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    # Pre-load language maps for help text
    try:
        default_maps = load_language_maps()
        _, available = get_available_languages(default_maps)
        avail_str = ", ".join(available)
    except FileNotFoundError:
        avail_str = "(place language_maps_unified.json next to this script)"

    parser = argparse.ArgumentParser(
        description="Download FLEURS and organize into <root>/fleurs/<whisper_code>/<partition>/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
examples:
  %(prog)s --output_dir ./data --languages en es fr --partitions dev test
  %(prog)s --output_dir ./data --languages all --partitions all

available whisper language codes (that have FLEURS data):
  {avail_str}
""",
    )
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Root output directory")
    parser.add_argument("--languages", type=str, nargs="+", required=True,
                        help='Whisper language codes (e.g. en fr de) or "all"')
    parser.add_argument("--partitions", type=str, nargs="+", default=["dev", "test"],
                        help='Partitions to download (train/dev/test) or "all"')
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace token (optional, FLEURS is public)")
    parser.add_argument("--language_maps_path", type=str, default=None,
                        help="Path to language_maps_unified.json (default: same dir as script)")
    parser.add_argument("--keep_raw", action="store_true",
                        help="Keep raw download cache")
    args = parser.parse_args()

    # Load language maps
    maps_path = Path(args.language_maps_path) if args.language_maps_path else None
    language_maps = load_language_maps(maps_path)
    w2f, available_codes = get_available_languages(language_maps)

    output_dir = Path(args.output_dir).resolve()
    raw_dir = output_dir / ".fleurs_raw_cache"
    partitions = ALL_PARTITIONS if "all" in args.partitions else args.partitions

    if "all" in args.languages:
        whisper_codes = available_codes
    else:
        whisper_codes = args.languages

    # Validate
    for code in whisper_codes:
        if code not in w2f:
            parser.error(
                f"Unknown whisper code: '{code}' (or no FLEURS mapping exists)\n"
                f"Available: {', '.join(available_codes)}"
            )
    for part in partitions:
        if part not in ALL_PARTITIONS:
            parser.error(f"Unknown partition: {part}\nAvailable: {', '.join(ALL_PARTITIONS)}")

    # Build work plan
    plan = [(wc, w2f[wc]) for wc in whisper_codes]

    print(f"Languages ({len(plan)}):")
    for wc, fc in plan:
        print(f"  {wc:>5s} -> {fc} ({_FLEURS_LANG_TO_LONG.get(fc, '?')})")
    print(f"Partitions: {partitions}")
    print(f"Output:     {output_dir}/fleurs/<whisper_code>/<partition>/")
    print()

    # Download and reorganize
    all_dfs = []
    for whisper_code, fleurs_code in plan:
        for part in partitions:
            print(f"[{whisper_code}/{part}] downloading (fleurs: {fleurs_code})...")
            download_fleurs_raw(raw_dir, [fleurs_code], part, hf_token=args.hf_token)

            print(f"[{whisper_code}/{part}] reorganizing...")
            df = reorganize_to_final(raw_dir, output_dir, fleurs_code, whisper_code, part)
            if df is not None:
                all_dfs.append(df)

    # Cleanup
    if not args.keep_raw and raw_dir.exists():
        shutil.rmtree(raw_dir)
        print(f"\nCleaned up raw cache: {raw_dir}")

    # Summary
    if all_dfs:
        total = pd.concat(all_dfs, ignore_index=True)
        print(f"\n{'='*60}")
        print(f"Total: {len(total)} utterances, {total['duration'].sum()/3600:.2f}h")
        for (wc, part), grp in total.groupby(["whisper_code", "partition"]):
            print(f"  {wc}/{part}: {len(grp)} utt, {grp['duration'].sum()/60:.1f}min")
    else:
        print("\nNo data was downloaded.")


if __name__ == "__main__":
    main()