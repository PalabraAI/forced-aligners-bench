#!/usr/bin/env python3
"""Aggregate bench_results*.csv across languages into a markdown table.

Reads every `cache/data/fleurs/<lang>/test/bench_results*.csv`, computes
mean WER per (language, aligner, slice), and writes a table to
`RESULTS_13LANGS.md`. The 13-language view filters to seamless-only rows
produced by `run_transcribe_seamless13.sh`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent
DEFAULT_DATA = REPO / "cache" / "data" / "fleurs"
DEFAULT_OUT = REPO / "RESULTS_13LANGS.md"
WHISPER_METRICS_CSV = REPO / "whisper_metrics.csv"

NEW_LANGS = ["pt", "nl", "pl", "uk", "ro", "vi", "fi", "sv", "da", "cs", "sk", "tr", "id"]
LANG_NAMES = {
    "pt": "Portuguese", "nl": "Dutch", "pl": "Polish", "uk": "Ukrainian",
    "ro": "Romanian", "vi": "Vietnamese", "fi": "Finnish", "sv": "Swedish",
    "da": "Danish", "cs": "Czech", "sk": "Slovak", "tr": "Turkish", "id": "Indonesian",
}


def load_whisper_v3_fleurs() -> dict[str, float]:
    """Return {language_name: fractional WER} for whisper-large-v3 on FLEURS.
    CSV stores percentages (e.g. 4.0 = 4.0%); we convert to fractions to match
    the bench output column. Japanese/Mandarin/Thai rows are CER, skipped."""
    if not WHISPER_METRICS_CSV.exists():
        return {}
    df = pd.read_csv(WHISPER_METRICS_CSV)
    fleurs = df[df["Dataset"].str.upper() == "FLEURS"]
    # Exclude rows where Metric is 'cer' (Japanese, Mandarin, Thai)
    fleurs = fleurs[fleurs["Metric"].isna() | (fleurs["Metric"].str.lower() != "cer")]
    return {row["Language"]: float(row["large-v3"]) / 100.0 for _, row in fleurs.iterrows()}


def collect(data_dir: Path, langs: list[str]) -> pd.DataFrame:
    rows = []
    for lang in langs:
        for csv in sorted((data_dir / lang / "test").glob("bench_results*.csv")):
            df = pd.read_csv(csv)
            if df.empty:
                continue
            variant = csv.stem.replace("bench_results", "").lstrip(".") or "raw"
            for (aligner, slc), grp in df.groupby(["aligner_type", "slice"]):
                rows.append({
                    "language": lang,
                    "language_name": LANG_NAMES.get(lang, lang),
                    "variant": variant,
                    "aligner": aligner,
                    "slice": slc,
                    "mean_wer": round(grp["wer"].mean(), 4),
                    "median_wer": round(grp["wer"].median(), 4),
                    "count": int(len(grp)),
                    "source": str(csv.relative_to(REPO)),
                })
    return pd.DataFrame.from_records(rows)


def render(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No bench_results*.csv files found. Run `run_transcribe_seamless13.sh` first._\n"
    whisper_ref = load_whisper_v3_fleurs()
    lines = [
        "# Seamless benchmark — 13 additional FLEURS languages",
        "",
        "Seamless UnitY2 forced alignment, benchmarked via the WER-on-crops "
        "methodology described in `README.md`. Normalized transcriptions from "
        "LLM text normalization (lightest mode, `transcription_raw` preserves the "
        "original). Not cross-aligner comparable — qwen3 / whisperx were not "
        "extracted for these languages (see `test_20_langs.plan.md`).",
        "",
        "`WER (large-v3)` is the reference whisper-large-v3 WER on the full "
        "FLEURS test split (from `whisper_metrics.csv`) — a floor for what "
        "any crop-reconstruction approach can reach. Bench WER above it is "
        "the alignment-induced penalty.",
        "",
        "| Language | BCP-47 | Aligner | Slice | Mean WER | Median WER | N crops | WER (large-v3) | Variant |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    df_sorted = df.sort_values(["language", "aligner", "slice", "variant"]).reset_index(drop=True)
    for r in df_sorted.itertuples(index=False):
        ref = whisper_ref.get(r.language_name)
        ref_str = f"{ref:.4f}" if ref is not None else "—"
        lines.append(
            f"| {r.language_name} | {r.language} | {r.aligner} | {r.slice} | "
            f"{r.mean_wer:.4f} | {r.median_wer:.4f} | {r.count} | {ref_str} | {r.variant} |"
        )
    lines.append("")
    lines.append("Source CSVs:")
    for src in sorted(df_sorted["source"].unique()):
        lines.append(f"- `{src}`")
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--langs", nargs="+", default=NEW_LANGS,
        help="Language codes to include (default: 13 new seamless langs).",
    )
    args = ap.parse_args()

    df = collect(args.data_dir, args.langs)
    args.out.write_text(render(df))
    print(f"Wrote {args.out} ({len(df)} rows across {df['language'].nunique()} languages)")


if __name__ == "__main__":
    main()
