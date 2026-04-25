"""Transcribe a meta.csv's full audio with a given Whisper model and
compute per-row WER/CER against the meta.csv `transcription` column.

Used for the FLEURS-baseline gate before crop-benching a finetune. Reuses
`BatchedWhisperTranscriber` (full audio = single big "crop") and
`compute_metric` from `bench_alignment.py` so the normalization chain
matches the bench exactly.

Output: writes meta.{slug}.fleurs_eval.csv next to the input meta.csv
and prints mean / median / N. The slug is taken from
`dataprep.whisper_finetunes.WHISPER_FINETUNES` if the model matches a
registered finetune; otherwise it's a sanitised model name.
"""

from __future__ import annotations

import os
import re
import sys
import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# Match bench_alignment env-var trick before any torch import.
if os.environ.get("ALIGNERS_DISABLE_CUDNN") == "1":
    os.environ.setdefault("TORCH_CUDNN_V8_API_DISABLED", "1")


def _slug_for(model_name: str) -> str:
    from dataprep.whisper_finetunes import WHISPER_FINETUNES
    for ft in WHISPER_FINETUNES.values():
        if ft["hf"] == model_name:
            return ft["slug"]
    safe = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")
    return safe[:40]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("meta_csv", type=Path)
    ap.add_argument("--lang", required=True, help="Whisper language code (vi/hi/da/...).")
    ap.add_argument("--model", required=True, help="HF model name or local path.")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--metric", choices=["wer", "cer"], default="wer")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    from bench_alignment import (
        BatchedWhisperTranscriber, compute_metric, load_and_crop_audio,
    )
    import torch

    df = pd.read_csv(args.meta_csv)
    if "path_abs" not in df.columns or "transcription" not in df.columns:
        raise SystemExit(f"meta_csv missing required columns: {list(df.columns)}")

    print(f"Loading {args.model} on GPU {args.gpu} (lang={args.lang})")
    transcriber = BatchedWhisperTranscriber(
        model_name=args.model,
        language=args.lang,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=args.batch_size,
    )

    audios: list[Optional[np.ndarray]] = []
    print(f"Loading {len(df)} full audios...")
    for path in tqdm(df["path_abs"], desc="audio"):
        audios.append(load_and_crop_audio(path, 0.0, 1e9))

    print("Transcribing...")
    preds = transcriber.transcribe_crops(audios)

    rows = []
    for i, (gt, pred) in enumerate(zip(df["transcription"], preds)):
        score = compute_metric(
            str(gt), pred or "", metric=args.metric, lang=args.lang,
        )
        rows.append({
            "path_abs": df.iloc[i]["path_abs"],
            "transcription": gt,
            "pred": pred,
            args.metric: score,
        })
    out_df = pd.DataFrame(rows)

    slug = _slug_for(args.model)
    out_path = args.meta_csv.parent / f"meta.{slug}.fleurs_eval.csv"
    out_df.to_csv(out_path, index=False)

    s = out_df[args.metric]
    print()
    print(f"=== {args.lang} | {args.model} ===")
    print(f"  metric : {args.metric.upper()}")
    print(f"  mean   : {s.mean():.4f}")
    print(f"  median : {s.median():.4f}")
    print(f"  N      : {len(s)}")
    print(f"  saved  : {out_path}")


if __name__ == "__main__":
    main()
