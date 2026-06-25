#!/usr/bin/env python3
"""
Benchmark forced alignment approaches by cropping audio at aligned word
boundaries and measuring Whisper transcription accuracy (WER) on the crops.

Usage:
    python bench_alignment.py ./cache/data/fleurs/ru/test/ \
        -s "1,-1" -s "2,-2" -s "0,None" \
        --lang ru --batch-size 24 --gpu 0

    # Only benchmark on utterances where the aligner's own transcription is perfect:
    python bench_alignment.py ... --filter-perfect

    # Strict: only utterances where ALL aligners produced perfect transcription:
    python bench_alignment.py ... --filter-perfect --strict
"""

import os
import sys
import json
import torch
import jiwer
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from loguru import logger
from typing import List, Tuple, Optional, Dict, Any, Set
from dataclasses import dataclass

from dataprep.transcript_norm import normalize_for_alignment, normalize_for_metric

# ── Whisper inference ───────────────────────────────────────────────────

import torch
import numpy as np
from typing import List, Optional
from loguru import logger

# Workaround for cuDNN not initializing when another service (e.g. vLLM) is
# holding handles on the same GPU — same guard as extract_alignment.py.
if os.environ.get("ALIGNERS_DISABLE_CUDNN") == "1":
    torch.backends.cudnn.enabled = False

# flash_attn in this env has an ABI mismatch with torch; neutralize the
# availability probe so transformers' modeling_whisper.py doesn't attempt
# the broken import at module load. Patch at both namespaces (import_utils
# is the source of truth; transformers.utils re-exports it by value).
import transformers.utils.import_utils as _tr_imp
import transformers.utils as _tr_utils
_tr_imp.is_flash_attn_2_available = lambda: False
_tr_imp.is_flash_attn_greater_or_equal_2_10 = lambda: False
_tr_utils.is_flash_attn_2_available = lambda: False
_tr_utils.is_flash_attn_greater_or_equal_2_10 = lambda: False

from transformers import WhisperForConditionalGeneration, WhisperProcessor


class BatchedWhisperTranscriber:
    SAMPLERATE = 16000

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        language: str = "en",
        device: str = "cuda",
        batch_size: int = 24,
        dtype: torch.dtype = torch.float16,
    ):
        self.language = language
        self.batch_size = batch_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = dtype if self.device.type == "cuda" else torch.float32

        hf_name = model_name if "/" in model_name else f"openai/whisper-{model_name}"
        logger.info(f"Loading {hf_name} on {self.device} ({self.dtype})")

        self.processor = WhisperProcessor.from_pretrained(hf_name)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            hf_name, torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

        # Some finetunes (e.g. ARTPARK-IISc/Vaani) bake `language: "Hindi"`
        # into generation_config — newer transformers' language-validation
        # rejects the capitalized form. Normalize to the lowercase Whisper
        # code we were called with.
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.language = self.language
            self.model.generation_config.task = "transcribe"
            self.model.generation_config.forced_decoder_ids = None

        self.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language=self.language, task="transcribe",
        )

    @torch.inference_mode()
    def transcribe_crops(
        self,
        crops: List[Optional[np.ndarray]],
    ) -> List[Optional[str]]:
        results: List[Optional[str]] = [None] * len(crops)

        max_samples = int(30.0 * self.SAMPLERATE)
        valid = [(i, c) for i, c in enumerate(crops) if c is not None and 0 < len(c) < max_samples]
        if not valid:
            return results

        for batch_start in tqdm(
            range(0, len(valid), self.batch_size),
            desc="Transcribing crops",
            total=(len(valid) + self.batch_size - 1) // self.batch_size,
        ):
            batch = valid[batch_start : batch_start + self.batch_size]
            indices = [b[0] for b in batch]
            arrays = [b[1] for b in batch]

            inputs = self.processor(
                arrays,
                sampling_rate=self.SAMPLERATE,
                return_tensors="pt",
                padding="max_length",
            )
            input_features = inputs.input_features.to(self.device, self.dtype)

            generated_ids = self.model.generate(
                input_features,
                forced_decoder_ids=self.forced_decoder_ids,
                max_new_tokens=440,
            )

            texts = self.processor.batch_decode(generated_ids, skip_special_tokens=True)

            for idx, text in zip(indices, texts):
                results[idx] = text.strip()

        return results


# ───────────────────────── Helpers ─────────────────────────────────────

ALIGNER_TYPES = ["qwen3", "whisperx", "seamless", "seamless_postproc"]


def discover_aligner_metas(test_dir: Path) -> Dict[str, Path]:
    """Find all meta.{aligner_type}.csv in test_dir."""
    found = {}
    for atype in ALIGNER_TYPES:
        p = test_dir / f"meta.{atype}.csv"
        if p.exists():
            found[atype] = p
    return found


def parse_slice(s: str) -> Tuple[Optional[int], Optional[int]]:
    parts = [p.strip() for p in s.split(",")]
    assert len(parts) == 2, f"Slice must be 'start,end', got: {s}"

    def _parse_part(p: str) -> Optional[int]:
        if p in ("None", "none", ""):
            return None
        return int(p)

    return _parse_part(parts[0]), _parse_part(parts[1])


def slice_label(sl: Tuple[Optional[int], Optional[int]]) -> str:
    a = "None" if sl[0] is None else str(sl[0])
    b = "None" if sl[1] is None else str(sl[1])
    return f"{a}:{b}"


def parse_alignment(raw: Any) -> Optional[List[Dict[str, Any]]]:
    """Parse alignment column (JSON string or already a list)."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, list):
        return raw
    return None


def reconstruct_transcription(alignment: List[Dict[str, Any]]) -> str:
    """Reconstruct full transcription from alignment word list."""
    return " ".join(w["word"] for w in alignment if "word" in w)


def crop_words(
    words: List[Dict[str, Any]],
    sl: Tuple[Optional[int], Optional[int]],
) -> Optional[Tuple[float, float, str]]:
    subset = words[sl[0]:sl[1]]
    if not subset:
        return None
    start = subset[0].get("start")
    end = subset[-1].get("end")
    if start is None or end is None:
        return None
    text = " ".join(w["word"] for w in subset)
    return float(start), float(end), text


def load_and_crop_audio(
    path: str, start: float, end: float, target_sr: int = 16000,
) -> Optional[np.ndarray]:
    try:
        wav, sr = torchaudio.load(path)
        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)
        wav = wav.mean(0).numpy()
        s = max(0, int(start * target_sr))
        e = min(len(wav), int(end * target_sr))
        if e <= s:
            return None
        return wav[s:e].astype(np.float32)
    except Exception as ex:
        logger.error(f"Failed to load/crop {path}: {ex}")
        return None


# ── Text normalization for WER ─────────────────────────────────────────

_JIWER_TRANSFORM = jiwer.Compose([
    jiwer.ToLowerCase(),
    jiwer.RemoveWhiteSpace(replace_by_space=True),
    jiwer.RemoveMultipleSpaces(),
    jiwer.RemovePunctuation(),
    jiwer.Strip(),
])


def normalize_text(text: str) -> str:
    return _JIWER_TRANSFORM([text])[0]


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.wer(ref, hyp)


def compute_metric(
    reference: str,
    hypothesis: str,
    metric: str = "wer",
    lang: Optional[str] = None,
) -> float:
    """Word- or char-error rate. CER applies the same text normalization as WER.

    When `lang` is provided, the language-specific metric normalization
    (`normalize_for_metric`) is applied to both reference and hypothesis
    after the general jiwer normalization. For most languages this is
    identity; for vi the hypothesis gets its syllables joined into lexical
    words so it matches the reference (which was already in joined form
    from meta.csv); for hi the hypothesis gets schwa-deleted; for zh the
    per-character whitespace FLEURS uses (`邓 迪 大 学`) is collapsed in
    both ref and hyp so CER is computed on the actual char stream.
    """
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if lang:
        ref = normalize_for_metric(ref, lang)
        hyp = normalize_for_metric(hyp, lang)
    if not ref:
        return 0.0 if not hyp else 1.0
    return jiwer.cer(ref, hyp) if metric == "cer" else jiwer.wer(ref, hyp)


# ── Perfect-transcription filtering ───────────────────────────────────


def compute_alignment_transcription_wer(
    df: pd.DataFrame,
) -> pd.Series:
    """
    For each row, reconstruct transcription from alignment words,
    compare with ground truth 'transcription' column. Returns Series of WERs.
    """
    wers = []
    for _, row in df.iterrows():
        alignment = parse_alignment(row.get("alignment"))
        gt = str(row.get("transcription", ""))
        if alignment is None:
            wers.append(float("nan"))
            continue
        reconstructed = reconstruct_transcription(alignment)
        wers.append(compute_wer(gt, reconstructed))
    return pd.Series(wers, index=df.index)


def filter_perfect_transcription(
    aligner_metas: Dict[str, pd.DataFrame],
    strict: bool = False,
) -> Dict[str, pd.DataFrame]:
    """
    Filter aligner meta DataFrames to only include utterances where
    the aligner's reconstructed transcription matches ground truth (WER=0).

    If strict=False: each aligner is filtered independently.
    If strict=True:  only keep utterances where ALL aligners have WER=0
                     (intersection by path_abs).

    Returns new dict of filtered DataFrames.
    """
    # Step 1: compute per-aligner transcription WER and find perfect sets
    perfect_sets: Dict[str, Set[str]] = {}  # aligner -> set of path_abs with WER=0

    for atype, df in aligner_metas.items():
        wers = compute_alignment_transcription_wer(df)
        perfect_mask = wers == 0.0
        perfect_paths = set(df.loc[perfect_mask, "path_abs"].values)
        perfect_sets[atype] = perfect_paths

        total = len(df)
        n_perfect = len(perfect_paths)
        logger.info(
            f"[filter] {atype}: {n_perfect}/{total} utterances with perfect "
            f"transcription ({n_perfect/total*100:.1f}%)"
        )

    if strict:
        # Intersection: only files where ALL aligners got WER=0
        common_perfect = set.intersection(*perfect_sets.values())
        logger.info(
            f"[filter-strict] Common perfect set across all aligners: "
            f"{len(common_perfect)} utterances"
        )
        filtered = {}
        for atype, df in aligner_metas.items():
            filtered[atype] = df[df["path_abs"].isin(common_perfect)].reset_index(drop=True)
        return filtered
    else:
        # Per-aligner: each filtered independently
        filtered = {}
        for atype, df in aligner_metas.items():
            filtered[atype] = df[df["path_abs"].isin(perfect_sets[atype])].reset_index(drop=True)
        return filtered


# ── Main logic ─────────────────────────────────────────────────────────

MAX_CROP_SEC = 30.0


@dataclass
class CropTask:
    row_idx: int
    path_abs: str
    aligner_type: str
    slice_label: str
    start: float
    end: float
    gt_text: str


def build_crop_tasks(
    aligner_metas: Dict[str, pd.DataFrame],
    slices: List[Tuple[Optional[int], Optional[int]]],
) -> List[CropTask]:
    """Build flat list of crop tasks across all aligners x slices x rows."""
    tasks: List[CropTask] = []
    for atype, df in aligner_metas.items():
        for idx, row in df.iterrows():
            alignment = parse_alignment(row.get("alignment"))
            if alignment is None or len(alignment) == 0:
                continue
            path_abs = row["path_abs"]
            for sl in slices:
                result = crop_words(alignment, sl)
                if result is None:
                    continue
                start, end, gt_text = result
                duration = end - start
                if duration <= 0 or duration > MAX_CROP_SEC:
                    continue
                tasks.append(CropTask(
                    row_idx=idx,
                    path_abs=path_abs,
                    aligner_type=atype,
                    slice_label=slice_label(sl),
                    start=start,
                    end=end,
                    gt_text=gt_text,
                ))
    return tasks


def batch_transcribe_crops(
    tasks: List[CropTask],
    whisper_model,
    batch_size: int = 24,
) -> List[Optional[str]]:
    crops: List[Optional[np.ndarray]] = []
    for t in tqdm(tasks, desc="Loading crops", leave=False):
        crops.append(load_and_crop_audio(t.path_abs, t.start, t.end))

    return whisper_model.transcribe_crops(crops)


def run_benchmark(
    test_dir: Path,
    slices: List[Tuple[Optional[int], Optional[int]]],
    language: str,
    batch_size: int = 24,
    gpu: int = 0,
    whisper_model_name: str = "large-v3-turbo",
    filter_perfect: bool = False,
    strict: bool = False,
    metric: str = "wer",
) -> pd.DataFrame:
    # 1. Discover aligner outputs
    aligner_meta_paths = discover_aligner_metas(test_dir)
    if not aligner_meta_paths:
        logger.error(f"No meta.{{aligner}}.csv found in {test_dir}")
        return pd.DataFrame()

    logger.info(f"Found aligners: {list(aligner_meta_paths.keys())}")

    aligner_metas: Dict[str, pd.DataFrame] = {}
    for atype, p in aligner_meta_paths.items():
        aligner_metas[atype] = pd.read_csv(p)

    # 2. Optional: filter to perfect-transcription utterances
    if filter_perfect:
        mode = "strict" if strict else "per-aligner"
        logger.info(f"Filtering to perfect-transcription utterances (mode={mode})")
        aligner_metas = filter_perfect_transcription(aligner_metas, strict=strict)

        total_remaining = sum(len(df) for df in aligner_metas.values())
        if total_remaining == 0:
            logger.warning("No utterances remaining after perfect-transcription filter.")
            return pd.DataFrame()

    # 3. Build crop tasks
    tasks = build_crop_tasks(aligner_metas, slices)
    logger.info(f"Total crop tasks: {len(tasks)}")
    if not tasks:
        logger.warning("No valid crop tasks — exiting.")
        return pd.DataFrame()

    # 4. Init Whisper
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    whisper = BatchedWhisperTranscriber(
        model_name=whisper_model_name,
        language=language,
        device="cuda" if torch.cuda.is_available() else "cpu",
        batch_size=batch_size,
    )

    # 5. Transcribe all crops
    transcriptions = batch_transcribe_crops(tasks, whisper, batch_size=batch_size)

    # 6. Assemble results
    records = []
    for task, pred in zip(tasks, transcriptions):
        pred_text = pred if pred is not None else ""
        score = compute_metric(task.gt_text, pred_text, metric=metric, lang=language)
        records.append({
            "path": task.path_abs,
            "slice": task.slice_label,
            "aligner_type": task.aligner_type,
            "crop_transcript": task.gt_text,
            "pred_transcript": pred_text,
            "wer": round(score, 4),
            "crop_start": task.start,
            "crop_end": task.end,
        })

    results_df = pd.DataFrame.from_records(records)
    return results_df


def print_stats(df: pd.DataFrame, filter_perfect: bool = False, strict: bool = False):
    if df.empty:
        logger.info("No results to summarize.")
        return

    print("\n" + "=" * 70)
    title = "BENCHMARK RESULTS"
    if filter_perfect:
        title += " (filtered: perfect transcription"
        title += ", strict" if strict else ", per-aligner"
        title += ")"
    print(title)
    print("=" * 70)

    for sl, sl_group in df.groupby("slice"):
        print(f"\n── Slice [{sl}] ──")
        summary = (
            sl_group.groupby("aligner_type")["wer"]
            .agg(["mean", "median", "std", "count"])
            .round(4)
        )
        print(summary.to_string())

    print(f"\n── Overall ──")
    summary = (
        df.groupby("aligner_type")["wer"]
        .agg(["mean", "median", "std", "count"])
        .round(4)
    )
    print(summary.to_string())
    print("=" * 70 + "\n")


# ──────────────────────────── CLI ──────────────────────────────────────
import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command(help="Benchmark forced aligners by crop→transcribe→WER evaluation.")
def bench(
    test_dir: Path = typer.Argument(..., help="Path to test dir, e.g. ./cache/data/fleurs/ru/test/"),
    slices: List[str] = typer.Option(
        ..., "--slice", "-s",
        help=(
            "Word slice as 'start,end' (Python-style). "
            "Examples: '1,-1' '2,-2' '0,None' 'None,-1'. Repeatable."
        ),
    ),
    lang: str = typer.Option(..., "--lang", "-l", help="Whisper language code, e.g. ru, en, es."),
    gpu: int = typer.Option(0, "--gpu", "-g", help="GPU id for Whisper inference."),
    batch_size: int = typer.Option(24, "--batch-size", "-b", help="Whisper batch size."),
    whisper_model: str = typer.Option("large-v3-turbo", "--whisper-model", "-m", help="Whisper model name."),
    filter_perfect: bool = typer.Option(
        False, "--filter-perfect",
        help=(
            "Only benchmark on utterances where the aligner's reconstructed "
            "transcription matches the ground truth (WER=0). "
            "Without --strict, each aligner is filtered independently."
        ),
    ),
    strict: bool = typer.Option(
        False, "--strict",
        help=(
            "Used with --filter-perfect. Only keep utterances where ALL "
            "aligners produced perfect transcription (intersection)."
        ),
    ),
    metric: str = typer.Option(
        "wer", "--metric",
        help="Per-crop metric: 'wer' (default) or 'cer'. The CSV column is still named 'wer'.",
    ),
):
    test_dir = Path(test_dir).resolve()
    if not test_dir.exists():
        raise typer.BadParameter(f"Directory not found: {test_dir}")
    if strict and not filter_perfect:
        raise typer.BadParameter("--strict requires --filter-perfect")
    if metric not in {"wer", "cer"}:
        raise typer.BadParameter("--metric must be 'wer' or 'cer'")

    parsed_slices = [parse_slice(s) for s in slices]
    logger.info(f"Test dir: {test_dir}")
    logger.info(f"Slices: {[slice_label(s) for s in parsed_slices]}")
    logger.info(f"Language: {lang} | GPU: {gpu} | Batch size: {batch_size} | Metric: {metric.upper()}")
    if filter_perfect:
        logger.info(f"Filter: perfect transcription ({'strict' if strict else 'per-aligner'})")

    results_df = run_benchmark(
        test_dir=test_dir,
        slices=parsed_slices,
        language=lang,
        batch_size=batch_size,
        gpu=gpu,
        whisper_model_name=whisper_model,
        filter_perfect=filter_perfect,
        strict=strict,
        metric=metric,
    )

    if not results_df.empty:
        suffix = ""
        if filter_perfect:
            suffix = ".strict" if strict else ".filtered"
        # Tag the output with the model slug when a non-default ASR is used,
        # so finetune runs don't overwrite the baseline bench_results file.
        from dataprep.whisper_finetunes import WHISPER_FINETUNES
        model_tag = ""
        for ft in WHISPER_FINETUNES.values():
            if ft["hf"] == whisper_model:
                model_tag = f".{ft['slug']}"
                break
        out_path = test_dir / f"bench_results{suffix}{model_tag}.csv"
        results_df.to_csv(out_path, index=False)
        logger.info(f"Results saved → {out_path}")
        print_stats(results_df, filter_perfect=filter_perfect, strict=strict)
    else:
        logger.warning("Empty results — nothing saved.")


if __name__ == "__main__":
    app()