import os
import sys
import json
import torch
import traceback
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from loguru import logger
import multiprocessing as mp
from typing import List, Tuple, Optional, Any, Dict

# Workaround for cuDNN not initializing on a shared GPU where another service
# (e.g. vLLM) is holding a large cuBLAS/cuDNN handle. Set in the launch script:
#   ALIGNERS_DISABLE_CUDNN=1 python extract_alignment.py ...
# Noticeable slowdown (~2x) for conv-heavy aligners but correctness is preserved.
if os.environ.get("ALIGNERS_DISABLE_CUDNN") == "1":
    torch.backends.cudnn.enabled = False

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "aligners/whisperx/"))
sys.path.append(str(ROOT / "aligners/qwen3"))
sys.path.append(str(ROOT / "aligners/seamless"))

# ── Aligner imports ────────────────────────────────────────────────────
from qwen3_asr.aligner import Qwen3Aligner
from patched_whisperx import WhisperXAligner
from seamless_unity_aligner import SeamlessUnityAligner

ALIGNER_REGISTRY: Dict[str, Any] = {
    "qwen3":    Qwen3Aligner,
    "whisperx": WhisperXAligner,
    "seamless": SeamlessUnityAligner,
}

OUTPUT_COL = "alignment"


def build_aligner(aligner_type: str, device: torch.device, **kwargs) -> Any:
    cls = ALIGNER_REGISTRY.get(aligner_type)
    if cls is None:
        raise ValueError(
            f"Unknown aligner '{aligner_type}'. "
            f"Registered: {list(ALIGNER_REGISTRY.keys())}"
        )
    return cls(device=device, **kwargs)


def align_single(
    aligner: Any,
    audio_path: str,
    transcript: str,
    language: str,
) -> Optional[List[Dict[str, Any]]]:
    try:
        out_df, _ = aligner(
            audio=audio_path,
            transcript=transcript,
            language=language,
        )
        if out_df.empty:
            return []
        cols = [c for c in ["word", "start", "end"] if c in out_df.columns]
        return out_df[cols].to_dict("records")
    except Exception:
        logger.error(f"Failed to align: {audio_path}\n{traceback.format_exc()}")
        return None


def align_job(
    gpu_id: int,
    indices: List[int],
    meta_path: str,
    output_path: str,
    aligner_type: str,
    language: str,
    aligner_kwargs: Dict[str, Any],
):
    """Worker: runs on a single GPU, processes its slice of rows."""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    if os.environ.get("ALIGNERS_DISABLE_CUDNN") == "1":
        torch.backends.cudnn.enabled = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    aligner = build_aligner(aligner_type, device=device, **aligner_kwargs)

    df = pd.read_csv(meta_path)
    df = df.loc[indices].reset_index(drop=True)

    results: List[Dict[str, Any]] = []
    for _, row in tqdm(
        df.iterrows(),
        total=len(df),
        desc=f"GPU {gpu_id}",
        leave=False,
    ):
        records = align_single(
            aligner,
            audio_path=row["path_abs"],
            transcript=row["transcription"],
            language=language,
        )
        results.append({
            "index": row.name if "index" not in row else row["index"],
            "orig_idx": indices[row.name],
            OUTPUT_COL: json.dumps(records, ensure_ascii=False) if records is not None else None,
        })

    # Write partial results to a temp file so the main process can merge
    part_path = Path(output_path).with_suffix(f".part_{gpu_id}_{os.getpid()}.csv")
    pd.DataFrame(results).to_csv(part_path, index=False)
    logger.info(f"GPU {gpu_id} (pid {os.getpid()}): wrote {len(results)} rows → {part_path}")


def merge_parts(meta_path: str, output_path: str):
    """Collect .part_*.csv files, merge into the original meta, and write final output."""
    out = Path(output_path)
    part_files = sorted(out.parent.glob(f"{out.stem}.part_*.csv"))
    if not part_files:
        logger.warning("No partial result files found — nothing to merge.")
        return

    parts = pd.concat([pd.read_csv(p) for p in part_files], ignore_index=True)
    df = pd.read_csv(meta_path)

    # Map orig_idx → alignment
    mapping = dict(zip(parts["orig_idx"], parts[OUTPUT_COL]))
    df[OUTPUT_COL] = df.index.map(mapping)

    df.to_csv(output_path, index=False)
    logger.info(f"Merged {len(parts)} alignments → {output_path}")

    # Cleanup temp files
    for p in part_files:
        p.unlink(missing_ok=True)


def run(
    meta_path: str,
    output_path: str,
    aligner_type: str,
    language: str,
    gpus_ids: List[int],
    num_proc_per_gpu: int = 1,
    aligner_kwargs: Optional[Dict[str, Any]] = None,
):
    aligner_kwargs = aligner_kwargs or {}
    df = pd.read_csv(meta_path)
    assert "path_abs" in df.columns, "CSV must contain 'path_abs' column"
    assert "transcription" in df.columns, "CSV must contain 'transcription' column"

    all_indices = list(range(len(df)))
    np.random.shuffle(all_indices)

    # Build per-process index splits
    worker_gpu_ids: List[int] = []
    for gid in gpus_ids:
        worker_gpu_ids.extend([gid] * num_proc_per_gpu)
    splits = np.array_split(all_indices, len(worker_gpu_ids))

    processes = []
    for gid, idx_chunk in zip(worker_gpu_ids, splits):
        p = mp.Process(
            target=align_job,
            args=(
                gid,
                idx_chunk.tolist(),
                meta_path,
                output_path,
                aligner_type,
                language,
                aligner_kwargs,
            ),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    merge_parts(meta_path, output_path)


# ──────────────────────────── CLI ──────────────────────────────────────
import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.command(help="Run forced alignment over a metadata CSV using one of the registered aligners.")
def extract(
    meta: Path = typer.Argument(..., help="Path to input CSV with [path_abs, transcription] columns."),
    aligner_type: str = typer.Option(..., "--aligner", "-a", help="Aligner key: qwen3 | whisperx | seamless"),
    language: str = typer.Option(..., "--lang", "-l", help="Whisper-style language code, e.g. en, ru, es."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output CSV path. Default: <meta>.{aligner}.csv"),
    gpu: Optional[List[int]] = typer.Option(
        None, "--gpu", "-g",
        help="GPU id(s). Repeat for multiple, e.g. -g 0 -g 1. Default: all available.",
    ),
    procs_per_gpu: int = typer.Option(1, "--procs-per-gpu", "-p", help="Worker processes per GPU."),
):
    if not meta.exists():
        raise typer.BadParameter(f"Meta CSV not found: {meta}")

    if aligner_type not in ALIGNER_REGISTRY:
        raise typer.BadParameter(
            f"Unknown aligner '{aligner_type}'. Available: {list(ALIGNER_REGISTRY.keys())}"
        )

    if output is None:
        output = meta.with_suffix(f".{aligner_type}.csv")

    if gpu is None:
        num_gpus = torch.cuda.device_count()
        gpu = list(range(num_gpus)) if num_gpus > 0 else []
        if not gpu:
            typer.echo("No CUDA devices found — running on CPU (single process).")
            gpu = [0]

    if torch.cuda.is_available():
        max_id = torch.cuda.device_count() - 1
        bad = [g for g in gpu if g < 0 or g > max_id]
        if bad:
            raise typer.BadParameter(f"GPU id(s) out of range 0..{max_id}: {bad}")

    typer.echo(
        f"Aligner: {aligner_type} | Language: {language} | "
        f"GPUs: {gpu} x {procs_per_gpu} proc(s) | "
        f"Input: {meta} → Output: {output}"
    )

    run(
        meta_path=str(meta),
        output_path=str(output),
        aligner_type=aligner_type,
        language=language,
        gpus_ids=gpu,
        num_proc_per_gpu=procs_per_gpu,
    )


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn", force=True)
    except Exception:
        pass
    app()

