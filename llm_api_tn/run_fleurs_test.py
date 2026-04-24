#!/usr/bin/env python3
"""Run normalize-fleurs on the test split for all 10 FLEURS languages.

Language-level parallelism via threads (each language runs normalize_sync with
its own internal chunk-level concurrency). Total concurrent Gemini calls
= outer pool × inner concurrency. Kept small to avoid rate limits.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Load .env
_env = Path(__file__).parent / ".env"
if _env.exists():
    for line in _env.read_text().splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

sys.path.insert(0, str(Path(__file__).parent))

from loguru import logger

from llm_api_tn.batch import (
    flatten_sync_results,
    normalize_sync,
    repair_unaligned,
)
from llm_api_tn.validate import validate_pair
from run import FLEURS_LOCALE_MAP, _read_fleurs_tsv, _write_fleurs_normalized_tsv  # noqa: E402

FLEURS_ROOT = Path("/mnt/dssnnfs/data/cls/mt/fleurs/data")
SPLIT = "test"
MODEL = "gemini-2.5-flash"
INNER_CONCURRENCY = 12
OUTER_PARALLELISM = 5  # languages at once
CHUNK_SIZE = 10
MODE = os.environ.get("TN_MODE", "full")  # full | light | lightest


def run_one_language(fleurs_locale: str) -> dict:
    icl_locale = FLEURS_LOCALE_MAP[fleurs_locale]
    tsv_path = FLEURS_ROOT / fleurs_locale / f"{SPLIT}.tsv"
    rows = _read_fleurs_tsv(tsv_path)
    texts = [r[2] for r in rows]

    t0 = time.time()
    logger.info(f"[{fleurs_locale}] starting: {len(rows)} rows (mode={MODE})")

    results = normalize_sync(
        lang=icl_locale,
        sentences=texts,
        model=MODEL,
        chunk_size=CHUNK_SIZE,
        concurrency=INNER_CONCURRENCY,
        mode=MODE,
    )

    n_failed = sum(1 for r in results if r.error)
    if n_failed:
        logger.warning(f"[{fleurs_locale}] repairing {n_failed} unaligned chunks")
        results = repair_unaligned(icl_locale, results, model=MODEL, mode=MODE)

    originals, normalized, flags = flatten_sync_results(results)

    cleaned: list[str] = []
    val_flags: list[dict] = []
    for i, (orig, norm) in enumerate(zip(originals, normalized)):
        vr = validate_pair(orig, norm)
        cleaned.append(vr.cleaned)
        if vr.flags:
            val_flags.append({"row": i, "flags": vr.flags})

    out_path = FLEURS_ROOT / fleurs_locale / f"{SPLIT}_normalized.tsv"
    _write_fleurs_normalized_tsv(out_path, rows, cleaned)

    elapsed = time.time() - t0
    logger.info(
        f"[{fleurs_locale}] DONE: {len(rows)} rows in {elapsed:.1f}s, "
        f"chunk_errors={n_failed}, validation_flags={len(val_flags)}"
    )

    return {
        "fleurs_locale": fleurs_locale,
        "icl_locale": icl_locale,
        "n_rows": len(rows),
        "n_chunk_errors": n_failed,
        "n_validation_flags": len(val_flags),
        "elapsed": round(elapsed, 1),
        "out_path": str(out_path),
    }


def main():
    locales = list(FLEURS_LOCALE_MAP.keys())
    logger.info(f"Running FLEURS {SPLIT} normalization for {len(locales)} languages")
    t_total = time.time()

    summaries: list[dict] = []
    with ThreadPoolExecutor(max_workers=OUTER_PARALLELISM) as pool:
        futures = {pool.submit(run_one_language, loc): loc for loc in locales}
        for fut in as_completed(futures):
            try:
                summaries.append(fut.result())
            except Exception as e:
                loc = futures[fut]
                logger.error(f"[{loc}] FAILED: {e}")
                summaries.append({"fleurs_locale": loc, "error": str(e)})

    total = time.time() - t_total
    logger.info(f"All done in {total:.1f}s")

    print("\n=== Summary ===")
    print(f"{'locale':<10} {'rows':>6} {'chunk_err':>10} {'val_flags':>10} {'elapsed':>9}")
    print("-" * 55)
    for s in sorted(summaries, key=lambda x: x.get("fleurs_locale", "")):
        if "error" in s:
            print(f"{s['fleurs_locale']:<10} ERROR: {s['error']}")
        else:
            print(
                f"{s['fleurs_locale']:<10} {s['n_rows']:>6} "
                f"{s['n_chunk_errors']:>10} {s['n_validation_flags']:>10} "
                f"{s['elapsed']:>8.1f}s"
            )
    print(f"\nTotal wall time: {total:.1f}s")


if __name__ == "__main__":
    main()
