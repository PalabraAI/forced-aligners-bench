"""Gemini pipeline: (a) Batch API for bulk jobs, (b) parallel sync for small jobs.

Wraps `google-genai`. Batch path covers section 8 of the design doc; sync path
is for immediate runs (e.g. < 10K sentences) where the batch turnaround is a
bigger cost than the tokens.
"""

from __future__ import annotations

import json
import os
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from llm_api_tn.prompt import Mode, build_prompt

TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


# ── Client ────────────────────────────────────────────────────────────────────

def _get_client():
    """Lazy-import google-genai so import of this module doesn't require the SDK."""
    from google import genai  # type: ignore
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is required")
    return genai.Client(api_key=api_key)


# ── JSONL build ───────────────────────────────────────────────────────────────

@dataclass
class BatchRequest:
    """One logical request: chunk_key + the source sentences for that chunk."""
    key: str
    sentences: list[str]


def _chunked(items: list, size: int):
    for i in range(0, len(items), size):
        yield i, items[i:i + size]


def build_batch_jsonl(
    lang: str,
    sentences: list[str],
    output_path: Path | str,
    chunk_size: int = 10,
    run_id: str | None = None,
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    mode: Mode = "full",
) -> tuple[Path, list[BatchRequest]]:
    """Build a Gemini Batch API JSONL where each line bundles `chunk_size` sentences.

    Returns the output path and the list of BatchRequest descriptors (used to
    re-align responses with their input sentences).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = run_id or uuid.uuid4().hex[:8]

    requests: list[BatchRequest] = []
    n_chunks = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for chunk_idx, (start, chunk) in enumerate(_chunked(sentences, chunk_size)):
            system_prompt, user_message = build_prompt(lang, chunk, mode=mode)
            key = f"{lang}-{run_id}-chunk{chunk_idx:06d}"
            req = {
                "key": key,
                "request": {
                    "contents": [
                        {"role": "user", "parts": [{"text": user_message}]}
                    ],
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "generation_config": {
                        "temperature": temperature,
                        "max_output_tokens": max_output_tokens,
                    },
                },
            }
            f.write(json.dumps(req, ensure_ascii=False) + "\n")
            requests.append(BatchRequest(key=key, sentences=list(chunk)))
            n_chunks += 1

    logger.info(
        f"Wrote {output_path} ({len(sentences)} sentences, {n_chunks} requests, "
        f"chunk_size={chunk_size}, run_id={run_id})"
    )
    return output_path, requests


# ── Submit / poll / download ──────────────────────────────────────────────────

def submit_batch(
    jsonl_path: Path | str,
    model: str = "gemini-2.5-flash",
    display_name: str | None = None,
):
    """Upload the JSONL and create a batch job. Returns the job object."""
    from google.genai import types  # type: ignore

    client = _get_client()
    jsonl_path = Path(jsonl_path)

    uploaded = client.files.upload(file=str(jsonl_path))
    logger.info(f"Uploaded {jsonl_path} → {getattr(uploaded, 'name', uploaded)}")

    if display_name is None:
        display_name = f"tn-{uuid.uuid4().hex[:8]}"

    # `src` accepts either a File object or its URI/name depending on SDK version.
    src = getattr(uploaded, "name", None) or getattr(uploaded, "uri", None) or uploaded
    job = client.batches.create(
        model=model,
        src=src,
        config=types.CreateBatchJobConfig(display_name=display_name),
    )
    state = _state_name(job)
    logger.info(f"Batch job created: name={job.name} state={state}")
    return job


def _state_name(job) -> str:
    s = getattr(job, "state", None)
    return getattr(s, "name", str(s))


def poll_batch(job_name: str, interval_seconds: int = 30):
    """Block until the batch job reaches a terminal state. Returns the final job."""
    client = _get_client()
    while True:
        job = client.batches.get(name=job_name)
        state = _state_name(job)
        logger.info(f"Batch {job_name}: {state}")
        if state in TERMINAL_STATES:
            return job
        time.sleep(interval_seconds)


def download_results(job) -> list[dict]:
    """Download the result JSONL of a completed batch job.

    The Gemini Batch API writes results to a file referenced by `job.dest`.
    This function downloads that file, parses each line as JSON, and returns
    the list sorted by request key.
    """
    client = _get_client()
    dest = getattr(job, "dest", None) or getattr(job, "output_file", None)
    if dest is None:
        raise RuntimeError(
            f"Completed batch job has no result file: {job}"
        )

    # dest may be either a File object, a URI, or a resource name.
    file_ref = getattr(dest, "name", None) or dest
    raw = client.files.download(file=file_ref)
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8")
    else:
        text = str(raw)

    results: list[dict] = []
    for line in text.splitlines():
        if line.strip():
            results.append(json.loads(line))
    results.sort(key=lambda r: r.get("key", ""))
    logger.info(f"Downloaded {len(results)} results from batch job")
    return results


# ── Response parsing ──────────────────────────────────────────────────────────

def _extract_response_text(result: dict) -> str | None:
    """Extract the text from a Gemini batch result entry."""
    if "error" in result and result["error"]:
        return None
    response = result.get("response") or {}
    candidates = response.get("candidates") or []
    if not candidates:
        return None
    parts = (candidates[0].get("content") or {}).get("parts") or []
    for part in parts:
        if "text" in part:
            return part["text"]
    return None


def parse_out_lines(text: str) -> list[str]:
    """Extract one entry per OUT: line, preserving order.

    One OUT: line == one normalized sentence. Non-OUT lines (echoed IN: lines,
    commentary, blank separators) are ignored. Only when NO OUT: markers are
    found do we fall back to the raw non-empty lines — this case is logged
    as a warning because the output format contract was broken.
    """
    out_lines: list[str] = []
    for raw in text.strip().splitlines():
        stripped = raw.strip()
        if stripped.upper().startswith("OUT:"):
            out_lines.append(stripped[4:].strip())
    if out_lines:
        return out_lines
    fallback = [l.strip() for l in text.strip().splitlines() if l.strip()]
    logger.warning(
        f"parse_out_lines: no OUT: markers in response — falling back to "
        f"{len(fallback)} raw line(s). Response may be malformed."
    )
    return fallback


def parse_responses(
    results: list[dict],
    requests: list[BatchRequest],
) -> dict[str, dict]:
    """Align batch results with their original inputs.

    Returns a dict keyed by BatchRequest.key with values:
        {
          "originals": [...],
          "normalized": [...] or None,
          "raw_text": str | None,
          "error": str | None,
          "aligned": bool,  # True iff output count matches input count
        }
    """
    by_key = {r["key"]: r for r in results}
    out: dict[str, dict] = {}
    for req in requests:
        result = by_key.get(req.key)
        if result is None:
            out[req.key] = {
                "originals": req.sentences,
                "normalized": None,
                "raw_text": None,
                "error": "missing",
                "aligned": False,
            }
            continue

        err = result.get("error")
        if err:
            out[req.key] = {
                "originals": req.sentences,
                "normalized": None,
                "raw_text": None,
                "error": str(err),
                "aligned": False,
            }
            continue

        text = _extract_response_text(result)
        if text is None:
            out[req.key] = {
                "originals": req.sentences,
                "normalized": None,
                "raw_text": None,
                "error": "empty_response",
                "aligned": False,
            }
            continue

        normalized = parse_out_lines(text)
        aligned = len(normalized) == len(req.sentences)
        out[req.key] = {
            "originals": req.sentences,
            "normalized": normalized if aligned else None,
            "raw_text": text,
            "error": None if aligned else "line_count_mismatch",
            "aligned": aligned,
        }
    return out


# ── End-to-end helper ─────────────────────────────────────────────────────────

def run_batch_pipeline(
    lang: str,
    sentences: list[str],
    work_dir: Path | str,
    model: str = "gemini-2.5-flash",
    chunk_size: int = 10,
    poll_interval_seconds: int = 30,
    mode: Mode = "full",
) -> dict[str, dict]:
    """Build, submit, poll, download, and parse a batch in one call.

    Returns the parsed response dict (key → {originals, normalized, ...}).
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    run_id = uuid.uuid4().hex[:8]

    jsonl_path = work_dir / f"batch_input_{lang}_{run_id}.jsonl"
    _, requests = build_batch_jsonl(
        lang=lang,
        sentences=sentences,
        output_path=jsonl_path,
        chunk_size=chunk_size,
        run_id=run_id,
        mode=mode,
    )

    job = submit_batch(jsonl_path, model=model, display_name=f"tn-{lang}-{run_id}")
    job = poll_batch(job.name, interval_seconds=poll_interval_seconds)

    state = _state_name(job)
    if state != "JOB_STATE_SUCCEEDED":
        raise RuntimeError(f"Batch job ended in non-success state: {state}")

    results = download_results(job)
    results_path = work_dir / f"batch_results_{lang}_{run_id}.jsonl"
    with open(results_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info(f"Saved raw results to {results_path}")

    return parse_responses(results, requests)


# ── Sync (parallel) path ─────────────────────────────────────────────────────

def _sync_generate_one(
    client,
    model: str,
    system_prompt: str,
    user_message: str,
    temperature: float,
    max_output_tokens: int,
    max_retries: int = 4,
) -> str:
    """One sync generate_content call with exponential backoff on transient errors."""
    from google.genai import types  # type: ignore
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                    max_output_tokens=max_output_tokens,
                ),
            )
            text = getattr(resp, "text", None)
            if text is None:
                candidates = getattr(resp, "candidates", None) or []
                if candidates:
                    parts = getattr(candidates[0].content, "parts", [])
                    text = "".join(getattr(p, "text", "") for p in parts)
            if text:
                return text
            raise RuntimeError("empty response")
        except Exception as e:  # includes rate-limit, network, 5xx
            last_err = e
            if attempt == max_retries:
                break
            delay = (2 ** attempt) + random.random()
            logger.warning(f"sync call failed (attempt {attempt + 1}): {e}; retrying in {delay:.1f}s")
            time.sleep(delay)
    raise RuntimeError(f"sync call failed after {max_retries + 1} attempts: {last_err}")


@dataclass
class SyncChunkResult:
    chunk_idx: int
    originals: list[str]
    normalized: list[str] | None  # aligned output; None if unalignable
    raw_text: str | None
    error: str | None


def normalize_sync(
    lang: str,
    sentences: list[str],
    model: str = "gemini-2.5-flash",
    chunk_size: int = 10,
    concurrency: int = 8,
    temperature: float = 0.0,
    max_output_tokens: int = 2048,
    progress_cb=None,
    mode: Mode = "full",
) -> list[SyncChunkResult]:
    """Normalize sentences via parallel sync Gemini calls.

    Returns one SyncChunkResult per input chunk, ordered by chunk_idx. Each
    result holds `chunk_size` originals and either aligned normalized outputs
    or an error string.

    `progress_cb(completed, total)` is called after each chunk completes (if provided).
    """
    client = _get_client()
    chunks: list[tuple[int, list[str]]] = [
        (idx, list(chunk)) for idx, chunk in enumerate(_chunk_iter(sentences, chunk_size))
    ]
    total = len(chunks)
    results: list[SyncChunkResult | None] = [None] * total

    def _run(chunk_idx: int, chunk: list[str]) -> SyncChunkResult:
        system_prompt, user_message = build_prompt(lang, chunk, mode=mode)
        try:
            raw = _sync_generate_one(
                client=client,
                model=model,
                system_prompt=system_prompt,
                user_message=user_message,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except Exception as e:
            return SyncChunkResult(
                chunk_idx=chunk_idx,
                originals=chunk,
                normalized=None,
                raw_text=None,
                error=str(e),
            )
        normalized = parse_out_lines(raw)
        aligned = len(normalized) == len(chunk)
        return SyncChunkResult(
            chunk_idx=chunk_idx,
            originals=chunk,
            normalized=normalized if aligned else None,
            raw_text=raw,
            error=None if aligned else f"line_count_mismatch: got {len(normalized)}, expected {len(chunk)}",
        )

    completed = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(_run, idx, chunk): idx for idx, chunk in chunks}
        for fut in as_completed(futures):
            result = fut.result()
            results[result.chunk_idx] = result
            completed += 1
            if progress_cb:
                progress_cb(completed, total)

    return [r for r in results if r is not None]


def _chunk_iter(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def repair_unaligned(
    lang: str,
    results: list[SyncChunkResult],
    model: str = "gemini-2.5-flash",
    max_retries: int = 2,
    mode: Mode = "full",
) -> list[SyncChunkResult]:
    """Re-submit failed/unaligned chunks one sentence at a time."""
    client = _get_client()
    repaired: list[SyncChunkResult] = []

    for result in results:
        if result.normalized is not None and result.error is None:
            repaired.append(result)
            continue
        # Re-submit each sentence individually
        fixed_outputs: list[str] = []
        any_failed = False
        for orig in result.originals:
            try:
                system_prompt, user_message = build_prompt(lang, [orig], mode=mode)
                raw = _sync_generate_one(
                    client=client, model=model,
                    system_prompt=system_prompt, user_message=user_message,
                    temperature=0.0, max_output_tokens=512,
                    max_retries=max_retries,
                )
                lines = parse_out_lines(raw)
                fixed_outputs.append(lines[0] if lines else orig)
            except Exception as e:
                logger.warning(f"repair failed for chunk {result.chunk_idx}: {e}")
                fixed_outputs.append(orig)  # fallback to original
                any_failed = True

        repaired.append(SyncChunkResult(
            chunk_idx=result.chunk_idx,
            originals=result.originals,
            normalized=fixed_outputs,
            raw_text=result.raw_text,
            error=("partial_repair" if any_failed else None),
        ))
    return repaired


def flatten_sync_results(results: list[SyncChunkResult]) -> tuple[list[str], list[str], list[dict]]:
    """Return (originals_in_order, normalized_in_order, flags_list).

    `normalized_in_order` falls back to the original text when a cell has no output.
    `flags_list` holds one dict per input sentence flagging mismatches/errors.
    """
    ordered = sorted(results, key=lambda r: r.chunk_idx)
    originals: list[str] = []
    normalized: list[str] = []
    flags: list[dict] = []
    for r in ordered:
        for i, orig in enumerate(r.originals):
            originals.append(orig)
            if r.normalized is not None and i < len(r.normalized):
                normalized.append(r.normalized[i])
                if r.error:
                    flags.append({"chunk": r.chunk_idx, "error": r.error, "original": orig})
            else:
                normalized.append(orig)
                flags.append({
                    "chunk": r.chunk_idx,
                    "error": r.error or "missing",
                    "original": orig,
                })
    return originals, normalized, flags
