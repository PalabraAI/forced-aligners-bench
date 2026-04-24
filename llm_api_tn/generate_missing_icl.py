#!/usr/bin/env python3
"""Generate ICL artifacts for the 5 FLEURS languages missing from seed.

Runs in parallel via ThreadPoolExecutor. Skips validation (fully automated).
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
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

from llm_api_tn.generate_icl import generate_icl  # noqa: E402

TARGETS = [
    ("Russian", "ru-RU"),
    ("Brazilian Portuguese", "pt-BR"),
    ("Dutch", "nl-NL"),
    ("Polish", "pl-PL"),
    ("Turkish", "tr-TR"),
]


def run_one(name: str, locale: str) -> dict:
    t0 = time.time()
    try:
        report = generate_icl(
            target_language=name,
            target_locale=locale,
            meta_model="gemini-2.5-pro",
            validate=False,
        )
        return {
            "locale": locale,
            "language": name,
            "ok": True,
            "elapsed": round(time.time() - t0, 1),
            "report": asdict(report),
        }
    except Exception as e:
        return {
            "locale": locale,
            "language": name,
            "ok": False,
            "elapsed": round(time.time() - t0, 1),
            "error": str(e),
            "traceback": traceback.format_exc(),
        }


def main():
    print(f"Generating ICL for {len(TARGETS)} languages in parallel...")
    t_total = time.time()
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(run_one, name, locale): locale for name, locale in TARGETS}
        for fut in as_completed(futures):
            result = fut.result()
            status = "OK" if result["ok"] else "FAIL"
            print(f"[{status}] {result['locale']} ({result['language']}) "
                  f"in {result['elapsed']}s")
            if not result["ok"]:
                print(f"  error: {result['error']}")

    print(f"\nTotal elapsed: {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
