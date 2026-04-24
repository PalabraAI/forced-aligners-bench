"""FLEURS dataset helpers: locale mapping + TSV I/O.

Kept in the package so ops scripts can depend on it without importing run.py
(and inheriting its Typer CLI surface).
"""

from __future__ import annotations

from pathlib import Path

# Default on-disk root for the FLEURS corpus on this machine.
FLEURS_ROOT_DEFAULT = Path("/mnt/dssnnfs/data/cls/mt/fleurs/data")

# FLEURS directory name → our ICL locale code (the one used under icl/{locale}/).
FLEURS_LOCALE_MAP: dict[str, str] = {
    "en_us": "en-US",
    "ru_ru": "ru-RU",
    "de_de": "de-DE",
    "es_419": "es-MX",
    "fr_fr": "fr-FR",
    "pt_br": "pt-BR",
    "it_it": "it-IT",
    "nl_nl": "nl-NL",
    "pl_pl": "pl-PL",
    "tr_tr": "tr-TR",
}


def read_fleurs_tsv(tsv_path: Path | str) -> list[list[str]]:
    """Read a FLEURS TSV (no header, 7 cols, tab-separated).

    Tolerates short rows by right-padding to 7 columns with empty strings.
    Returns a list of row lists.
    """
    tsv_path = Path(tsv_path)
    rows: list[list[str]] = []
    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 7:
                parts = parts + [""] * (7 - len(parts))
            rows.append(parts)
    return rows


def write_fleurs_normalized_tsv(
    out_path: Path | str,
    rows: list[list[str]],
    normalized_full: list[str],
) -> None:
    """Write an 8-column TSV: original 7 FLEURS cols + text_normalized_full as col 7.

    Cell contents are sanitized — any tab/CR/LF inside a cell is replaced with
    a space to preserve TSV integrity (the model could theoretically emit
    either).
    """
    out_path = Path(out_path)
    if len(rows) != len(normalized_full):
        raise ValueError(
            f"rows ({len(rows)}) and normalized ({len(normalized_full)}) must match"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row, norm in zip(rows, normalized_full):
            row_out = list(row[:7]) + [norm]
            row_out = [
                c.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                for c in row_out
            ]
            f.write("\t".join(row_out) + "\n")
