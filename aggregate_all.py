#!/usr/bin/env python3
"""Aggregate seamless-only WER stats across all FLEURS languages.

Single methodology everywhere:
- Transcriptions normalized via Gemini (lightest mode) at data-prep time,
  matching Whisper's spoken form.
- Seamless UnitY2 forced alignment, slice [1:-1] (drop first and last word),
  Whisper large-v3-turbo re-transcription on each crop, per-utterance WER.
- Filter: `--filter-perfect` (keep rows where seamless reconstructed GT
  exactly; no strict-intersection since only seamless is run on this set).

Writes `RESULTS_ALL.md` and a matplotlib heatmap at `results_all_heatmap.png`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent
DATA_DIR = REPO / "cache" / "data" / "fleurs"
OUT_MD = REPO / "RESULTS_ALL.md"
OUT_PNG = REPO / "results_all_heatmap.png"
OUT_DUR_FACETS = REPO / "results_all_duration_facets.png"
OUT_DUR_AGG = REPO / "results_all_duration_aggregate.png"
OUT_DUR_CORR = REPO / "results_all_duration_corr.png"
WHISPER_METRICS_CSV = REPO / "whisper_metrics.csv"

import sys as _sys
_sys.path.insert(0, str(REPO))
from dataprep.whisper_finetunes import WHISPER_FINETUNES

LANGS: dict[str, str] = {
    "en": "English", "es": "Spanish", "fr": "French", "ru": "Russian",
    "de": "German", "tr": "Turkish", "ko": "Korean", "ja": "Japanese",
    "zh": "Mandarin", "hi": "Hindi",
    "pt": "Portuguese", "nl": "Dutch", "pl": "Polish", "uk": "Ukrainian",
    "ro": "Romanian", "vi": "Vietnamese", "fi": "Finnish", "sv": "Swedish",
    "da": "Danish", "cs": "Czech", "sk": "Slovak", "id": "Indonesian",
}

# Per-language scoring metric. Char-level for languages without reliable
# whitespace word boundaries; matches Whisper's FLEURS convention for ja/zh/th
# and is what makes Korean comparable across aligners with different tokenizers.
LANG_METRIC: dict[str, str] = {"ko": "CER", "ja": "CER", "zh": "CER"}


def metric_for(code: str) -> str:
    return LANG_METRIC.get(code, "WER")


def load_whisper_v3_fleurs() -> dict[str, float]:
    """{language_name: fractional WER/CER} for whisper-large-v3 on FLEURS."""
    df = pd.read_csv(WHISPER_METRICS_CSV)
    fleurs = df[df["Dataset"].str.upper() == "FLEURS"]
    return {row["Language"]: float(row["large-v3"]) / 100.0 for _, row in fleurs.iterrows()}


def collect() -> pd.DataFrame:
    whisper_ref = load_whisper_v3_fleurs()
    rows = []
    for code, name in LANGS.items():
        csv = DATA_DIR / code / "test" / "bench_results.filtered.csv"
        if not csv.exists():
            print(f"SKIP: {csv} missing")
            continue
        df = pd.read_csv(csv)
        sub = df[(df["aligner_type"] == "seamless") & (df["slice"] == "1:-1")]
        if sub.empty:
            print(f"SKIP: no seamless rows in {csv}")
            continue

        ft_short = ft_fleurs = ft_mean = ft_median = ft_n = None
        ft = WHISPER_FINETUNES.get(code)
        if ft is not None:
            slug = ft["slug"]
            ft_short = ft["short"]
            fleurs_eval = DATA_DIR / code / "test" / f"meta.{slug}.fleurs_eval.csv"
            if fleurs_eval.exists():
                fe = pd.read_csv(fleurs_eval)
                metric_col = "cer" if metric_for(code) == "CER" else "wer"
                if metric_col in fe.columns:
                    ft_fleurs = round(float(fe[metric_col].median()), 4)
            ft_bench = DATA_DIR / code / "test" / f"bench_results.filtered.{slug}.csv"
            if ft_bench.exists():
                fb = pd.read_csv(ft_bench)
                fb = fb[(fb["aligner_type"] == "seamless") & (fb["slice"] == "1:-1")]
                if not fb.empty:
                    ft_mean = round(float(fb["wer"].mean()), 4)
                    ft_median = round(float(fb["wer"].median()), 4)
                    ft_n = int(len(fb))

        rows.append({
            "language": name,
            "code": code,
            "metric": metric_for(code),
            "mean": round(sub["wer"].mean(), 4),
            "median": round(sub["wer"].median(), 4),
            "n": int(len(sub)),
            "whisper_v3": whisper_ref.get(name),
            "ft_short": ft_short,
            "ft_fleurs": ft_fleurs,
            "ft_mean": ft_mean,
            "ft_median": ft_median,
            "ft_n": ft_n,
        })
    return pd.DataFrame(rows)


def collect_per_crop() -> pd.DataFrame:
    """One row per (lang, utterance) — bench WER joined with meta duration.

    Columns: code, language, path, wer, duration.
    """
    parts = []
    for code, name in LANGS.items():
        bench_csv = DATA_DIR / code / "test" / "bench_results.filtered.csv"
        meta_csv = DATA_DIR / code / "test" / "meta.csv"
        if not bench_csv.exists() or not meta_csv.exists():
            continue
        bench = pd.read_csv(bench_csv)
        bench = bench[(bench["aligner_type"] == "seamless") & (bench["slice"] == "1:-1")]
        if bench.empty:
            continue
        meta = pd.read_csv(meta_csv)[["path_abs", "duration"]]
        merged = bench.merge(meta, left_on="path", right_on="path_abs", how="inner")
        merged["code"] = code
        merged["language"] = name
        parts.append(merged[["code", "language", "path", "wer", "duration"]])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def compute_duration_corr(per_crop: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for code, grp in per_crop.groupby("code", sort=False):
        rho, p = spearmanr(grp["duration"], grp["wer"])
        rows.append({
            "code": code,
            "language": grp["language"].iloc[0],
            "n": len(grp),
            "spearman_rho": round(float(rho), 4),
            "p_value": float(p),
        })
    return pd.DataFrame(rows).sort_values("spearman_rho", ascending=False).reset_index(drop=True)


def render_duration_section(corr: pd.DataFrame, n_total: int, rho_global: float, p_global: float) -> str:
    lines = [
        "",
        "## Duration vs WER correlation",
        "",
        f"Spearman correlation between full-sample duration (s) and WER on the inner-words crop, computed across all {n_total} crops in the {len(LANGS)} languages: **ρ = {rho_global:+.3f}** (p = {p_global:.2e}). Negative means longer samples → lower WER.",
        "",
        "Per-language summary (sorted by ρ; bold ρ has p < 0.05):",
        "",
        "| Language | Code | N | Spearman ρ | p-value |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for r in corr.itertuples(index=False):
        rho_fmt = f"**{r.spearman_rho:+.3f}**" if r.p_value < 0.05 else f"{r.spearman_rho:+.3f}"
        p_fmt = f"{r.p_value:.2e}" if r.p_value < 0.01 else f"{r.p_value:.3f}"
        lines.append(f"| {r.language} | {r.code} | {r.n} | {rho_fmt} | {p_fmt} |")
    lines += [
        "",
        "**Headline**: no meaningful correlation. Globally ρ is essentially zero, and per-language coefficients all sit in a narrow band around zero — half slightly positive, half slightly negative, none crossing |ρ| = 0.15. Within FLEURS' fairly tight duration distribution (~5-20s), how long an utterance is doesn't predict whether seamless's word boundaries hold up.",
        "",
        "### Aggregate trend",
        "",
        "![Duration vs WER, all crops combined](results_all_duration_aggregate.png)",
        "",
        f"Hexbin = density of (duration, WER) pairs across all {len(LANGS)} languages (WER clipped at 1.5 for readability — affects ja and a few vi outliers). Red line = median WER per duration decile, shaded band = IQR.",
        "",
        "### Per-language scatter",
        "",
        "![Per-language WER vs duration](results_all_duration_facets.png)",
        "",
        "Blue points = individual crops. Red line = OLS fit. Green line = median WER per duration octile.",
        "",
        "### Per-language ρ",
        "",
        "![Spearman ρ bar chart](results_all_duration_corr.png)",
        "",
    ]
    return "\n".join(lines)


def render_md(df: pd.DataFrame) -> str:
    lines = [
        f"# Seamless forced-alignment benchmark — unified results ({len(LANGS)} FLEURS languages)",
        "",
        "Seamless UnitY2 forced alignment, benchmarked via the WER-on-crops "
        "methodology in `README.md`. All rows produced by one uniform pipeline:",
        "- Ground truth normalized at data-prep time via Gemini (`llm_api_tn` in "
        "`lightest` mode) so `transcription` matches Whisper's spoken form "
        "(e.g. `2025` → `twenty twenty five`); `transcription_raw` preserves the "
        "original.",
        "- Seamless-only alignment extraction (`meta.seamless.csv`).",
        "- Bench: slice `[1:-1]`, Whisper large-v3-turbo re-transcribe, "
        "`--filter-perfect` (keep rows where seamless reconstructed GT exactly).",
        "- Metric: whitespace-WER from `jiwer` for most languages, **CER** "
        "for Korean, Japanese and Mandarin Chinese (no reliable whitespace "
        "word boundaries — ja and zh have no spaces at all, ko's eojeol/"
        "particle splits drift across tokenizers). This matches Whisper's "
        "published FLEURS convention for ja/zh/th. Both are reported in the "
        "same column below — see the `Metric` column.",
        "",
        "`Whisper large-v3` is the reference whisper-large-v3 WER/CER on the "
        "full FLEURS test split (`whisper_metrics.csv`) — a floor for what "
        "any crop-reconstruction approach can reach. Δ is the alignment-induced "
        "penalty on top (crop-bench mean − Whisper-v3 reference).",
        "",
        "`Transcriber` names the ASR model used for the crop re-transcription "
        "step. By default this is `whisper-large-v3`. For Vietnamese, Hindi "
        "and Danish, a language-specific Whisper finetune was also tried "
        "(`PhoWhisper-large`, `Vaani-hi`, `CoRal-da`); each beat baseline "
        "Whisper-v3 on a same-pipeline FLEURS gate, so each gets a second "
        "row showing the finetune crop-bench numbers.",
        "",
        "| Transcriber | Language | Code | Metric | Mean | Median | N | Whisper large-v3 | Δ vs whisper |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    df_sorted = df.sort_values("median").reset_index(drop=True)
    for r in df_sorted.itertuples(index=False):
        has_ref = r.whisper_v3 is not None and not pd.isna(r.whisper_v3)
        has_ft_mean = r.ft_mean is not None and not pd.isna(r.ft_mean)
        has_ft_median = r.ft_median is not None and not pd.isna(r.ft_median)
        has_ft_short = isinstance(r.ft_short, str) and bool(r.ft_short)
        ref_str = f"{r.whisper_v3:.4f}" if has_ref else "—"

        # Base (whisper-large-v3) row — always emitted.
        delta = f"{r.mean - r.whisper_v3:+.4f}" if has_ref else "—"
        lines.append(
            f"| whisper-large-v3 | {r.language} | {r.code} | {r.metric} | "
            f"{r.mean:.4f} | {r.median:.4f} | {r.n} | {ref_str} | {delta} |"
        )
        # Finetune row — only when present.
        if has_ft_short and has_ft_mean and has_ft_median:
            delta_ft = f"{r.ft_mean - r.whisper_v3:+.4f}" if has_ref else "—"
            n_ft = int(r.ft_n) if (r.ft_n is not None and not pd.isna(r.ft_n)) else r.n
            lines.append(
                f"| {r.ft_short} | {r.language} | {r.code} | {r.metric} | "
                f"{r.ft_mean:.4f} | {r.ft_median:.4f} | {n_ft} | {ref_str} | {delta_ft} |"
            )
    lines += [
        "",
        "## Heatmap",
        "",
        "![Seamless WER heatmap](results_all_heatmap.png)",
        "",
        "Two columns: best-achieved seamless median WER/CER per language "
        "(finetune value when one was used, base Whisper-v3 otherwise) and "
        "the Whisper-large-v3 FLEURS reference floor. Rows sorted by best "
        "median (best at top). ★ marks languages where a finetune ASR was "
        "used; the table above lists both base and finetune rows for those.",
        "",
        "## Notes",
        "",
        "- Korean, Japanese and Mandarin Chinese are scored as CER. Under "
        "WER ko/ja looked catastrophic (ko median 0.18, ja median 1.0) "
        "because seamless's tokenization for these languages doesn't line "
        "up with FLEURS' ground-truth whitespace splits — for ja and zh "
        "there's nothing to align on at all, since the language has no "
        "spaces. Under CER ko/ja fall back into the normal range (ko ~0.06, "
        "ja ~0.08), in line with the older `RESULTS_SUMMARY.md` numbers (ko "
        "0.067, ja 0.148); zh is added under the same convention.",
        "- Vietnamese / Hindi / Danish use a **language-specific Whisper "
        "finetune** for the crop-transcription step (`vinai/PhoWhisper-large`, "
        "`ARTPARK-IISc/whisper-large-v3-vaani-hindi`, "
        "`CoRal-project/roest-v3-whisper-1.5b`). Each was first measured on "
        "the full FLEURS test set with our normalization pipeline — all three "
        "beat whisper-large-v3-turbo on that gate (vi: 0.105 vs 0.163 median; "
        "hi: 0.083 vs 0.308; da: 0.100 vs 0.133), so each was promoted to the "
        "crop bench. Effect: vi median 0.318 → 0.167, hi median 0.333 → 0.143, "
        "da median 0.176 → 0.167. The vi std collapsed from 1.41 → 0.14 — "
        "PhoWhisper does not learn the YouTube-spam priors that Whisper-v3 "
        "falls into when uncertain (~28% of vi crops were spam under "
        "Whisper-v3; under PhoWhisper that's effectively zero).",
        "- Hindi also gets Devanagari schwa deletion at TN time "
        "(`dataprep/transcript_norm.py`) so the char sequence the aligner sees "
        "matches the actual acoustic content; Whisper-side hypothesis is "
        "schwa-deleted symmetrically at WER time. Hindi's ICL was flagged at "
        "59% cross-model agreement so some TN noise remains in the headline.",
        "- Vietnamese also gets `underthesea`-based lexical-word joining "
        "(`mặt khác` → `mặtkhác`) at TN time so the aligner emits multi-"
        "syllable lexical words rather than per-syllable units; the same "
        "transformation runs on Whisper output before WER.",
        "- Mandarin Chinese keeps FLEURS' per-character whitespace "
        "(`邓 迪 大 学`) in `meta.csv` on purpose — it's what drives "
        "Seamless's char-level segmentation. At CER time the spaces between "
        "adjacent CJK characters are collapsed in both reference and "
        "hypothesis (`normalize_for_metric` in `dataprep/transcript_norm.py`) "
        "so the score is computed on the actual char stream rather than "
        "counting GT pseudo-spaces against Whisper's space-free output.",
        "- Mandarin error breakdown — three systematic non-alignment "
        "artifacts account for ~28% of crops and pull the median from "
        "~0.103 (clean subset) to the headline 0.136:",
        "  - **Latin proper-noun transliteration (16% of crops, biggest "
        "effect).** When the crop contains Latin chars (e.g. `tayyip`, "
        "`Pamela Ferguson`, `Dunlap broadsides`, `university of dundee`), "
        "median CER is 0.355 vs 0.118 for pure-Chinese crops. Gemini "
        "lightest-TN preserves Latin proper nouns; Whisper-v3 transliterates "
        "the audio to Mandarin chars (`tayyip` → `塔伊普`, *Tǎ-yī-pǔ*) — "
        "audio content is correct, characters differ entirely → CER 1.0. "
        "TN-policy choice: the zh-CN ICL doesn't convert Latin → Hanzi.",
        "  - **Digit-format mismatch (16% of crops, ~2× median CER).** 142 "
        "crops have GT in Chinese-character digits and Whisper output in "
        "Arabic digits (or vice-versa). Median CER 0.25 vs overall 0.136. "
        "The zh-CN ICL rule normalizes `1537` → `一五三七` (digit-by-digit "
        "per the phone-number convention), but Whisper-v3 outputs Arabic "
        "digits naturally. Pure asymmetry — same spoken content, different "
        "orthography.",
        "  - **Whisper-v3 YouTube-spam priors (0.7% of crops, catastrophic "
        "on those rows).** 6 crops, all CER ≈ 1.0. Mid-length audio (5–13s) "
        "gets replaced by training-data spam: `请不吝点赞 订阅 转发...` "
        "(Mingjing donate-subscribe pattern, ×3), `中文字幕志愿者 杨茜茜 / "
        "李宗盛` (Chinese subtitle-group credits, ×2), `优优独播剧场——YoYo "
        "Television Series Exclusive` (streaming branding). Same pathology "
        "Vietnamese had pre-PhoWhisper finetune.",
        "",
    ]
    return "\n".join(lines)


def render_duration_facets(per_crop: pd.DataFrame, corr: pd.DataFrame, path: Path) -> None:
    """5 x 5 small-multiples grid: per-language WER vs duration scatter + LOWESS-ish trend."""
    codes = list(LANGS.keys())  # preserve insertion order
    n_langs = len(codes)
    cols = 5
    rows = (n_langs + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 2.6 * rows), sharex=True)
    axes = axes.flatten()
    rho_lookup = corr.set_index("code")["spearman_rho"].to_dict()

    for ax, code in zip(axes, codes):
        sub = per_crop[per_crop["code"] == code]
        if sub.empty:
            ax.set_visible(False)
            continue
        x = sub["duration"].values
        y = sub["wer"].values
        ax.scatter(x, y, s=4, alpha=0.25, color="#4477aa", linewidths=0)
        # Linear regression line for visual reference
        if len(x) >= 2 and np.std(x) > 0:
            slope, intercept = np.polyfit(x, y, 1)
            xx = np.linspace(x.min(), x.max(), 50)
            ax.plot(xx, slope * xx + intercept, color="#cc3311", lw=1.2)
        # Bin-mean overlay for the actual trend (10 quantile bins)
        try:
            bins = pd.qcut(sub["duration"], q=8, duplicates="drop")
            agg = sub.groupby(bins, observed=True).agg(
                d=("duration", "mean"), w=("wer", "median")
            ).dropna()
            ax.plot(agg["d"], agg["w"], color="#117733", lw=1.4, marker="o", ms=3)
        except ValueError:
            pass
        rho = rho_lookup.get(code, float("nan"))
        ax.set_title(f"{LANGS[code]} ({code})  ρ={rho:+.2f}", fontsize=9)
        ax.set_ylim(0, min(1.5, max(0.5, np.percentile(y, 98) * 1.1)))
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

    for ax in axes[n_langs:]:
        ax.set_visible(False)
    fig.supxlabel("Sample duration (s)")
    fig.supylabel("WER on inner-words crop [1:-1] (CER for ko/ja)")
    fig.suptitle(
        "Per-language: WER vs sample duration (red = OLS, green = median per duration octile)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0.02, 0.02, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_duration_aggregate(per_crop: pd.DataFrame, path: Path) -> None:
    """All langs combined: hexbin density + global median trend per duration octile."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x = per_crop["duration"].values
    y = per_crop["wer"].clip(upper=1.5).values  # clip outliers for readability
    hb = ax.hexbin(x, y, gridsize=40, cmap="Blues", mincnt=1, bins="log")
    fig.colorbar(hb, ax=ax, label="log(crop count)")
    bins = pd.qcut(per_crop["duration"], q=10, duplicates="drop")
    agg = per_crop.assign(_b=bins).groupby("_b", observed=True).agg(
        d=("duration", "mean"),
        med=("wer", "median"),
        q1=("wer", lambda s: s.quantile(0.25)),
        q3=("wer", lambda s: s.quantile(0.75)),
    )
    ax.plot(agg["d"], agg["med"], color="#cc3311", lw=2, marker="o", label="median WER (per duration decile)")
    ax.fill_between(agg["d"], agg["q1"], agg["q3"], color="#cc3311", alpha=0.15, label="IQR")
    rho, p = spearmanr(per_crop["duration"], per_crop["wer"])
    ax.set_title(
        f"All {len(LANGS)} langs combined: WER vs sample duration\n"
        f"Spearman ρ = {rho:+.3f} (p = {p:.2e}, n = {len(per_crop)})",
        fontsize=11,
    )
    ax.set_xlabel("Sample duration (s)")
    ax.set_ylabel("WER (CER for ko/ja) on inner-words crop [1:-1], clipped at 1.5")
    ax.set_ylim(-0.02, 1.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_duration_corr_bar(corr: pd.DataFrame, path: Path) -> None:
    """Sorted bar chart of per-language Spearman ρ."""
    df = corr.sort_values("spearman_rho").reset_index(drop=True)
    colors = ["#cc3311" if r > 0 else "#4477aa" for r in df["spearman_rho"]]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(df) + 1))
    ax.barh(range(len(df)), df["spearman_rho"], color=colors)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels([f"{r.language} ({r.code})" for r in df.itertuples(index=False)], fontsize=9)
    ax.axvline(0, color="black", lw=0.8)
    for i, r in enumerate(df.itertuples(index=False)):
        sig = "*" if r.p_value < 0.05 else ""
        ax.text(
            r.spearman_rho + (0.01 if r.spearman_rho >= 0 else -0.01),
            i,
            f"{r.spearman_rho:+.2f}{sig}",
            va="center",
            ha="left" if r.spearman_rho >= 0 else "right",
            fontsize=8,
        )
    ax.set_xlabel("Spearman ρ (duration vs WER)")
    ax.set_title("Per-language correlation: sample duration vs inner-crop WER\n(* = p < 0.05)", fontsize=10)
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_heatmap(df: pd.DataFrame, path: Path) -> None:
    """Heatmap of best-achieved seamless median per language vs Whisper-v3 ref.

    For Vietnamese / Hindi / Danish the displayed seamless-median value is
    the finetune crop-bench result (the best we achieved); language label is
    starred ★ to flag the swap. Sort order is by best-achieved median.
    """

    def best(r):
        if r.ft_median is not None and not pd.isna(r.ft_median):
            return float(r.ft_median), True
        return float(r.median), False

    rows = []
    for r in df.itertuples(index=False):
        bm, used_ft = best(r)
        rows.append((bm, used_ft, r))
    rows.sort(key=lambda t: t[0])

    labels = []
    data = []
    for bm, used_ft, r in rows:
        marker = " ★" if used_ft else ""
        labels.append(f"{r.language} ({r.code}, {r.metric}){marker}")
        ref = r.whisper_v3 if r.whisper_v3 is not None else np.nan
        data.append([bm, ref])
    data = np.array(data)
    cols = ["Seamless median (best)", "Whisper large-v3 ref"]

    fig, ax = plt.subplots(figsize=(6.4, max(6, 0.33 * len(rows))))
    vmax = float(np.nanmax(data))
    im = ax.imshow(data, aspect="auto", cmap="YlOrRd", vmin=0, vmax=vmax)

    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=20, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if np.isnan(val):
                txt, color = "—", "black"
            else:
                txt = f"{val:.3f}"
                color = "white" if val > vmax * 0.55 else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=8)

    cbar = fig.colorbar(im, ax=ax, shrink=0.75)
    cbar.set_label("WER / CER (fraction)")

    ax.set_title(
        "Seamless median (best transcriber) on FLEURS vs Whisper large-v3 ref\n"
        "★ = language-specific Whisper finetune used (PhoWhisper-large, Vaani-hi, CoRal-da)\n"
        "ko/ja: CER; others: WER. Pipeline: TN-normalized GT, seamless align, filter-perfect, slice [1:-1]",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def render_latex_table(df: pd.DataFrame) -> str:
    """LaTeX (booktabs) version of the main markdown table.

    Same row layout as the markdown: `whisper-large-v3` row for every
    language, plus an extra row for the language-specific finetune where
    one was used. Sorted by base median (matches markdown ordering).
    """
    lines = [
        "## LaTeX",
        "",
        "Same data as the table above, formatted for LaTeX (booktabs).",
        "",
        "```latex",
        r"\begin{table}[h]",
        r"\centering",
        rf"\caption{{Seamless forced-alignment benchmark on FLEURS test, {len(LANGS)} languages. "
        r"Crop-bench (slice $[1{:}{-}1]$, \texttt{--filter-perfect}); WER for all "
        r"languages except Korean, Japanese and Mandarin Chinese which are "
        r"scored as CER.}",
        r"\label{tab:seamless-fleurs}",
        r"\small",
        r"\begin{tabular}{l l l l r r r r r}",
        r"\toprule",
        r"Transcriber & Language & Code & Metric & Mean & Median & $N$ & "
        r"Whisper-v3 ref & $\Delta$ \\",
        r"\midrule",
    ]

    def _fnum(v) -> str:
        if v is None or pd.isna(v):
            return "---"
        return f"{v:.4f}"

    def _fdelta(v) -> str:
        if v is None or pd.isna(v):
            return "---"
        return f"${v:+.4f}$"

    df_sorted = df.sort_values("median").reset_index(drop=True)
    for r in df_sorted.itertuples(index=False):
        has_ref = r.whisper_v3 is not None and not pd.isna(r.whisper_v3)
        has_ft_mean = r.ft_mean is not None and not pd.isna(r.ft_mean)
        has_ft_median = r.ft_median is not None and not pd.isna(r.ft_median)
        has_ft_short = isinstance(r.ft_short, str) and bool(r.ft_short)
        ref_str = _fnum(r.whisper_v3)
        delta_base = _fdelta(r.mean - r.whisper_v3) if has_ref else "---"

        lines.append(
            rf"\texttt{{whisper-large-v3}} & {r.language} & {r.code} & "
            rf"{r.metric} & {r.mean:.4f} & {r.median:.4f} & {r.n} & "
            rf"{ref_str} & {delta_base} \\"
        )
        if has_ft_short and has_ft_mean and has_ft_median:
            ft_short_tex = r.ft_short.replace("_", r"\_")
            n_ft = int(r.ft_n) if (r.ft_n is not None and not pd.isna(r.ft_n)) else r.n
            delta_ft = _fdelta(r.ft_mean - r.whisper_v3) if has_ref else "---"
            lines.append(
                rf"\texttt{{{ft_short_tex}}} & {r.language} & {r.code} & "
                rf"{r.metric} & {r.ft_mean:.4f} & {r.ft_median:.4f} & {n_ft} & "
                rf"{ref_str} & {delta_ft} \\"
            )

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    df = collect()
    per_crop = collect_per_crop()
    corr = compute_duration_corr(per_crop)
    rho_g, p_g = spearmanr(per_crop["duration"], per_crop["wer"])

    md_top = render_md(df)
    md_latex = render_latex_table(df)
    md_dur = render_duration_section(corr, len(per_crop), float(rho_g), float(p_g))
    OUT_MD.write_text(md_top + md_latex + md_dur)

    render_heatmap(df, OUT_PNG)
    render_duration_facets(per_crop, corr, OUT_DUR_FACETS)
    render_duration_aggregate(per_crop, OUT_DUR_AGG)
    render_duration_corr_bar(corr, OUT_DUR_CORR)

    print(f"Wrote {OUT_MD} ({len(df)} lang rows, {len(per_crop)} crop rows)")
    print(f"Wrote {OUT_PNG}, {OUT_DUR_FACETS}, {OUT_DUR_AGG}, {OUT_DUR_CORR}")
    print(f"Global Spearman ρ = {rho_g:+.4f} (p = {p_g:.2e})")


if __name__ == "__main__":
    main()
