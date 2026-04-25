# Seamless forced-alignment benchmark — unified results (21 FLEURS languages)

Seamless UnitY2 forced alignment, benchmarked via the WER-on-crops methodology in `README.md`. All rows produced by one uniform pipeline:
- Ground truth normalized at data-prep time via Gemini (`llm_api_tn` in `lightest` mode) so `transcription` matches Whisper's spoken form (e.g. `2025` → `twenty twenty five`); `transcription_raw` preserves the original.
- Seamless-only alignment extraction (`meta.seamless.csv`).
- Bench: slice `[1:-1]`, Whisper large-v3-turbo re-transcribe, `--filter-perfect` (keep rows where seamless reconstructed GT exactly).
- Metric: whitespace-WER from `jiwer` for most languages, **CER** for Korean and Japanese (no reliable whitespace word boundaries — ja has no spaces at all, ko's eojeol/particle splits drift across tokenizers). This matches Whisper's published FLEURS convention for ja/zh/th. Both are reported in the same column below — see the `Metric` column.

`Whisper large-v3` is the reference whisper-large-v3 WER/CER on the full FLEURS test split (`whisper_metrics.csv`) — a floor for what any crop-reconstruction approach can reach. Δ is the alignment-induced penalty on top.

| Language | Code | Metric | Mean | Median | N | Whisper large-v3 | Δ vs whisper |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Spanish | es | WER | 0.0938 | 0.0435 | 908 | 0.0280 | +0.0658 |
| German | de | WER | 0.0821 | 0.0526 | 858 | 0.0490 | +0.0331 |
| Korean | ko | CER | 0.1079 | 0.0647 | 382 | 0.0310 | +0.0769 |
| Portuguese | pt | WER | 0.1624 | 0.0667 | 918 | 0.0400 | +0.1224 |
| Turkish | tr | WER | 0.1101 | 0.0714 | 740 | 0.0670 | +0.0431 |
| Indonesian | id | WER | 0.1174 | 0.0728 | 682 | 0.0600 | +0.0574 |
| Russian | ru | WER | 0.1040 | 0.0769 | 775 | 0.0500 | +0.0540 |
| Japanese | ja | CER | 0.1630 | 0.0822 | 385 | 0.0480 | +0.1150 |
| English | en | WER | 0.1087 | 0.0833 | 647 | 0.0410 | +0.0677 |
| Ukrainian | uk | WER | 0.1192 | 0.0909 | 750 | 0.0640 | +0.0552 |
| Polish | pl | WER | 0.1357 | 0.0909 | 758 | 0.0460 | +0.0897 |
| French | fr | WER | 0.1318 | 0.0952 | 668 | 0.0530 | +0.0788 |
| Finnish | fi | WER | 0.1484 | 0.0952 | 913 | 0.0770 | +0.0714 |
| Dutch | nl | WER | 0.1294 | 0.0984 | 364 | 0.0520 | +0.0774 |
| Romanian | ro | WER | 0.1499 | 0.1111 | 883 | 0.0820 | +0.0679 |
| Swedish | sv | WER | 0.1725 | 0.1176 | 759 | 0.0760 | +0.0965 |
| Slovak | sk | WER | 0.1632 | 0.1213 | 792 | 0.0920 | +0.0712 |
| Czech | cs | WER | 0.1971 | 0.1579 | 718 | 0.1010 | +0.0961 |
| Danish | da | WER | 0.2129 | 0.1765 | 927 | 0.1200 | +0.0929 |
| Vietnamese | vi | WER | 0.5244 | 0.3182 | 853 | 0.0870 | +0.4374 |
| Hindi | hi | WER | 0.4164 | 0.3333 | 418 | 0.1700 | +0.2464 |

## Heatmap

![Seamless WER heatmap](results_all_heatmap.png)

Columns: seamless mean WER, seamless median WER, whisper-large-v3 reference. Rows sorted by seamless mean (best at top). YlOrRd scale.

## Notes

- Korean and Japanese are scored as CER. Under WER both looked catastrophic (ko median 0.18, ja median 1.0) because seamless's tokenization for these languages doesn't line up with FLEURS' ground-truth whitespace splits — for ja there's nothing to align on at all, since the language has no spaces. Under CER both fall back into the normal range (ko ~0.06, ja ~0.08), in line with the older `RESULTS_SUMMARY.md` numbers (ko 0.067, ja 0.148).
- Hindi (0.33 median WER) is the remaining hard case. The most recent run applies Devanagari schwa deletion to the transcript before alignment (`dataprep/transcript_norm.py`) so the char sequence the aligner sees matches the actual acoustic content; Whisper-side hypothesis is schwa-deleted symmetrically at WER time. The schwa fix moved CER down meaningfully (~0.17 → ~0.10 on mid rows in A/B) but WER stayed flat because Hindi WER is dominated by Whisper word-substitution noise on long inner-word crops, not by schwa drift. Hindi's ICL was also flagged at 59% cross-model agreement — part of that headline is TN noise.
- Vietnamese (0.32 median) gets `underthesea`-based lexical-word joining (`mặt khác` → `mặtkhác`) so the aligner emits multi-syllable lexical words rather than per-syllable units; the same transformation is applied to Whisper output before WER. The median moved marginally (~0.32 → 0.32) because the headline slice is `[1:-1]` — most of the audio span is inside the crop regardless of token granularity. The other failure mode here is Whisper hallucinating YouTube-style spam on short / unclear crops; that swamps the tail of the distribution.

## Duration vs WER correlation

Spearman correlation between full-sample duration (s) and WER on the inner-words crop, computed across all 15098 crops in the 21 languages: **ρ = -0.017** (p = 3.35e-02). Negative means longer samples → lower WER.

Per-language summary (sorted by ρ; bold ρ has p < 0.05):

| Language | Code | N | Spearman ρ | p-value |
| --- | --- | ---: | ---: | ---: |
| Spanish | es | 908 | **+0.101** | 2.40e-03 |
| German | de | 858 | +0.060 | 0.080 |
| Finnish | fi | 913 | +0.059 | 0.075 |
| Turkish | tr | 740 | +0.058 | 0.115 |
| Indonesian | id | 682 | +0.052 | 0.178 |
| Vietnamese | vi | 853 | +0.042 | 0.217 |
| Russian | ru | 775 | +0.041 | 0.256 |
| English | en | 647 | +0.030 | 0.451 |
| Portuguese | pt | 918 | +0.017 | 0.616 |
| Japanese | ja | 385 | -0.021 | 0.681 |
| Ukrainian | uk | 750 | -0.025 | 0.496 |
| Romanian | ro | 883 | -0.049 | 0.147 |
| Danish | da | 927 | -0.060 | 0.067 |
| Slovak | sk | 792 | -0.064 | 0.070 |
| Hindi | hi | 418 | -0.083 | 0.090 |
| Korean | ko | 382 | -0.085 | 0.096 |
| Czech | cs | 718 | **-0.093** | 0.013 |
| Polish | pl | 758 | **-0.103** | 4.50e-03 |
| Dutch | nl | 364 | **-0.106** | 0.043 |
| French | fr | 668 | **-0.111** | 4.04e-03 |
| Swedish | sv | 759 | **-0.132** | 2.64e-04 |

**Headline**: no meaningful correlation. Globally ρ is essentially zero, and per-language coefficients all sit in a narrow band around zero — half slightly positive, half slightly negative, none crossing |ρ| = 0.15. Within FLEURS' fairly tight duration distribution (~5-20s), how long an utterance is doesn't predict whether seamless's word boundaries hold up.

### Aggregate trend

![Duration vs WER, all crops combined](results_all_duration_aggregate.png)

Hexbin = density of (duration, WER) pairs across all 21 languages (WER clipped at 1.5 for readability — affects ja and a few vi outliers). Red line = median WER per duration decile, shaded band = IQR.

### Per-language scatter

![Per-language WER vs duration](results_all_duration_facets.png)

Blue points = individual crops. Red line = OLS fit. Green line = median WER per duration octile.

### Per-language ρ

![Spearman ρ bar chart](results_all_duration_corr.png)
