# Seamless forced-alignment benchmark — unified results (22 FLEURS languages)

Seamless UnitY2 forced alignment, benchmarked via the WER-on-crops methodology in `README.md`. All rows produced by one uniform pipeline:
- Ground truth normalized at data-prep time via Gemini (`llm_api_tn` in `lightest` mode) so `transcription` matches Whisper's spoken form (e.g. `2025` → `twenty twenty five`); `transcription_raw` preserves the original.
- Seamless-only alignment extraction (`meta.seamless.csv`).
- Bench: slice `[1:-1]`, Whisper large-v3-turbo re-transcribe, `--filter-perfect` (keep rows where seamless reconstructed GT exactly).
- Metric: whitespace-WER from `jiwer` for most languages, **CER** for Korean, Japanese and Mandarin Chinese (no reliable whitespace word boundaries — ja and zh have no spaces at all, ko's eojeol/particle splits drift across tokenizers). This matches Whisper's published FLEURS convention for ja/zh/th. Both are reported in the same column below — see the `Metric` column.

`Whisper large-v3` is the reference whisper-large-v3 WER/CER on the full FLEURS test split (`whisper_metrics.csv`) — a floor for what any crop-reconstruction approach can reach. Δ is the alignment-induced penalty on top (crop-bench mean − Whisper-v3 reference).

`Transcriber` names the ASR model used for the crop re-transcription step. By default this is `whisper-large-v3`. For Vietnamese, Hindi and Danish, a language-specific Whisper finetune was also tried (`PhoWhisper-large`, `Vaani-hi`, `CoRal-da`); each beat baseline Whisper-v3 on a same-pipeline FLEURS gate, so each gets a second row showing the finetune crop-bench numbers.

| Transcriber | Language | Code | Metric | Mean | Median | N | Whisper large-v3 | Δ vs whisper |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| whisper-large-v3 | Spanish | es | WER | 0.0938 | 0.0435 | 908 | 0.0280 | +0.0658 |
| whisper-large-v3 | German | de | WER | 0.0821 | 0.0526 | 858 | 0.0490 | +0.0331 |
| whisper-large-v3 | Korean | ko | CER | 0.1079 | 0.0647 | 382 | 0.0310 | +0.0769 |
| whisper-large-v3 | Portuguese | pt | WER | 0.1624 | 0.0667 | 918 | 0.0400 | +0.1224 |
| whisper-large-v3 | Turkish | tr | WER | 0.1101 | 0.0714 | 740 | 0.0670 | +0.0431 |
| whisper-large-v3 | Indonesian | id | WER | 0.1174 | 0.0728 | 682 | 0.0600 | +0.0574 |
| whisper-large-v3 | Russian | ru | WER | 0.1040 | 0.0769 | 775 | 0.0500 | +0.0540 |
| whisper-large-v3 | Japanese | ja | CER | 0.1630 | 0.0822 | 385 | 0.0480 | +0.1150 |
| whisper-large-v3 | English | en | WER | 0.1087 | 0.0833 | 647 | 0.0410 | +0.0677 |
| whisper-large-v3 | Ukrainian | uk | WER | 0.1192 | 0.0909 | 750 | 0.0640 | +0.0552 |
| whisper-large-v3 | Polish | pl | WER | 0.1357 | 0.0909 | 758 | 0.0460 | +0.0897 |
| whisper-large-v3 | French | fr | WER | 0.1318 | 0.0952 | 668 | 0.0530 | +0.0788 |
| whisper-large-v3 | Finnish | fi | WER | 0.1484 | 0.0952 | 913 | 0.0770 | +0.0714 |
| whisper-large-v3 | Dutch | nl | WER | 0.1294 | 0.0984 | 364 | 0.0520 | +0.0774 |
| whisper-large-v3 | Romanian | ro | WER | 0.1499 | 0.1111 | 883 | 0.0820 | +0.0679 |
| whisper-large-v3 | Swedish | sv | WER | 0.1725 | 0.1176 | 759 | 0.0760 | +0.0965 |
| whisper-large-v3 | Slovak | sk | WER | 0.1632 | 0.1213 | 792 | 0.0920 | +0.0712 |
| whisper-large-v3 | Mandarin | zh | CER | 0.2045 | 0.1364 | 905 | 0.0770 | +0.1275 |
| whisper-large-v3 | Czech | cs | WER | 0.1971 | 0.1579 | 718 | 0.1010 | +0.0961 |
| whisper-large-v3 | Danish | da | WER | 0.2129 | 0.1765 | 927 | 0.1200 | +0.0929 |
| CoRal-da | Danish | da | WER | 0.1927 | 0.1667 | 927 | 0.1200 | +0.0727 |
| whisper-large-v3 | Vietnamese | vi | WER | 0.5244 | 0.3182 | 853 | 0.0870 | +0.4374 |
| PhoWhisper-large | Vietnamese | vi | WER | 0.1904 | 0.1667 | 853 | 0.0870 | +0.1034 |
| whisper-large-v3 | Hindi | hi | WER | 0.4164 | 0.3333 | 418 | 0.1700 | +0.2464 |
| Vaani-hi | Hindi | hi | WER | 0.1753 | 0.1429 | 418 | 0.1700 | +0.0053 |

## Heatmap

![Seamless WER heatmap](results_all_heatmap.png)

Two columns: best-achieved seamless median WER/CER per language (finetune value when one was used, base Whisper-v3 otherwise) and the Whisper-large-v3 FLEURS reference floor. Rows sorted by best median (best at top). ★ marks languages where a finetune ASR was used; the table above lists both base and finetune rows for those.

## Notes

- Korean, Japanese and Mandarin Chinese are scored as CER. Under WER ko/ja looked catastrophic (ko median 0.18, ja median 1.0) because seamless's tokenization for these languages doesn't line up with FLEURS' ground-truth whitespace splits — for ja and zh there's nothing to align on at all, since the language has no spaces. Under CER ko/ja fall back into the normal range (ko ~0.06, ja ~0.08), in line with the older `RESULTS_SUMMARY.md` numbers (ko 0.067, ja 0.148); zh is added under the same convention.
- Vietnamese / Hindi / Danish use a **language-specific Whisper finetune** for the crop-transcription step (`vinai/PhoWhisper-large`, `ARTPARK-IISc/whisper-large-v3-vaani-hindi`, `CoRal-project/roest-v3-whisper-1.5b`). Each was first measured on the full FLEURS test set with our normalization pipeline — all three beat whisper-large-v3-turbo on that gate (vi: 0.105 vs 0.163 median; hi: 0.083 vs 0.308; da: 0.100 vs 0.133), so each was promoted to the crop bench. Effect: vi median 0.318 → 0.167, hi median 0.333 → 0.143, da median 0.176 → 0.167. The vi std collapsed from 1.41 → 0.14 — PhoWhisper does not learn the YouTube-spam priors that Whisper-v3 falls into when uncertain (~28% of vi crops were spam under Whisper-v3; under PhoWhisper that's effectively zero).
- Hindi also gets Devanagari schwa deletion at TN time (`dataprep/transcript_norm.py`) so the char sequence the aligner sees matches the actual acoustic content; Whisper-side hypothesis is schwa-deleted symmetrically at WER time. Hindi's ICL was flagged at 59% cross-model agreement so some TN noise remains in the headline.
- Vietnamese also gets `underthesea`-based lexical-word joining (`mặt khác` → `mặtkhác`) at TN time so the aligner emits multi-syllable lexical words rather than per-syllable units; the same transformation runs on Whisper output before WER.
- Mandarin Chinese keeps FLEURS' per-character whitespace (`邓 迪 大 学`) in `meta.csv` on purpose — it's what drives Seamless's char-level segmentation. At CER time the spaces between adjacent CJK characters are collapsed in both reference and hypothesis (`normalize_for_metric` in `dataprep/transcript_norm.py`) so the score is computed on the actual char stream rather than counting GT pseudo-spaces against Whisper's space-free output.
- Mandarin error breakdown — three systematic non-alignment artifacts account for ~28% of crops and pull the median from ~0.103 (clean subset) to the headline 0.136:
  - **Latin proper-noun transliteration (16% of crops, biggest effect).** When the crop contains Latin chars (e.g. `tayyip`, `Pamela Ferguson`, `Dunlap broadsides`, `university of dundee`), median CER is 0.355 vs 0.118 for pure-Chinese crops. Gemini lightest-TN preserves Latin proper nouns; Whisper-v3 transliterates the audio to Mandarin chars (`tayyip` → `塔伊普`, *Tǎ-yī-pǔ*) — audio content is correct, characters differ entirely → CER 1.0. TN-policy choice: the zh-CN ICL doesn't convert Latin → Hanzi.
  - **Digit-format mismatch (16% of crops, ~2× median CER).** 142 crops have GT in Chinese-character digits and Whisper output in Arabic digits (or vice-versa). Median CER 0.25 vs overall 0.136. The zh-CN ICL rule normalizes `1537` → `一五三七` (digit-by-digit per the phone-number convention), but Whisper-v3 outputs Arabic digits naturally. Pure asymmetry — same spoken content, different orthography.
  - **Whisper-v3 YouTube-spam priors (0.7% of crops, catastrophic on those rows).** 6 crops, all CER ≈ 1.0. Mid-length audio (5–13s) gets replaced by training-data spam: `请不吝点赞 订阅 转发...` (Mingjing donate-subscribe pattern, ×3), `中文字幕志愿者 杨茜茜 / 李宗盛` (Chinese subtitle-group credits, ×2), `优优独播剧场——YoYo Television Series Exclusive` (streaming branding). Same pathology Vietnamese had pre-PhoWhisper finetune.
## LaTeX

Same data as the table above, formatted for LaTeX (booktabs).

```latex
\begin{table}[h]
\centering
\caption{Seamless forced-alignment benchmark on FLEURS test, 22 languages. Crop-bench (slice $[1{:}{-}1]$, \texttt{--filter-perfect}); WER for all languages except Korean, Japanese and Mandarin Chinese which are scored as CER.}
\label{tab:seamless-fleurs}
\small
\begin{tabular}{l l l l r r r r r}
\toprule
Transcriber & Language & Code & Metric & Mean & Median & $N$ & Whisper-v3 ref & $\Delta$ \\
\midrule
\texttt{whisper-large-v3} & Spanish & es & WER & 0.0938 & 0.0435 & 908 & 0.0280 & $+0.0658$ \\
\texttt{whisper-large-v3} & German & de & WER & 0.0821 & 0.0526 & 858 & 0.0490 & $+0.0331$ \\
\texttt{whisper-large-v3} & Korean & ko & CER & 0.1079 & 0.0647 & 382 & 0.0310 & $+0.0769$ \\
\texttt{whisper-large-v3} & Portuguese & pt & WER & 0.1624 & 0.0667 & 918 & 0.0400 & $+0.1224$ \\
\texttt{whisper-large-v3} & Turkish & tr & WER & 0.1101 & 0.0714 & 740 & 0.0670 & $+0.0431$ \\
\texttt{whisper-large-v3} & Indonesian & id & WER & 0.1174 & 0.0728 & 682 & 0.0600 & $+0.0574$ \\
\texttt{whisper-large-v3} & Russian & ru & WER & 0.1040 & 0.0769 & 775 & 0.0500 & $+0.0540$ \\
\texttt{whisper-large-v3} & Japanese & ja & CER & 0.1630 & 0.0822 & 385 & 0.0480 & $+0.1150$ \\
\texttt{whisper-large-v3} & English & en & WER & 0.1087 & 0.0833 & 647 & 0.0410 & $+0.0677$ \\
\texttt{whisper-large-v3} & Ukrainian & uk & WER & 0.1192 & 0.0909 & 750 & 0.0640 & $+0.0552$ \\
\texttt{whisper-large-v3} & Polish & pl & WER & 0.1357 & 0.0909 & 758 & 0.0460 & $+0.0897$ \\
\texttt{whisper-large-v3} & French & fr & WER & 0.1318 & 0.0952 & 668 & 0.0530 & $+0.0788$ \\
\texttt{whisper-large-v3} & Finnish & fi & WER & 0.1484 & 0.0952 & 913 & 0.0770 & $+0.0714$ \\
\texttt{whisper-large-v3} & Dutch & nl & WER & 0.1294 & 0.0984 & 364 & 0.0520 & $+0.0774$ \\
\texttt{whisper-large-v3} & Romanian & ro & WER & 0.1499 & 0.1111 & 883 & 0.0820 & $+0.0679$ \\
\texttt{whisper-large-v3} & Swedish & sv & WER & 0.1725 & 0.1176 & 759 & 0.0760 & $+0.0965$ \\
\texttt{whisper-large-v3} & Slovak & sk & WER & 0.1632 & 0.1213 & 792 & 0.0920 & $+0.0712$ \\
\texttt{whisper-large-v3} & Mandarin & zh & CER & 0.2045 & 0.1364 & 905 & 0.0770 & $+0.1275$ \\
\texttt{whisper-large-v3} & Czech & cs & WER & 0.1971 & 0.1579 & 718 & 0.1010 & $+0.0961$ \\
\texttt{whisper-large-v3} & Danish & da & WER & 0.2129 & 0.1765 & 927 & 0.1200 & $+0.0929$ \\
\texttt{CoRal-da} & Danish & da & WER & 0.1927 & 0.1667 & 927 & 0.1200 & $+0.0727$ \\
\texttt{whisper-large-v3} & Vietnamese & vi & WER & 0.5244 & 0.3182 & 853 & 0.0870 & $+0.4374$ \\
\texttt{PhoWhisper-large} & Vietnamese & vi & WER & 0.1904 & 0.1667 & 853 & 0.0870 & $+0.1034$ \\
\texttt{whisper-large-v3} & Hindi & hi & WER & 0.4164 & 0.3333 & 418 & 0.1700 & $+0.2464$ \\
\texttt{Vaani-hi} & Hindi & hi & WER & 0.1753 & 0.1429 & 418 & 0.1700 & $+0.0053$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Duration vs WER correlation

Spearman correlation between full-sample duration (s) and WER on the inner-words crop, computed across all 16003 crops in the 22 languages: **ρ = -0.019** (p = 1.55e-02). Negative means longer samples → lower WER.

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
| Mandarin | zh | 905 | -0.046 | 0.168 |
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

Hexbin = density of (duration, WER) pairs across all 22 languages (WER clipped at 1.5 for readability — affects ja and a few vi outliers). Red line = median WER per duration decile, shaded band = IQR.

### Per-language scatter

![Per-language WER vs duration](results_all_duration_facets.png)

Blue points = individual crops. Red line = OLS fit. Green line = median WER per duration octile.

### Per-language ρ

![Spearman ρ bar chart](results_all_duration_corr.png)
