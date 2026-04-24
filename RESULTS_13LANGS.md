# Seamless benchmark — 13 additional FLEURS languages

Seamless UnitY2 forced alignment, benchmarked via the WER-on-crops methodology described in `README.md`. Normalized transcriptions from LLM text normalization (lightest mode, `transcription_raw` preserves the original). Not cross-aligner comparable — qwen3 / whisperx were not extracted for these languages (see `test_20_langs.plan.md`).

`WER (large-v3)` is the reference whisper-large-v3 WER on the full FLEURS test split (from `whisper_metrics.csv`) — a floor for what any crop-reconstruction approach can reach. Bench WER above it is the alignment-induced penalty.

| Language | BCP-47 | Aligner | Slice | Mean WER | Median WER | N crops | WER (large-v3) | Variant |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| Czech | cs | seamless | 1:-1 | 0.1971 | 0.1579 | 718 | 0.1010 | filtered |
| Danish | da | seamless | 1:-1 | 0.2129 | 0.1765 | 927 | 0.1200 | filtered |
| Finnish | fi | seamless | 1:-1 | 0.1484 | 0.0952 | 913 | 0.0770 | filtered |
| Indonesian | id | seamless | 1:-1 | 0.1174 | 0.0728 | 682 | 0.0600 | filtered |
| Dutch | nl | seamless | 1:-1 | 0.1294 | 0.0984 | 364 | 0.0520 | filtered |
| Polish | pl | seamless | 1:-1 | 0.1357 | 0.0909 | 758 | 0.0460 | filtered |
| Portuguese | pt | seamless | 1:-1 | 0.1624 | 0.0667 | 918 | 0.0400 | filtered |
| Romanian | ro | seamless | 1:-1 | 0.1499 | 0.1111 | 883 | 0.0820 | filtered |
| Slovak | sk | seamless | 1:-1 | 0.1632 | 0.1213 | 792 | 0.0920 | filtered |
| Swedish | sv | seamless | 1:-1 | 0.1725 | 0.1176 | 759 | 0.0760 | filtered |
| Turkish | tr | seamless | 1:-1 | 0.1101 | 0.0714 | 740 | 0.0670 | filtered |
| Ukrainian | uk | seamless | 1:-1 | 0.1192 | 0.0909 | 750 | 0.0640 | filtered |
| Vietnamese | vi | seamless | 1:-1 | 0.5134 | 0.3208 | 853 | 0.0870 | filtered |

Source CSVs:
- `cache/data/fleurs/cs/test/bench_results.filtered.csv`
- `cache/data/fleurs/da/test/bench_results.filtered.csv`
- `cache/data/fleurs/fi/test/bench_results.filtered.csv`
- `cache/data/fleurs/id/test/bench_results.filtered.csv`
- `cache/data/fleurs/nl/test/bench_results.filtered.csv`
- `cache/data/fleurs/pl/test/bench_results.filtered.csv`
- `cache/data/fleurs/pt/test/bench_results.filtered.csv`
- `cache/data/fleurs/ro/test/bench_results.filtered.csv`
- `cache/data/fleurs/sk/test/bench_results.filtered.csv`
- `cache/data/fleurs/sv/test/bench_results.filtered.csv`
- `cache/data/fleurs/tr/test/bench_results.filtered.csv`
- `cache/data/fleurs/uk/test/bench_results.filtered.csv`
- `cache/data/fleurs/vi/test/bench_results.filtered.csv`
