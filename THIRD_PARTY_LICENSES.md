# Third-party licenses

This repository vendors trimmed copies of several upstream projects under
`aligners/`. Each is redistributed under its original license, reproduced
in the corresponding `LICENSE` file inside the subdirectory.

| Component | Path | Upstream | License |
|---|---|---|---|
| Qwen3-ASR / Qwen3-ForcedAligner | `aligners/qwen3/qwen3_asr/` | [QwenLM/Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) | Apache-2.0 ([LICENSE](aligners/qwen3/qwen3_asr/LICENSE)) |
| WhisperX (patched) | `aligners/whisperx/patched_whisperx/` | [m-bain/whisperX](https://github.com/m-bain/whisperX) @ `b2d50a02` | BSD-2-Clause ([LICENSE](aligners/whisperx/LICENSE)) |
| Seamless UnitY2 forced alignment extractor | `aligners/seamless/seamless_unity_aligner/deps/seamless_communication/` | [facebookresearch/seamless_communication](https://github.com/facebookresearch/seamless_communication) | MIT ([LICENSE](aligners/seamless/seamless_unity_aligner/deps/seamless_communication/LICENSE)) |
| fairseq2 (subset) | `aligners/seamless/seamless_unity_aligner/deps/fairseq2/` | [facebookresearch/fairseq2](https://github.com/facebookresearch/fairseq2) | MIT ([LICENSE](aligners/seamless/seamless_unity_aligner/deps/fairseq2/LICENSE)) |

## Notes on the vendored copies

- **Qwen3-ASR**: Trimmed to the files needed by the forced aligner. The
  Qwen3-ForcedAligner-0.6B model weights are downloaded at runtime from
  Hugging Face under the same Apache-2.0 license.

- **WhisperX**: `patched_whisperx/__init__.py` is a derivative of upstream
  whisperX (`alignment.py` / `asr.py` / `diarize.py`), with modifications.
  Per BSD-2-Clause we retain the upstream copyright notice in
  `aligners/whisperx/LICENSE`.

- **Seamless UnitY2 forced alignment extractor**: This vendored copy contains
  *only* the files reachable from the import graph of the alignment extractor
  itself (UnitY2 alignment + unit extraction + the wav2vec2 / w2v-BERT /
  fairseq2 dependencies it pulls in). Files governed by the noncommercial
  `SEAMLESS_LICENSE` (SeamlessExpressive, the unified Seamless model,
  SeamlessStreaming, PRETSSEL, etc.) have been removed and are **not**
  redistributed by this repository. The trimmed surface is exclusively
  MIT-licensed per Meta's upstream `MIT_LICENSE`.

## Datasets

- **FLEURS**: The benchmark uses the [FLEURS](https://huggingface.co/datasets/google/fleurs)
  test split, downloaded at runtime by `get_data.sh`. FLEURS is published by
  Google under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  No FLEURS audio is redistributed by this repository.

## Models downloaded at runtime

- `Qwen/Qwen3-ForcedAligner-0.6B` — Apache-2.0 (Alibaba)
- `nar_t2u_aligner` (UnitY2 alignment checkpoint) — MIT (Meta)
- `xlsr2_1b_v2` (wav2vec2 unit extractor) — MIT (Meta)
- `openai/whisper-large-v3-turbo` (judge ASR for the benchmark) — MIT (OpenAI)
- Language-specific wav2vec2 models for WhisperX — see each model card on
  Hugging Face for its license

Each model is fetched on first use and is the responsibility of the end user
to comply with its individual license.
