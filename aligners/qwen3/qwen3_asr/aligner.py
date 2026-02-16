import sys
import torch
import resampy
import torchaudio
import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger
from typing import Dict, List, Optional, Tuple, Union, Any

sys.path.insert(0, str(Path(__file__).resolve()))

# ISO 639-1 -> Qwen3 language name mapping
QWEN3_LANG_MAP = {
    "zh": "chinese",
    "yue": "cantonese",
    "en": "english",
    "fr": "french",
    "de": "german",
    "it": "italian",
    "ja": "japanese",
    "ko": "korean",
    "pt": "portuguese",
    "ru": "russian",
    "es": "spanish",
}
# also accept full names directly
QWEN3_LANG_MAP.update({v: v for v in QWEN3_LANG_MAP.values()})


class Qwen3Aligner:
    SAMPLERATE = 16000

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-ForcedAligner-0.6B",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float16,
        attn_implementation: Optional[str] = None,
    ):
        self.model_name = model_name
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        self.attn_implementation = attn_implementation
        self._model: Optional[Any] = None  # lazy

    def _get_model(self):
        if self._model is None:
            from qwen_asr import Qwen3ForcedAligner

            logger.info(f"Loading Qwen3ForcedAligner from {self.model_name} on {self.device}")
            kwargs = dict(
                dtype=self.dtype,
                device_map=str(self.device),
            )
            if self.attn_implementation:
                kwargs["attn_implementation"] = self.attn_implementation
            self._model = Qwen3ForcedAligner.from_pretrained(self.model_name, **kwargs)
        return self._model

    @staticmethod
    def _resolve_language(language: str) -> str:
        lang = language.lower().strip()
        resolved = QWEN3_LANG_MAP.get(lang)
        if resolved is None:
            raise ValueError(
                f"Unsupported language '{language}'. "
                f"Supported: {list(QWEN3_LANG_MAP.keys())}"
            )
        return resolved

    def prepare_audio(self, audio: Union[str, Path, dict, np.ndarray, torch.Tensor]) -> np.ndarray:
        """Normalize any audio input to 1D float32 numpy array at 16 kHz."""
        if isinstance(audio, dict):
            samples, sr = audio["samples"], audio["samplerate"]
            if isinstance(samples, torch.Tensor):
                samples = samples.numpy()
            if samples.ndim == 2:
                samples = samples.mean(axis=0 if samples.shape[0] < samples.shape[1] else 1)
            if sr != self.SAMPLERATE:
                samples = resampy.resample(samples, sr, self.SAMPLERATE)
            return samples.astype(np.float32)

        if isinstance(audio, (str, Path)):
            wav, sr = torchaudio.load(str(audio))
            if sr != self.SAMPLERATE:
                wav = torchaudio.functional.resample(wav, sr, self.SAMPLERATE)
            return wav.mean(0).numpy().astype(np.float32)

        if isinstance(audio, torch.Tensor):
            if audio.ndim == 2:
                audio = audio.mean(0)
            return audio.numpy().astype(np.float32)

        if isinstance(audio, np.ndarray):
            if audio.ndim == 2:
                audio = audio.mean(axis=0 if audio.shape[0] < audio.shape[1] else 1)
            return audio.astype(np.float32)

        raise TypeError(f"Unsupported audio type: {type(audio)}")

    @torch.inference_mode()
    def __call__(
        self,
        audio: Union[str, Path, dict, np.ndarray, torch.Tensor],
        transcript: str,
        language: str = "en",
    ) -> Tuple[pd.DataFrame, Any]:
        """
        Forced-align transcript to audio using Qwen3-ForcedAligner.

        Args:
            audio: audio path, dict(samples=, samplerate=), ndarray, or Tensor
            transcript: plain text to align
            language: ISO code ("en", "ru", ...) or full name ("english", "russian", ...)

        Returns:
            out_df: DataFrame [word, start, end]
            raw_results: original ForcedAlignResult from the model
        """
        lang_name = self._resolve_language(language)
        model = self._get_model()

        # Qwen3ForcedAligner.align accepts (np.ndarray, sr) tuple as audio
        samples = self.prepare_audio(audio)

        results = model.align(
            audio=(samples, self.SAMPLERATE),
            text=transcript,
            language=lang_name,
        )

        # results is List[ForcedAlignResult], we take the first (single sample)
        align_result = results[0]

        records = []
        for item in align_result.items:
            records.append(dict(
                word=item.text,
                start=item.start_time,
                end=item.end_time,
            ))

        out_df = (
            pd.DataFrame.from_records(records)
            if records
            else pd.DataFrame(columns=["word", "start", "end"])
        )

        return out_df, align_result