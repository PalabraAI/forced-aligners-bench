import sys
import torch
import resampy
import torchaudio
import numpy as np
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from loguru import logger
from typing import List, Tuple, Union

sys.path.insert(0, str(Path(__file__).parent / 'deps'))

from fairseq2.typing import Device  # noqa: E402
from seamless_communication.models.aligner.alignment_extractor import AlignmentExtractor

import os
from torch import Tensor
from typing import Any, List, Tuple, Union
from fairseq2.typing import DataType, Device
from fairseq2.data.typing import StringLike

def extract_alignment(
    self,
    audio: Union[str, Tensor],
    text: str,
    plot: bool = False,
    add_trailing_silence: bool = False,
    mixed_precision: bool = False
) -> Tuple[Tensor, Tensor, List[StringLike]]:
    mp_context = torch.amp.autocast(device_type=self.device.type,enabled=mixed_precision)
    with torch.no_grad(), mp_context:
        if isinstance(audio, Tensor) and not torch.is_floating_point(audio):
            # we got units as audio arg
            units = audio
            units = units.to(self.device)
            audio_tensor = None
        else:
            audio_tensor = self.prepare_audio(audio)
            units = self.extract_units(audio_tensor)
    
        # print(f"units : {units.size()}")
    
        tokenized_unit_ids = self.alignment_model.alignment_frontend.tokenize_unit(
            units
        ).unsqueeze(0)
        tokenized_text_ids = (
            self.alignment_model.alignment_frontend.tokenize_text(
                text, add_trailing_silence=add_trailing_silence
            )
            .to(self.device)
            .unsqueeze(0)
        )
        tokenized_text_tokens = (
            self.alignment_model.alignment_frontend.tokenize_text_to_tokens(
                text, add_trailing_silence=add_trailing_silence
            )
        )
        alignment_probs, alignment_durations, per_char_logsum_reduced, dur_reduced = self.alignment_model(
            tokenized_text_ids, tokenized_unit_ids
        )
    
        if plot and (audio_tensor is not None):
            self.plot_alignment(
                audio_tensor.cpu(), tokenized_text_tokens, alignment_durations.cpu()
            )
    return alignment_durations, tokenized_text_tokens, units, alignment_probs, per_char_logsum_reduced, dur_reduced

def extract_units(
    self,
    audio: Union[str, Path],
    mixed_precision: bool = False
):
    mp_context = torch.amp.autocast(device_type=self.device.type,enabled=mixed_precision)
    with torch.no_grad(), mp_context:
        audio_tensor = self.prepare_audio(audio)
        units = self.extract_units(audio_tensor)
    return units

class SeamlessUnityAligner:
    SAMPLERATE = 16000
    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ):
        self.device = device
        self.dtype = dtype
        self.model = AlignmentExtractor(
            aligner_model_name_or_card="nar_t2u_aligner",
            unit_extractor_model_name_or_card="xlsr2_1b_v2",
            unit_extractor_output_layer=35,
            unit_extractor_kmeans_model_uri="https://dl.fbaipublicfiles.com/seamlessM4T/models/unit_extraction/kmeans_10k.npy",
            device = device,
            dtype = dtype
        )
        self.model.eval()

    def load_audio(
        self, audio_path: str, sampling_rate: int = 16_000
    ) -> Tuple[Tensor, int]:
        assert os.path.exists(audio_path)
        audio, rate = torchaudio.load(audio_path)
        if rate != sampling_rate:
            audio = torchaudio.functional.resample(audio, rate, sampling_rate)
            rate = sampling_rate
        return audio, rate

    def prepare_audio(self, audio: Union[str, Tensor]) -> Tensor:
        # TODO: switch to fairseq2 data pipeline once it supports resampling
        if isinstance(audio, (str,Path)):
            audio, _ = self.load_audio(audio, sampling_rate=self.SAMPLERATE)
        if audio.ndim > 1:
            # averaging over channels
            assert audio.size(0) < audio.size(
                1
            ), "Expected [Channel,Time] shape, but Channel > Time"
            audio = audio.mean(0)
        assert (
            audio.ndim == 1
        ), f"After channel averaging audio shape expected to be [Time] i.e. mono audio"
        audio = audio.to(self.device, self.dtype)

        return audio

    @torch.inference_mode()
    def __call__(
        self,
        audio: Union[str, dict],
        transcript: str,
        plot: bool = False,
        add_trailing_silence: bool = True,
        **kwargs
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        
        path = None
        if isinstance(audio, dict):
            assert "samples" in audio
            assert "samplerate" in audio
            samples, sr = audio["samples"], audio["samplerate"]
            if isinstance(samples, np.ndarray):
                assert samples.ndim == 1
                if sr != self.SAMPLERATE:
                    samples = resampy.resample(samples, sr, self.SAMPLERATE)
                if samples.ndim == 2:
                    # Assert that dim = 2 - is channels, it would be 
                    # [num_samples, 1] for mono, and [num_samples, 2] for stereo
                    samples = np.mean(samples, axis=1)
                samples = torch.from_numpy(samples).to(self.device, self.dtype)
            elif isinstance(samples, torch.Tensor):
                if samples.ndim == 2:
                    samples = samples.mean(0)
                samples = samples.to(self.device, self.dtype)
        elif isinstance(audio, (Path,str)):
            path = Path(audio).resolve()
            assert path.exists()
            samples = self.prepare_audio(path)
        elif isinstance(audio, torch.Tensor):
            samples = audio
            if samples.ndim == 2:
                samples = samples.mean(0)
            samples = samples.to(self.device, self.dtype)
        else:
            raise NotImplementedError()
        
        out = extract_alignment(
            self.model, audio=samples, text=transcript, plot=plot,
            add_trailing_silence=add_trailing_silence, mixed_precision=False
        )
        # Unpack with the new tensors
        durations, text_tokens, units, alignment_probs, per_char_logsum_reduced, dur_reduced = out

        # Existing timings (full rate)
        durations = durations.squeeze(0).cpu().numpy()
        durations_cumul = np.concatenate([np.array([0]), np.cumsum(durations)])
        alignment_ticks = durations_cumul * 0.02  # seconds

        # Build char list (already in your code)
        char_out = []
        for c, (s, e) in zip(text_tokens, zip(alignment_ticks[:-1], alignment_ticks[1:])):
            char_out.append((c, (s, e)))

        # Word segmentation via ▁ (sentencepiece space)
        sil_idx = [i for i, p in enumerate(char_out) if p[0] == '▁']

        # ---- NEW: bring reduced-rate per-char stats to CPU/np
        # Trim to the number of text tokens you actually used
        T_text = len(text_tokens)
        per_char_logsum = per_char_logsum_reduced[0, :T_text].detach().cpu().numpy()
        dur_reduced_np = dur_reduced[0, :T_text].detach().cpu().numpy()

        # Helper that returns indices of chars belonging to a given word span
        def char_indices_for_word(si, ei):
            # chars between ▁ at si and ▁ at ei (exclusive of ▁)
            return list(range(si + 1, ei))

        # Build the word rows as before, but now add the score
        records = []
        for si, ei in zip(sil_idx[:-1], sil_idx[1:]):
            # word span in seconds (full-rate timings)
            w_start = float(char_out[si][1][1])
            w_end = float(char_out[ei][1][0])

            # chars in this word
            idxs = char_indices_for_word(si, ei)
            word_chars = [char_out[i][0] for i in idxs]
            word = "".join(word_chars)

            # per-char durations at full rate (seconds) for display
            char_durations = []
            for i in idxs:
                ch, (cs, ce) = char_out[i]
                char_durations.append((ch, float(ce - cs)))

            # # ---- NEW: Viterbi score (avg log-prob per frame) using reduced-rate stats
            # total_logsum = float(per_char_logsum[idxs].sum())
            # total_frames_reduced = int(dur_reduced_np[idxs].sum())
            # if total_frames_reduced <= 0:
            #     score_viterbi_avg_logp = float('-inf')  # or np.nan
            # else:
            #     score_viterbi_avg_logp = total_logsum / total_frames_reduced
            
            total_logsum = float(per_char_logsum[idxs].sum())
            total_frames_reduced = int(dur_reduced_np[idxs].sum())
            if total_frames_reduced <= 0:
                score_viterbi_prob = 0.0
            else:
                # geometric mean probability per aligned frame, in [0, 1]
                score_viterbi_prob = float(np.exp(total_logsum / total_frames_reduced))
                # (optional, but safe) clamp to [0, 1]
                score_viterbi_prob = float(np.clip(score_viterbi_prob, 0.0, 1.0))

            records.append(
                dict(
                    word=word,
                    norm_word=word,
                    start=w_start,
                    end=w_end,
                    char_durations=char_durations,
                    score=score_viterbi_prob,   # <--- NEW COLUMN
                    # viterbi_frames=total_frames_reduced,             # optional, useful for QA
                )
            )

        out_df = pd.DataFrame.from_records(records)
        return out_df, (durations, units, alignment_probs)