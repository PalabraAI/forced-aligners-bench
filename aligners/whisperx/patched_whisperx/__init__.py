import os
import logging
import math
import contextlib
from dataclasses import dataclass
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Tuple, Union

import faster_whisper
import jiwer
import numpy as np
import pandas as pd
import torch
from torch import Tensor
import unicodedata as _ud

import gc
import ast
import importlib.util
import sys
from typing import Any, Optional, Set, Union

# WARNING: patching to overcome torch version check due to vulnerability in torch.load:
# https://nvd.nist.gov/vuln/detail/CVE-2025-32434#range-16748963
# patch both the util and the modeling_utils binding
import transformers.utils.import_utils as iu
import transformers.modeling_utils as mu

iu.check_torch_load_is_safe = lambda: None
mu.check_torch_load_is_safe = lambda: None

class ReplacePrintsWithPass(ast.NodeTransformer):
    def visit_Expr(self, node) -> Union[ast.Pass, ast.Expr]:
        if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'print':
            return ast.Pass()
        return node

def import_without_prints(module_name: str, visited_modules: Optional[Set[str]] = None) -> Any:
    if visited_modules is None:
        visited_modules = set()

    # ensure we don't get into an infinite loop with cyclic imports
    if module_name in visited_modules:
        return sys.modules[module_name]

    visited_modules.add(module_name)

    # load the module without executing it
    spec = importlib.util.find_spec(module_name)
    if not spec:
        return None

    filepath = spec.origin
    with open(filepath, 'r', encoding='utf-8-sig') as file:
        module_code = file.read()

    base_module_name = module_name.split('.')[0]

    # recursively handle imports from the same package
    tree = ast.parse(module_code)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for node_name in node.names:
                # check if it's from the same package
                if node_name.name.startswith(base_module_name):
                    import_without_prints(node_name.name, visited_modules)
        elif isinstance(node, ast.ImportFrom):
            # check if it is a relative import
            if node.level > 0:
                module_name_split = module_name.split('.')
                if len(module_name_split) == 1:
                    package = module_name
                else:
                    package = '.'.join(module_name_split[: (-node.level if node.level == 1 else (-node.level + 1))])
                imported_module = importlib.util.resolve_name(name='.' * node.level + node.module, package=package)
                import_without_prints(imported_module, visited_modules)
            elif node.module.startswith(base_module_name):
                import_without_prints(node.module, visited_modules)

    tree = ReplacePrintsWithPass().visit(tree)
    tree = ast.fix_missing_locations(tree)
    modified_code = compile(tree, filepath, 'exec')

    # create a new module object and set it to sys.modules
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # execute the modified code within the context of the new module
    exec(modified_code, module.__dict__)  # noqa: S102

    return module

logger = logging.getLogger(__name__)


class PatchedWhisperModel(faster_whisper.WhisperModel):
    punctuation = '"\'“¿([{-"\'.。,，!！?？:：”)]}、'

    # moved from `generate_segments`
    def word_anomaly_score(self, word: Dict[str, Any]) -> float:
        probability = word.get('probability', 0.0)
        duration = word['end'] - word['start']
        score = 0.0

        if probability < 0.15:
            score += 1.0

        if duration < 0.133:
            score += (0.133 - duration) * 15

        if duration > 2.0:
            score += duration - 2.0

        return score

    # moved from `generate_segments`
    def is_segment_anomaly(self, segment: faster_whisper.transcribe.Segment) -> Tuple[float, bool]:
        segment = {
            'words': [
                {'start': w.start, 'end': w.end, 'probability': w.probability, 'word': w.word} for w in segment.words
            ]
        }

        if segment is None or not segment['words']:
            return False

        words = [w for w in segment['words'] if w['word'] not in self.punctuation]
        words = words[:8]
        score = sum(self.word_anomaly_score(w) for w in words)
        return score, score >= 3 or score + 0.01 >= len(words)

    # allow externally created tokenizer
    def transcribe(
        self,
        audio: Union[str, BinaryIO, np.ndarray],
        language: Optional[str] = None,
        task: str = 'transcribe',
        log_progress: bool = False,
        beam_size: int = 5,
        best_of: int = 5,
        patience: float = 1,
        length_penalty: float = 1,
        repetition_penalty: float = 1,
        no_repeat_ngram_size: int = 0,
        temperature: Union[float, List[float], Tuple[float, ...]] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],  # noqa: B006
        compression_ratio_threshold: Optional[float] = 2.4,
        log_prob_threshold: Optional[float] = -1.0,
        no_speech_threshold: Optional[float] = 0.6,
        condition_on_previous_text: bool = True,
        prompt_reset_on_temperature: float = 0.5,
        initial_prompt: Optional[Union[str, Iterable[int]]] = None,
        prefix: Optional[str] = None,
        suppress_blank: bool = True,
        suppress_tokens: Optional[List[int]] = [-1],  # noqa: B006
        without_timestamps: bool = False,
        max_initial_timestamp: float = 1.0,
        word_timestamps: bool = False,
        prepend_punctuations: str = '"\'“¿([{-',
        append_punctuations: str = '"\'.。,，!！?？:：”)]}、',
        multilingual: bool = False,
        vad_filter: bool = False,
        vad_parameters: Optional[Union[dict, faster_whisper.transcribe.VadOptions]] = None,
        max_new_tokens: Optional[int] = None,
        chunk_length: Optional[int] = None,
        clip_timestamps: Union[str, List[float]] = '0',
        hallucination_silence_threshold: Optional[float] = None,
        hotwords: Optional[str] = None,
        language_detection_threshold: Optional[float] = 0.5,
        language_detection_segments: int = 1,
        tokenizer: Optional[faster_whisper.transcribe.Tokenizer] = None,
    ) -> Tuple[Iterable[faster_whisper.transcribe.Segment], faster_whisper.transcribe.TranscriptionInfo]:
        sampling_rate = self.feature_extractor.sampling_rate

        if multilingual and not self.model.is_multilingual:
            self.logger.warning(
                'The current model is English-only but the multilingual parameter is set to'
                'True; setting to False instead.'
            )
            multilingual = False

        if not isinstance(audio, np.ndarray):
            audio = faster_whisper.transcribe.decode_audio(audio, sampling_rate=sampling_rate)

        duration = audio.shape[0] / sampling_rate
        duration_after_vad = duration

        self.logger.info('Processing audio with duration %s', faster_whisper.transcribe.format_timestamp(duration))

        if vad_filter and clip_timestamps == '0':
            if vad_parameters is None:
                vad_parameters = faster_whisper.transcribe.VadOptions()
            elif isinstance(vad_parameters, dict):
                vad_parameters = faster_whisper.transcribe.VadOptions(**vad_parameters)
            speech_chunks = faster_whisper.transcribe.get_speech_timestamps(audio, vad_parameters)
            audio_chunks, chunks_metadata = faster_whisper.transcribe.collect_chunks(audio, speech_chunks)
            audio = np.concatenate(audio_chunks, axis=0)
            duration_after_vad = audio.shape[0] / sampling_rate

            self.logger.info(
                'VAD filter removed %s of audio',
                faster_whisper.transcribe.format_timestamp(duration - duration_after_vad),
            )

            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    'VAD filter kept the following audio segments: %s',
                    ', '.join(
                        '[%s -> %s]'
                        % (
                            faster_whisper.transcribe.format_timestamp(chunk['start'] / sampling_rate),
                            faster_whisper.transcribe.format_timestamp(chunk['end'] / sampling_rate),
                        )
                        for chunk in speech_chunks
                    ),
                )

        else:
            speech_chunks = None

        features = self.feature_extractor(audio, chunk_length=chunk_length)

        encoder_output = None
        all_language_probs = None

        if language is None:
            if not self.model.is_multilingual:
                language = 'en'
                language_probability = 1
            else:
                start_timestamp = (
                    float(clip_timestamps.split(',')[0]) if isinstance(clip_timestamps, str) else clip_timestamps[0]
                )
                content_frames = features.shape[-1] - 1
                seek = (
                    int(start_timestamp * self.frames_per_second)
                    if start_timestamp * self.frames_per_second < content_frames
                    else 0
                )
                (
                    language,
                    language_probability,
                    all_language_probs,
                ) = self.detect_language(
                    features=features[..., seek:],
                    language_detection_segments=language_detection_segments,
                    language_detection_threshold=language_detection_threshold,
                )

                self.logger.info(
                    "Detected language '%s' with probability %.2f",
                    language,
                    language_probability,
                )
        else:
            if not self.model.is_multilingual and language != 'en':
                self.logger.warning(
                    "The current model is English-only but the language parameter is set to '%s'; "
                    "using 'en' instead." % language
                )
                language = 'en'

            language_probability = 1

        if tokenizer is None:
            tokenizer = faster_whisper.transcribe.Tokenizer(
                self.hf_tokenizer,
                self.model.is_multilingual,
                task=task,
                language=language,
            )

        options = faster_whisper.transcribe.TranscriptionOptions(
            beam_size=beam_size,
            best_of=best_of,
            patience=patience,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            log_prob_threshold=log_prob_threshold,
            no_speech_threshold=no_speech_threshold,
            compression_ratio_threshold=compression_ratio_threshold,
            condition_on_previous_text=condition_on_previous_text,
            prompt_reset_on_temperature=prompt_reset_on_temperature,
            temperatures=(temperature if isinstance(temperature, (list, tuple)) else [temperature]),
            initial_prompt=initial_prompt,
            prefix=prefix,
            suppress_blank=suppress_blank,
            suppress_tokens=(
                faster_whisper.transcribe.get_suppressed_tokens(tokenizer, suppress_tokens)
                if suppress_tokens
                else suppress_tokens
            ),
            without_timestamps=without_timestamps,
            max_initial_timestamp=max_initial_timestamp,
            word_timestamps=word_timestamps,
            prepend_punctuations=prepend_punctuations,
            append_punctuations=append_punctuations,
            multilingual=multilingual,
            max_new_tokens=max_new_tokens,
            clip_timestamps=clip_timestamps,
            hallucination_silence_threshold=hallucination_silence_threshold,
            hotwords=hotwords,
        )

        segments = self.generate_segments(features, tokenizer, options, log_progress, encoder_output)

        if speech_chunks:
            segments = faster_whisper.transcribe.restore_speech_timestamps(segments, speech_chunks, sampling_rate)

        info = faster_whisper.transcribe.TranscriptionInfo(
            language=language,
            language_probability=language_probability,
            duration=duration,
            duration_after_vad=duration_after_vad,
            transcription_options=options,
            vad_options=vad_parameters,
            all_language_probs=all_language_probs,
        )

        return segments, info


faster_whisper.WhisperModel = PatchedWhisperModel

whisperx = import_without_prints('whisperx')
whisperx_asr = import_without_prints('whisperx.asr')
whisperx_alignment = import_without_prints('whisperx.alignment')
whisperx_diarize = import_without_prints('whisperx.diarize')

from whisperx.diarize import DiarizationPipeline

@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    def __repr__(self):
        return f'{self.label}\t({self.score:4.2f}): [{self.start:5d}, {self.end:5d})'

    @property
    def length(self):
        return self.end - self.start


def patched_merge_repeats(path, transcript, separator='|', letter_length_threshold=15):
    # fixes uncorrected alignment for some languages (for example, Russian)

    def get_repeat_end_ix(ix):
        ix_start = ix
        while ix < len(path) and path[ix_start].token_index == path[ix].token_index:
            ix += 1
        return ix

    i1, i2 = 0, 0
    segments = []
    replace_start = None

    while i1 < len(path):
        i2 = get_repeat_end_ix(i2)
        score = sum(path[k].score for k in range(i1, i2)) / (i2 - i1)

        current_start = path[i1].time_index
        current_end = path[i2 - 1].time_index + 1
        current_length = current_end - current_start
        current_label = transcript[path[i1].token_index]

        try:
            next_label = transcript[path[i2].token_index]
        except IndexError:
            next_label = None

        if next_label is not None:
            if replace_start is None:
                next_start = path[i2].time_index
                next_end = path[get_repeat_end_ix(i2) - 1].time_index + 1
                next_length = next_end - next_start

                # check if the pause between words is set on the separator, not on the last letter
                if (
                    next_label == separator
                    and current_length >= letter_length_threshold
                    and next_length <= current_length
                ):
                    try:
                        # set length as the previous letter
                        current_end = current_start + segments[-1].length
                    except IndexError:
                        current_end = current_start + 1

                    replace_start = current_end
            else:
                current_start = replace_start
                replace_start = None

        segments.append(
            Segment(
                current_label,
                current_start,
                current_end,
                score,
            )
        )
        i1 = i2

    return segments


def patched_align(
    transcript,
    model: torch.nn.Module,
    align_model_metadata: dict,
    audio,
    device: str,
    interpolate_method: str = 'nearest',
    return_char_alignments: bool = False,
    # do not use nltk sentence segmentation
    sentence_segmentation: bool = False,
):
    if not torch.is_tensor(audio):
        if isinstance(audio, str):
            audio = whisperx_alignment.load_audio(audio)
        audio = torch.from_numpy(audio)
    if len(audio.shape) == 1:
        audio = audio.unsqueeze(0)

    MAX_DURATION = audio.shape[1] / whisperx_alignment.SAMPLE_RATE

    model_dictionary = align_model_metadata['dictionary']
    inv_model_dictionary = {v: k for k, v in model_dictionary.items()}
    model_lang = align_model_metadata['language']
    model_type = align_model_metadata['type']

    # 1. Preprocess to keep only characters in dictionary
    for _sdx, segment in enumerate(transcript):
        # strip spaces at beginning / end, but keep track of the amount.
        num_leading = len(segment['text']) - len(segment['text'].lstrip())
        num_trailing = len(segment['text']) - len(segment['text'].rstrip())
        text = segment['text']

        # split into words
        if model_lang not in whisperx_alignment.LANGUAGES_WITHOUT_SPACES:
            per_word = text.split(' ')
        else:
            per_word = text

        clean_char, clean_cdx = [], []
        for cdx, char in enumerate(text):
            char_ = char.lower()
            # wav2vec2 models use "|" character to represent spaces
            if model_lang not in whisperx_alignment.LANGUAGES_WITHOUT_SPACES:
                char_ = char_.replace(' ', '|')

            # ignore whitespace at beginning and end of transcript
            if cdx < num_leading:
                pass
            elif cdx > len(text) - num_trailing - 1:
                pass
            elif char_ in model_dictionary.keys():
                clean_char.append(char_)
                clean_cdx.append(cdx)
            else:
                # add placeholder
                clean_char.append('*')
                clean_cdx.append(cdx)

        clean_wdx = []
        for wdx, wrd in enumerate(per_word):
            if any(c in model_dictionary.keys() for c in wrd):
                clean_wdx.append(wdx)
            else:
                # index for placeholder
                clean_wdx.append(wdx)

        if sentence_segmentation:
            punkt_param = whisperx_alignment.PunktParameters()
            punkt_param.abbrev_types = set(whisperx_alignment.PUNKT_ABBREVIATIONS)
            sentence_splitter = whisperx_alignment.PunktSentenceTokenizer(punkt_param)
            sentence_spans = list(sentence_splitter.span_tokenize(text))
        else:
            # use existing segmentation
            # sentence_spans = []
            # last_part_end_ix = 0
            # for part in transcript:
            #     part_start_ix = last_part_end_ix
            #     part_end_ix = part_start_ix + len(part['text'])
            #     sentence_spans.append((part_start_ix, part_end_ix))
            #     last_part_end_ix += part_end_ix
            sentence_spans = [(0, len(segment['text']))]

        segment['clean_char'] = clean_char
        segment['clean_cdx'] = clean_cdx
        segment['clean_wdx'] = clean_wdx
        segment['sentence_spans'] = sentence_spans

    aligned_segments = []

    # 2. Get prediction matrix from alignment model & align
    for sdx, segment in enumerate(transcript):
        t1 = segment['start']
        t2 = segment['end']
        text = segment['text']

        aligned_seg = {
            'start': t1,
            'end': t2,
            'text': text,
            'words': [],
        }

        if return_char_alignments:
            aligned_seg['chars'] = []

        # check we can align
        if len(segment['clean_char']) == 0:
            logger.info(
                f'Failed to align segment ("{segment["text"]}"): no characters in this segment found in model'
                f' dictionary, resorting to original...'
            )
            aligned_seg['hallucination_candidate'] = True
            aligned_segments.append(aligned_seg)
            continue

        if t1 >= MAX_DURATION or t2 - t1 < 0.02:
            logger.info('Failed to align segment: original start time longer than audio duration, skipping...')
            aligned_seg['hallucination_candidate'] = True
            aligned_segments.append(aligned_seg)
            continue

        text_clean = ''.join(segment['clean_char'])
        tokens = [model_dictionary.get(c, -1) for c in text_clean]

        f1 = int(t1 * whisperx_alignment.SAMPLE_RATE)
        f2 = int(t2 * whisperx_alignment.SAMPLE_RATE)

        # TODO: Probably can get some speedup gain with batched inference here
        waveform_segment = audio[:, f1:f2]
        # Handle the minimum input length for wav2vec2 models
        if waveform_segment.shape[-1] < 400:
            lengths = torch.as_tensor([waveform_segment.shape[-1]]).to(device)
            waveform_segment = torch.nn.functional.pad(waveform_segment, (0, 400 - waveform_segment.shape[-1]))
        else:
            lengths = None

        # Context manager for mixed precision if desired
        autocast_context = (
            torch.autocast("cuda", dtype=torch.float16)
            if (device == "cuda") else contextlib.nullcontext()
        )
        
        with torch.inference_mode(), autocast_context, torch.no_grad():
            if model_type == 'torchaudio':
                emissions, _ = model(waveform_segment.to(device), lengths=lengths)
            elif model_type == 'huggingface':
                emissions = model(waveform_segment.to(device)).logits
            else:
                raise NotImplementedError(f'Align model of type {model_type} not supported.')
            emissions = torch.log_softmax(emissions, dim=-1)

        emission = emissions[0].cpu().detach()
        pred_ids = emission.argmax(dim=-1)  # shape: [num_frames]

        blank_id = 0
        for char, code in model_dictionary.items():
            if char == '[pad]' or char == '<pad>':
                blank_id = code

        special_token_ids = []
        for spec_token in ['<s>', '</s>', '<unk>', '|']:
            if spec_token in model_dictionary:
                special_token_ids.append(model_dictionary[spec_token])

        if len(tokens) <= 1:
            logger.info('Failed to align segment: not enough tokens')
            aligned_seg['hallucination_candidate'] = True
            aligned_segments.append(aligned_seg)
            continue

        # trellis = get_trellis(emission, tokens, blank_id)
        # # path = backtrack(trellis, emission, tokens, blank_id)
        # path = backtrack_beam(trellis, emission, tokens, blank_id, beam_width=2)

        # Convert tokens to tensor if desired
        tokens_t = torch.tensor(tokens, dtype=torch.long, device=emission.device)
        wildcard_em = compute_wildcard_emissions(emission, tokens_t, blank_id=blank_id)
        trellis = get_trellis_optimized(emission, tokens_t, wildcard_em, blank_id=blank_id)
        path = backtrack_beam_optimized(trellis, emission, tokens_t, wildcard_em, blank_id=blank_id, beam_width=2)

        if path is None:
            logger.info(f'Failed to align segment ("{segment["text"]}"): backtrack failed, resorting to original...')
            aligned_seg['hallucination_candidate'] = True
            aligned_segments.append(aligned_seg)
            continue

        char_segments = patched_merge_repeats(path, text_clean)

        duration = t2 - t1
        ratio = duration * waveform_segment.size(0) / (trellis.size(0) - 1)

        # assign timestamps to aligned characters
        char_segments_arr = []
        word_idx = 0
        for cdx, char in enumerate(text):
            start, end, score, char_seg = None, None, None, None
            if cdx in segment['clean_cdx']:
                char_seg = char_segments[segment['clean_cdx'].index(cdx)]
                start = round(char_seg.start * ratio + t1, 3)
                end = round(char_seg.end * ratio + t1, 3)
                score = round(char_seg.score, 3)

            char_segments_arr.append(
                {
                    'char': char,
                    'start': start,
                    'end': end,
                    'score': score,
                    'word-idx': word_idx,
                    # For ctc decoding -> CER calculation:
                    'frame_start': char_seg.start if char_seg else None,
                    'frame_end': char_seg.end if char_seg else None,
                }
            )

            # increment word_idx, nltk word tokenization would probably be more robust here, but us space for now...
            if model_lang in whisperx_alignment.LANGUAGES_WITHOUT_SPACES:
                word_idx += 1
            elif cdx == len(text) - 1 or text[cdx + 1] == ' ':
                word_idx += 1

        char_segments_arr = pd.DataFrame(char_segments_arr)

        aligned_subsegments = []
        # assign sentence_idx to each character index
        char_segments_arr['sentence-idx'] = None
        for sdx, (sstart, send) in enumerate(segment['sentence_spans']):
            curr_chars = char_segments_arr.loc[(char_segments_arr.index >= sstart) & (char_segments_arr.index <= send)]
            char_segments_arr.loc[
                (char_segments_arr.index >= sstart) & (char_segments_arr.index <= send), 'sentence-idx'
            ] = sdx

            sentence_text = text[sstart:send]
            sentence_start = curr_chars['start'].min()
            end_chars = curr_chars[curr_chars['char'] != ' ']
            sentence_end = end_chars['end'].max()
            sentence_words = []

            for word_idx in curr_chars['word-idx'].unique():
                word_chars = curr_chars.loc[curr_chars['word-idx'] == word_idx]
                word_text = ''.join(word_chars['char'].tolist()).strip()
                if len(word_text) == 0:
                    continue

                # don't use space character for alignment
                word_chars = word_chars[word_chars['char'] != ' ']

                word_start = word_chars['start'].min()
                word_end = word_chars['end'].max()
                word_score = round(word_chars['score'].mean(), 3)

                # -1 indicates unalienable
                word_segment = {'word': word_text}

                # Do CTC decoding + word start & end fix:
                frame_start = word_chars['frame_start'].min()
                frame_end = word_chars['frame_end'].max()
                if not np.isnan(frame_start) and not np.isnan(frame_end):
                    frame_start_idx = int(frame_start)
                    frame_end_idx = int(frame_end)
                    # clamp to range in case alignment extends past emission length
                    frame_start_idx = max(frame_start_idx - 1, 0)
                    frame_end_idx = min(frame_end_idx, pred_ids.shape[0])

                    # store the raw frame-level argmax sequence for that word
                    raw_predictions_ids = pred_ids[frame_start_idx:frame_end_idx].numpy().tolist()

                    jiwer_trans = jiwer.Compose(
                        [
                            jiwer.ToLowerCase(),
                            jiwer.RemoveWhiteSpace(replace_by_space=True),
                            jiwer.RemoveMultipleSpaces(),
                            jiwer.RemovePunctuation(),
                        ]
                    )

                    if not np.isnan(word_start) and not np.isnan(word_end):
                        word_start, word_end, raw_predictions_ids = fix_start_end(
                            word_start, word_end, raw_predictions_ids, blank_id, inv_model_dictionary
                        )

                    clean_word_trans = normalize_transcript(word_text, model_dictionary)
                    decoded_word_trans = ctc_decode(
                        raw_predictions_ids,
                        inv_model_dictionary,
                        blank_token_id=blank_id,
                        special_token_ids=special_token_ids,
                        merge_repeated=True,
                    )
                    
                    def _nfc(s: str) -> str:
                        return _ud.normalize("NFC", s)
                    
                    if model_lang in ['vi']:
                        clean_word_trans = _nfc(clean_word_trans)
                        decoded_word_trans = _nfc(decoded_word_trans)

                    word_segment['norm_word'] = clean_word_trans
                    word_segment['decd_word'] = decoded_word_trans

                    try:
                        if len(clean_word_trans) > 0:
                            word_segment['cer'] = jiwer.cer(
                                jiwer_trans([clean_word_trans]), jiwer_trans([decoded_word_trans])
                            )
                        else:
                            if len(clean_word_trans) == 0 and len(decoded_word_trans) == 0:
                                word_segment['cer'] = 0.0
                            # logger.info(f'Failed to calculate CER | word_text : {word_text} -> {clean_word_trans}')
                    except:
                        word_segment['cer'] = 1.0

                if not np.isnan(word_start):
                    word_segment['start'] = word_start
                if not np.isnan(word_end):
                    word_segment['end'] = word_end
                if not np.isnan(word_score):
                    word_segment['score'] = word_score

                sentence_words.append(word_segment)

            aligned_subsegments.append(
                {
                    'text': sentence_text,
                    'start': sentence_start,
                    'end': sentence_end,
                    'words': sentence_words,
                }
            )

            if return_char_alignments:
                curr_chars = curr_chars[['char', 'start', 'end', 'score']]
                curr_chars.fillna(-1, inplace=True)  # noqa: PD002
                curr_chars = curr_chars.to_dict('records')
                curr_chars = [{key: val for key, val in char.items() if val != -1} for char in curr_chars]
                aligned_subsegments[-1]['chars'] = curr_chars

        aligned_subsegments = pd.DataFrame(aligned_subsegments)
        aligned_subsegments['start'] = whisperx_alignment.interpolate_nans(
            aligned_subsegments['start'], method=interpolate_method
        )
        aligned_subsegments['end'] = whisperx_alignment.interpolate_nans(
            aligned_subsegments['end'], method=interpolate_method
        )
        # concatenate sentences with same timestamps
        agg_dict = {'text': ' '.join, 'words': 'sum'}
        if model_lang in whisperx_alignment.LANGUAGES_WITHOUT_SPACES:
            agg_dict['text'] = ''.join
        if return_char_alignments:
            agg_dict['chars'] = 'sum'
        aligned_subsegments = aligned_subsegments.groupby(['start', 'end'], as_index=False).agg(agg_dict)
        aligned_subsegments = aligned_subsegments.to_dict('records')
        aligned_segments += aligned_subsegments

    # create word_segments list
    word_segments = []
    for segment in aligned_segments:
        word_segments += segment['words']

    return {'segments': aligned_segments, 'word_segments': word_segments}


def normalize_transcript(text, vocab: dict):
    clean = []
    for c in text.lower():
        if c in vocab:
            clean.append(c)
    return ''.join(clean)


def ctc_decode(
    token_ids,
    inv_vocab,
    blank_token_id=None,
    special_token_ids=None,
    merge_repeated=False,
    skip_special=True,
):
    if special_token_ids is None:
        special_token_ids = set()
    decoded_str_builder = []
    prev_id = None
    for tid in token_ids:
        if blank_token_id is not None and tid == blank_token_id:
            prev_id = tid
            continue
        if merge_repeated and tid == prev_id:
            continue
        if skip_special and tid in special_token_ids:
            prev_id = tid
            continue
        token_str = inv_vocab.get(tid, '')
        decoded_str_builder.append(token_str)
        prev_id = tid
    return ''.join(decoded_str_builder)


# Fix start and end in seconds by removing start/end <pad> tokens:
def fix_start_end(word_start, word_end, raw_predictions_ids, blank_id, inv_model_dictionary):
    try:
        duration = word_end - word_start
        sr = duration / len(raw_predictions_ids)
        offset_start = 0
        while (raw_predictions_ids[offset_start] == blank_id) and (offset_start < len(raw_predictions_ids)):
            offset_start += 1

        offset_end = 0
        while (offset_end < len(raw_predictions_ids)) and (
            raw_predictions_ids[len(raw_predictions_ids) - 1 - offset_end] == blank_id
        ):
            offset_end += 1

        word_start_fixed = word_start + sr * offset_start
        word_end_fixed = word_end - sr * offset_end
        word_end_fixed = max(word_end_fixed, word_start_fixed)
        raw_predictions_ids_fixed = raw_predictions_ids[offset_start : len(raw_predictions_ids) - offset_end]
        return word_start_fixed, word_end_fixed, raw_predictions_ids_fixed
    except Exception:
        # logger.debug(
        #     f'Failed to fix word timestamps: : {raw_predictions_ids}'
        #     f' | {list(map(inv_model_dictionary.get, raw_predictions_ids))}'
        # )
        return word_start, word_end, raw_predictions_ids


def get_trellis(emission, tokens, blank_id=0):
    num_frame = emission.size(0)
    num_tokens = len(tokens)

    trellis = torch.zeros((num_frame, num_tokens), device=emission.device)
    trellis[1:, 0] = torch.cumsum(emission[1:, blank_id], 0)
    trellis[0, 1:] = -float('inf')
    trellis[-num_tokens + 1 :, 0] = float('inf')

    for t in range(num_frame - 1):
        trellis[t + 1, 1:] = torch.maximum(
            # Score for staying at the same token
            trellis[t, 1:] + emission[t, blank_id],
            # Score for changing to the next token
            # trellis[t, :-1] + emission[t, tokens[1:]],
            trellis[t, :-1] + get_wildcard_emission(emission[t], tokens[1:], blank_id),
        )
    return trellis


def get_wildcard_emission(frame_emission, tokens, blank_id):
    """
    Processing token emission scores containing wildcards (vectorized version)

    Args:
        frame_emission: Emission probability vector for the current frame
        tokens: List of token indices
        blank_id: ID of the blank token

    Returns:
        tensor: Maximum probability score for each token position

    """
    assert 0 <= blank_id < len(frame_emission)

    # Convert tokens to a tensor if they are not already
    tokens = torch.tensor(tokens, device=frame_emission.device) if not isinstance(tokens, torch.Tensor) else tokens

    # Create a mask to identify wildcard positions
    wildcard_mask = tokens == -1

    # Get scores for non-wildcard positions
    regular_scores = frame_emission[tokens.clamp(min=0)]  # clamp to avoid -1 index

    # Create a mask and compute the maximum value without modifying frame_emission
    max_valid_score = frame_emission.clone()  # Create a copy
    max_valid_score[blank_id] = float('-inf')  # Modify the copy to exclude the blank token
    max_valid_score = max_valid_score.max()

    # Use where operation to combine results
    return torch.where(wildcard_mask, max_valid_score, regular_scores)


@dataclass
class Point:
    token_index: int
    time_index: int
    score: float


def backtrack(trellis, emission, tokens, blank_id=0):
    t, j = trellis.size(0) - 1, trellis.size(1) - 1

    path = [Point(j, t, emission[t, blank_id].exp().item())]
    while j > 0:
        # Should not happen but just in case
        assert t > 0

        # 1. Figure out if the current position was stay or change
        # Frame-wise score of stay vs change
        p_stay = emission[t - 1, blank_id]
        # p_change = emission[t - 1, tokens[j]]
        p_change = get_wildcard_emission(emission[t - 1], [tokens[j]], blank_id)[0]

        # Context-aware score for stay vs change
        stayed = trellis[t - 1, j] + p_stay
        changed = trellis[t - 1, j - 1] + p_change

        # Update position
        t -= 1
        if changed > stayed:
            j -= 1

        # Store the path with frame-wise probability.
        prob = (p_change if changed > stayed else p_stay).exp().item()
        path.append(Point(j, t, prob))

    # Now j == 0, which means, it reached the SoS.
    # Fill up the rest for the sake of visualization
    while t > 0:
        prob = emission[t - 1, blank_id].exp().item()
        path.append(Point(j, t - 1, prob))
        t -= 1

    return path[::-1]


@dataclass
class Path:
    points: List[Point]
    score: float


@dataclass
class BeamState:
    """State in beam search."""

    token_index: int  # Current token position
    time_index: int  # Current time step
    score: float  # Cumulative score
    path: List[Point]  # Path history


def backtrack_beam(trellis, emission, tokens, blank_id=0, beam_width=5):
    """
    Standard CTC beam search backtracking implementation.

    Args:
        trellis (torch.Tensor): The trellis (or lattice) of shape (T, N), where T is the number of time steps
                                and N is the number of tokens (including the blank token).
        emission (torch.Tensor): The emission probabilities of shape (T, N).
        tokens (List[int]): List of token indices (excluding the blank token).
        blank_id (int, optional): The ID of the blank token. Defaults to 0.
        beam_width (int, optional): The number of top paths to keep during beam search. Defaults to 5.

    Returns:
        List[Point]: the best path

    """
    T, J = trellis.size(0) - 1, trellis.size(1) - 1

    init_state = BeamState(
        token_index=J, time_index=T, score=trellis[T, J], path=[Point(J, T, emission[T, blank_id].exp().item())]
    )

    beams = [init_state]

    while beams and beams[0].token_index > 0:
        next_beams = []

        for beam in beams:
            t, j = beam.time_index, beam.token_index

            if t <= 0:
                continue

            p_stay = emission[t - 1, blank_id]
            p_change = get_wildcard_emission(emission[t - 1], [tokens[j]], blank_id)[0]

            stay_score = trellis[t - 1, j]
            change_score = trellis[t - 1, j - 1] if j > 0 else float('-inf')

            # Stay
            if not math.isinf(stay_score):
                new_path = beam.path.copy()
                new_path.append(Point(j, t - 1, p_stay.exp().item()))
                next_beams.append(BeamState(token_index=j, time_index=t - 1, score=stay_score, path=new_path))

            # Change
            if j > 0 and not math.isinf(change_score):
                new_path = beam.path.copy()
                new_path.append(Point(j - 1, t - 1, p_change.exp().item()))
                next_beams.append(BeamState(token_index=j - 1, time_index=t - 1, score=change_score, path=new_path))

        # sort by score
        beams = sorted(next_beams, key=lambda x: x.score, reverse=True)[:beam_width]

        if not beams:
            break

    if not beams:
        return None

    best_beam = beams[0]
    t = best_beam.time_index
    j = best_beam.token_index
    while t > 0:
        prob = emission[t - 1, blank_id].exp().item()
        best_beam.path.append(Point(j, t - 1, prob))
        t -= 1

    return best_beam.path[::-1]
    
@torch.jit.script
def compute_wildcard_emissions(
    emission: Tensor,  # [T, vocab_size]
    tokens: Tensor,    # [num_tokens]
    blank_id: int = 0
) -> Tensor:
    """
    Return a matrix wildcard_emissions of shape [T, num_tokens] where:
      wildcard_emissions[t, i] = 
          emission[t, tokens[i]] if tokens[i] != -1
          max(emission[t, except blank_id]) if tokens[i] == -1
    """
    T = emission.size(0)
    vocab_size = emission.size(1)
    num_tokens = tokens.size(0)

    # Identify wildcard positions
    wildcard_mask = (tokens == -1)  # [num_tokens]

    # Prepare clamped tokens (so -1 doesn't break .gather())
    clamped_tokens = tokens.clamp(min=0)

    # Gather the needed emission for each frame and each token
    # shape -> [T, num_tokens]
    # we can do: emission[:, clamped_tokens] => [T, num_tokens]
    gathered_scores = emission.index_select(dim=1, index=clamped_tokens)

    # Now compute the max valid emission at each frame, excluding blank
    # shape -> [T], then unsqueeze -> [T, 1]
    max_valid = emission.clone()
    max_valid[:, blank_id] = float('-inf')
    max_per_frame = max_valid.max(dim=1, keepdim=True).values  # [T, 1]

    # Merge them: if token == -1, use max_per_frame; else use gathered_scores
    # broadcast wildcard_mask: [1, num_tokens], so it matches [T, num_tokens]
    wildcard_emissions = torch.where(
        wildcard_mask.unsqueeze(0),
        max_per_frame,
        gathered_scores
    )
    return wildcard_emissions


# -------------------------------------------------------------------------
# 2) Optimized DP (get_trellis)
#    - Precompute wildcard_emissions.
#    - Then fill trellis with a single loop in TorchScript.
# -------------------------------------------------------------------------
@torch.jit.script
def get_trellis_optimized(
    emission: Tensor,             # [num_frame, vocab_size]
    tokens: Tensor,               # [num_tokens]
    wildcard_emissions: Tensor,   # [num_frame, num_tokens]
    blank_id: int = 0
) -> Tensor:
    """
    Equivalent to get_trellis(...), but uses precomputed wildcard_emissions
    and is TorchScript-compiled for speed.

    Returns:
        trellis: [num_frame, num_tokens]
    """
    num_frame = emission.size(0)
    num_tokens = tokens.size(0)

    trellis = torch.zeros(
        (num_frame, num_tokens),
        dtype=emission.dtype,
        device=emission.device
    )

    # 1) Fill first column with cumsum of blank
    if num_frame > 1:
        trellis[1:, 0] = torch.cumsum(emission[1:, blank_id], dim=0)

    # 2) The first row (except [0,0]) is -inf
    if num_tokens > 1:
        trellis[0, 1:] = float('-inf')

    # 3) The original code sets trellis[-num_tokens+1:, 0] = +inf
    #    We'll do it carefully (if num_tokens <= num_frame, etc.)
    start_idx = max(num_frame - num_tokens + 1, 0)
    trellis[start_idx:, 0] = float('inf')

    # 4) DP for t in [0..num_frame-2], fill row t+1
    #    - stay   = trellis[t, 1..] + emission[t, blank_id]
    #    - change = trellis[t, :-1] + wildcard_emissions[t, 1..]
    for t in range(num_frame - 1):
        stay = trellis[t, 1:] + emission[t, blank_id]
        change = trellis[t, :-1] + wildcard_emissions[t, 1:]
        trellis[t + 1, 1:] = torch.maximum(stay, change)

    return trellis


# -------------------------------------------------------------------------
# 3) Optimized Backtracking
#    - Instead of calling get_wildcard_emission(...) for each step,
#      we just read p_change = wildcard_emissions[t-1, j].
# -------------------------------------------------------------------------
def backtrack_optimized(
    trellis: Tensor,            # [T, N]
    emission: Tensor,           # [T, vocab_size]
    tokens: List[int],          # or Tensor
    wildcard_emissions: Tensor, # [T, num_tokens]
    blank_id: int = 0
) -> List[Point]:
    """
    Equivalent to your backtrack(...), but uses the precomputed
    wildcard_emissions to avoid repeated function calls.
    """
    if not isinstance(tokens, torch.Tensor):
        tokens_t = torch.tensor(tokens, device=trellis.device)
    else:
        tokens_t = tokens

    T = trellis.size(0) - 1
    N = trellis.size(1) - 1

    t, j = T, N

    # Start path
    start_prob = emission[t, blank_id].exp().item()
    path = [Point(j, t, start_prob)]

    while j > 0:
        assert t > 0, "Ran out of frames in backtrack"

        # p_stay and p_change
        p_stay = emission[t - 1, blank_id]
        p_change = wildcard_emissions[t - 1, j]  # Precomputed

        stayed = trellis[t - 1, j] + p_stay
        changed = trellis[t - 1, j - 1] + p_change

        t -= 1
        if changed > stayed:
            j -= 1

        # Probability for visualization only
        prob = (p_change if changed > stayed else p_stay).exp().item()
        path.append(Point(j, t, prob))

    while t > 0:
        prob = emission[t - 1, blank_id].exp().item()
        path.append(Point(j, t - 1, prob))
        t -= 1

    return path[::-1]


# -------------------------------------------------------------------------
# 4) Optimized Beam Backtracking
#    - Similarly uses precomputed wildcard_emissions.
# -------------------------------------------------------------------------
def backtrack_beam_optimized(
    trellis: Tensor,
    emission: Tensor,
    tokens: List[int],
    wildcard_emissions: Tensor,
    blank_id: int = 0,
    beam_width: int = 5
) -> List[Point]:
    """
    Equivalent to backtrack_beam(...), but with batched wildcard lookup.
    """
    if not isinstance(tokens, torch.Tensor):
        tokens_t = torch.tensor(tokens, device=trellis.device)
    else:
        tokens_t = tokens

    T = trellis.size(0) - 1
    N = trellis.size(1) - 1

    init_state = BeamState(
        token_index=N,
        time_index=T,
        score=trellis[T, N],
        path=[Point(N, T, emission[T, blank_id].exp().item())]
    )
    beams = [init_state]

    while beams and beams[0].token_index > 0:
        next_beams = []

        for beam in beams:
            t, j = beam.time_index, beam.token_index
            if t <= 0:
                continue

            p_stay = emission[t - 1, blank_id]
            p_change = wildcard_emissions[t - 1, j]  # Use precomputed

            stay_score = trellis[t - 1, j]
            change_score = trellis[t - 1, j - 1] if j > 0 else float('-inf')

            # Stay
            if not math.isinf(stay_score):
                new_path = beam.path.copy()
                new_path.append(Point(j, t - 1, p_stay.exp().item()))
                next_beams.append(BeamState(j, t - 1, stay_score, new_path))

            # Change
            if j > 0 and not math.isinf(change_score):
                new_path = beam.path.copy()
                new_path.append(Point(j - 1, t - 1, p_change.exp().item()))
                next_beams.append(BeamState(j - 1, t - 1, change_score, new_path))

        beams = sorted(next_beams, key=lambda x: x.score, reverse=True)[:beam_width]

        if not beams:
            break

    if not beams:
        return None

    best_beam = beams[0]
    t = best_beam.time_index
    j = best_beam.token_index

    # Fill out any leftover frames
    while t > 0:
        prob = emission[t - 1, blank_id].exp().item()
        best_beam.path.append(Point(j, t - 1, prob))
        t -= 1

    return best_beam.path[::-1]


PATCHED_DEFAULT_ALIGN_MODELS_HF = {
    'ja': 'jonatasgrosman/wav2vec2-large-xlsr-53-japanese',
    'zh': 'jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn',
    'nl': 'jonatasgrosman/wav2vec2-large-xlsr-53-dutch',
    'uk': 'Yehor/wav2vec2-xls-r-300m-uk-with-small-lm',
    'pt': 'jonatasgrosman/wav2vec2-large-xlsr-53-portuguese',
    'ar': 'jonatasgrosman/wav2vec2-large-xlsr-53-arabic',
    'cs': 'comodoro/wav2vec2-xls-r-300m-cs-250',
    'ru': 'jonatasgrosman/wav2vec2-large-xlsr-53-russian',
    'pl': 'jonatasgrosman/wav2vec2-large-xlsr-53-polish',
    'hu': 'jonatasgrosman/wav2vec2-large-xlsr-53-hungarian',
    'fi': 'jonatasgrosman/wav2vec2-large-xlsr-53-finnish',
    'fa': 'jonatasgrosman/wav2vec2-large-xlsr-53-persian',
    'el': 'jonatasgrosman/wav2vec2-large-xlsr-53-greek',
    'tr': 'mpoyraz/wav2vec2-xls-r-300m-cv7-turkish',
    'da': 'CoRal-project/roest-wav2vec2-315m-v2',
    'he': 'imvladikon/wav2vec2-xls-r-300m-hebrew',
    # 'vi': 'nguyenvulebinh/wav2vec2-base-vi',
    'vi': 'nguyenvulebinh/wav2vec2-large-vi-vlsp2020',
    'ko': 'kresnik/wav2vec2-large-xlsr-korean',
    'ur': 'kingabzpro/wav2vec2-large-xls-r-300m-Urdu',
    'te': 'anuragshas/wav2vec2-large-xlsr-53-telugu',
    'hi': 'theainerd/Wav2Vec2-large-xlsr-hindi',
    'ca': 'softcatala/wav2vec2-large-xlsr-catala',
    'ml': 'gvs/wav2vec2-large-xlsr-malayalam',
    'no': 'NbAiLab/nb-wav2vec2-1b-bokmaal-v2',
    'nn': 'NbAiLab/nb-wav2vec2-1b-nynorsk',
    'sk': 'comodoro/wav2vec2-xls-r-300m-sk-cv8',
    'sl': 'anton-l/wav2vec2-large-xlsr-53-slovenian',
    'hr': 'classla/wav2vec2-xls-r-parlaspeech-hr',
    'ro': 'gigant/romanian-wav2vec2',
    'eu': 'stefan-it/wav2vec2-large-xlsr-53-basque',
    'gl': 'ifrz/wav2vec2-large-xlsr-galician',
    'ka': 'xsway/wav2vec2-large-xlsr-georgian',
    'sv': 'KBLab/wav2vec2-large-voxrex-swedish',
    'kk': 'aismlv/wav2vec2-large-xlsr-kazakh',
    # Added:
    'id': 'indonesian-nlp/wav2vec2-large-xlsr-indonesian',
    # Replaces DEFAULT_ALIGN_MODELS_TORCH
    'en': 'jonatasgrosman/wav2vec2-xls-r-1b-english',
    'fr': 'jonatasgrosman/wav2vec2-large-xlsr-53-french',
    'de': 'jonatasgrosman/wav2vec2-large-xlsr-53-german',
    'es': 'jonatasgrosman/wav2vec2-large-xlsr-53-spanish',
    'it': 'jonatasgrosman/wav2vec2-large-xlsr-53-italian',
}

DEFAULT_ALIGN_MODELS_TORCH = {
    # Replaced them with 'jonatasgrosman/wav2vec2-large-xlsr-*' versions
}

whisperx_alignment.DEFAULT_ALIGN_MODELS_HF = PATCHED_DEFAULT_ALIGN_MODELS_HF
whisperx_alignment.DEFAULT_ALIGN_MODELS_TORCH = DEFAULT_ALIGN_MODELS_TORCH
whisperx_alignment.align = patched_align

def patched_assign_word_speakers_vectorized(diarize_df, transcript_result, fill_nearest=False):
    """
    1) Collect all words from transcript into a single DataFrame (words_df).
    2) Compute overlap with diarize_df in a single pass.
    3) Assign word-level speakers from largest overlap.
    4) (Optionally) assign segment-level speakers from word-level results.
    """

    transcript_segments = transcript_result['segments']

    # Build a list of dicts of word info: 
    #   segment_idx, word_idx, w_start, w_end
    # so we can make a DataFrame.
    rows = []
    for seg_idx, seg in enumerate(transcript_segments):
        seg_words = seg.get('words', [])
        for w_idx, w in enumerate(seg_words):
            # Pull start/end from the word. In case they're missing,
            # you might skip or handle carefully.
            if 'start' in w and 'end' in w:
                rows.append({
                    'segment_idx': seg_idx,
                    'word_idx': w_idx,
                    'start': w['start'],
                    'end':   w['end']
                })
    words_df = pd.DataFrame(rows)

    # Early exit if no words
    if words_df.empty:
        return transcript_result

    # Cross join words_df with diarize_df to compute intersection
    # A quick hack for cross join is merge on a dummy key = 1
    words_df['_tmp'] = 1
    diarize_df['_tmp'] = 1
    merged = pd.merge(words_df, diarize_df, on='_tmp', suffixes=('', '_dia'))

    # Clean up the temp columns
    words_df.drop(columns=['_tmp'], inplace=True)
    diarize_df.drop(columns=['_tmp'], inplace=True)

    # intersection = min(end, end_dia) - max(start, start_dia)
    merged['intersection'] = np.minimum(merged['end'], merged['end_dia']) - \
                             np.maximum(merged['start'], merged['start_dia'])

    if not fill_nearest:
        # filter rows with intersection > 0
        merged = merged[merged['intersection'] > 0]

    # Now sum intersection by (segment_idx, word_idx, speaker)
    grouped = merged.groupby(['segment_idx', 'word_idx', 'speaker'], as_index=False)['intersection'].sum()

    # We'll pick the speaker with max intersection for each word.
    # Easiest: sort, then drop_duplicates(keep='first')
    grouped.sort_values(['segment_idx', 'word_idx', 'intersection'], 
                        ascending=[True, True, False], inplace=True)
    # keep only row with the highest intersection per (segment_idx, word_idx)
    best = grouped.drop_duplicates(subset=['segment_idx','word_idx'], keep='first')

    # Turn that into a dictionary so we can quickly assign back
    # {(segment_idx, word_idx): speaker, ...}
    best_dict = {
        (row.segment_idx, row.word_idx): row.speaker
        for _, row in best.iterrows()
    }

    # Assign word speakers in transcript_result
    for seg_idx, seg in enumerate(transcript_segments):
        for w_idx, w in enumerate(seg.get('words', [])):
            spk = best_dict.get((seg_idx, w_idx), None)
            if spk:
                w['speaker'] = spk

    # Optionally, assign each segment's speaker by 
    # majority vote among the words in that segment.
    for seg_idx, seg in enumerate(transcript_segments):
        speakers = [w['speaker'] for w in seg.get('words', []) if 'speaker' in w]
        if speakers:
            # pick the most common speaker among words
            seg['speaker'] = max(set(speakers), key=speakers.count)
        else:
            seg['speaker'] = None

    return transcript_result


whisperx_diarize.assign_word_speakers = patched_assign_word_speakers_vectorized


def patched_load_model(
    whisper_arch,
    device,
    device_index=0,
    compute_type='float16',
    asr_options=None,
    language: Optional[str] = None,
    vad_model=None,
    vad_options=None,
    model: Optional[whisperx_asr.WhisperModel] = None,
    task='transcribe',
    download_root=None,
    local_files_only: bool = False,         # ← added back
    threads=4,
    # added additional options
    flash_attention: bool = False,
    tensor_parallel: bool = False,
):
    if whisper_arch.endswith('.en'):
        language = 'en'

    model = model or whisperx_asr.WhisperModel(
        whisper_arch,
        device=device,
        device_index=device_index,
        compute_type=compute_type,
        download_root=download_root,
        local_files_only=local_files_only,  # ← forwarded here
        cpu_threads=threads,
        flash_attention=flash_attention,
        tensor_parallel=tensor_parallel,
    )
    if language is not None:
        tokenizer = faster_whisper.tokenizer.Tokenizer(
            model.hf_tokenizer, model.model.is_multilingual, task=task, language=language
        )
    else:
        logger.info(
            'No language specified, language will be first be detected for each audio file (increases inference time).'
        )
        tokenizer = None

    default_asr_options = {
        'beam_size': 5,
        'best_of': 5,
        'patience': 1,
        'length_penalty': 1,
        'repetition_penalty': 1,
        'no_repeat_ngram_size': 0,
        'temperatures': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        'compression_ratio_threshold': 2.4,
        'log_prob_threshold': -1.0,
        'no_speech_threshold': 0.6,
        'condition_on_previous_text': False,
        'prompt_reset_on_temperature': 0.5,
        'initial_prompt': None,
        'prefix': None,
        'suppress_blank': True,
        'suppress_tokens': [-1],
        'without_timestamps': True,
        'max_initial_timestamp': 0.0,
        'word_timestamps': False,
        'prepend_punctuations': '"\'“¿([{-',
        'append_punctuations': '"\'.。,，!！?？:：”)]}、',
        'suppress_numerals': False,
        'max_new_tokens': None,
        'clip_timestamps': None,
        'hallucination_silence_threshold': None,
        'hotwords': None,
        'multilingual': False,
    }
    

    if asr_options is not None:
        default_asr_options.update(asr_options)
    
    NUMERAL_SYMBOLS = "0123456789@#%&*+=_$-"        
    def find_numeral_symbol_tokens(tokenizer):
        numeral_symbol_tokens = []
        for i in range(tokenizer.eot):
            token = tokenizer.decode([i]).removeprefix(" ")
            has_numeral_symbol = any(c in NUMERAL_SYMBOLS for c in token)
            if has_numeral_symbol:
                numeral_symbol_tokens.append(i)
        return numeral_symbol_tokens
        
    if suppress_numerals := asr_options.get('suppress_numerals', False):
        numeral_symbol_tokens = find_numeral_symbol_tokens(tokenizer)
        if numeral_symbol_tokens:
            logger.info(
                f'Suppressing numeral symbols: {NUMERAL_SYMBOLS} '
                f'({len(numeral_symbol_tokens)} tokens: {numeral_symbol_tokens})'
            )
            default_asr_options['suppress_tokens'] += numeral_symbol_tokens
        
    logger.info(
        f'Loading Whisper model {whisper_arch} with device {device}, compute type {compute_type} and params: {default_asr_options}'
    )

    suppress_numerals = default_asr_options['suppress_numerals']
    del default_asr_options['suppress_numerals']

    default_asr_options = faster_whisper.transcribe.TranscriptionOptions(**default_asr_options)

    default_vad_options = {'vad_onset': 0.500, 'vad_offset': 0.363}

    if vad_options is not None:
        default_vad_options.update(vad_options)

    # not need, because we use Silero VAD
    vad_model = None

    return model, whisperx_asr.FasterWhisperPipeline(
        model=model, vad=None,
        options=default_asr_options,
        tokenizer=tokenizer,
        language=language,
        suppress_numerals=suppress_numerals,
        vad_params=None,
    )

whisperx.load_model = patched_load_model

import copy
import torch
import functools
import transformers
from loguru import logger
from whisperx.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from typing import List, Optional, Tuple, Union, Dict

from faster_whisper.transcribe import get_ctranslate2_storage


def no_mixed_precision(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if torch.cuda.is_available():
            with torch.amp.autocast(device_type='cuda',enabled=False):
                return func(*args, **kwargs)
        else:
            return func(*args, **kwargs)
    return wrapper


def audio_data_chunk_gen(audio_data, vad_segments):
    sample_rate = whisperx_asr.SAMPLE_RATE
    for segment in vad_segments:
        chunk = audio_data[int(segment['start'] * sample_rate) : int(segment['end'] * sample_rate)]
        yield {'inputs': pad_or_trim(chunk)}

def no_mixed_precision(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if torch.cuda.is_available():
            with torch.amp.autocast(device_type='cuda',enabled=False):
                return func(*args, **kwargs)
        else:
            return func(*args, **kwargs)
    return wrapper


def audio_data_chunk_gen(audio_data, vad_segments):
    sample_rate = whisperx_asr.SAMPLE_RATE
    for segment in vad_segments:
        chunk = audio_data[int(segment['start'] * sample_rate) : int(segment['end'] * sample_rate)]
        yield {'inputs': pad_or_trim(chunk)}

import time
import ctranslate2
from loguru import logger
from contextlib import contextmanager

class timeit:
    def __init__(self, prefix: str = ''):
        self.prefix = prefix

    def __enter__(self):
        self._start = time.time()
        return self  # in case you want to attach data to it

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.time() - self._start
        logger.info(f"{self.prefix}time taken: {elapsed:.1f} seconds")

from wtpsplit import SaT
from typing import List, Optional
from dataclasses import dataclass, field
from pyannote.core import Annotation
from whisperx.types import SingleSegment, TranscriptionResult

ending_punctuation = {'!', '.', '?', '¿', '、', '。', '！', '？'}
other_punctuation = {'"', "'", '：', ':', ',', '，', '(', ')', '-', '–', '...', '[', ']', '{', '}', '“', '”'}
standard_ellipsis = '...'
full_width_ellipsis = '…'
all_punctuation = ending_punctuation | other_punctuation | {full_width_ellipsis}


def normalize_text(transcription: str) -> str:
    return remove_punctuation(transcription.lower().strip())


def remove_punctuation(text: str) -> str:
    translation_table = str.maketrans({key: None for key in all_punctuation if len(key) == 1})
    return text.translate(translation_table)

@dataclass
class TranscribedSegmentMeta:
    transcription: str
    start: float
    end: float
    speakers: List[str]
    avg_cer: float
    avg_scr: float
    
    # Neural codec information
    neural_codec_type: Optional[str] = field(default=None)
    nc_codes : List[List[int]] = field(default=None)
    nc_recon_std : Optional[float]  = field(default=None)
    nc_mel_l1_loss : Optional[float]  = field(default=None)

    # Speed information
    speech_per_char: Optional[float] = field(default=None)
    silence_per_char: Optional[float] = field(default=None)

    # Transcription quality information
    max_cer: Optional[float]       = field(default=-1.0)
    init_cer: Optional[float]       = field(default=-1.0)
    last_cer: Optional[float]       = field(default=-1.0) 
    
    init_scr: Optional[float]       = field(default=-1.0)
    last_scr: Optional[float]       = field(default=-1.0) 
    
    start_word_ind: Optional[int]       = field(default=0)
    end_word_ind:   Optional[int]       = field(default=-1) 

HF_TOKEN = os.environ.get("HF_TOKEN", "")
class WhisperInference:
    SAMPLERATE = 16000
    MAX_CHUNK_SIZE = 30  # seconds
    def __init__(self, 
            model_name: str = 'large-v3',
            hf_token: str = HF_TOKEN,
            batch_size: int = 24,
            language: str = None,
            flash_attention: bool = False,
        ):
        self.language = language
        self.batch_size = batch_size

        self.cuda_available = torch.cuda.is_available()
        if self.cuda_available:
            self.device, compute_type, self.num_workers, self.batch_size = 'cuda', 'float16', 0, batch_size
        else:
            self.device, compute_type, self.num_workers, self.batch_size = 'cpu', 'auto', 1, 1

        self.whisper_model = whisperx.load_model(
            model_name,
            self.device,
            language=self.language,
            compute_type=compute_type,
            flash_attention=flash_attention,
            asr_options={
                'condition_on_previous_text': False,
                'suppress_tokens': [-1, 50364],
                'suppress_numerals': True,
            }
        )[1]

        self.diarize_pipeline : DiarizationPipeline = whisperx_diarize.DiarizationPipeline(
            model_name="pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
            device=self.device
        )
        # self.diarize_pipeline.model.embedding_batch_size = self.batch_size # default 1,
        # self.diarize_pipeline.model.segmentation_batch_size = 4 * self.batch_size # default 32
        # self.diarize_pipeline.model.embedding_batch_size = 8
        # self.diarize_pipeline.model.segmentation_batch_size = 8
        
        self.diarize_pipeline.model.embedding_batch_size = 8
        self.diarize_pipeline.model._segmentation.batch_size = 8
        
        self.diarize_pipeline.model._embedding.model_._fbank = no_mixed_precision(
            self.diarize_pipeline.model._embedding.model_._fbank
        )

        self.align_model = whisperx.load_align_model(
            language_code=self.language, device=self.device)
        
        self.feature_extractor = transformers.WhisperProcessor.from_pretrained(f"openai/whisper-{model_name}")
        
        logger.info('Initializing SaT with: model_name=sat-3l-sm, device={}', self.device)
        self.sat_model = SaT('sat-3l-sm')
        if self.cuda_available:
            self.sat_model.half().to('cuda')

    def reload_model(self):
        # Neede to free vRAM coorectly and solve memory leaks
        # Inspired by: https://github.com/SYSTRAN/faster-whisper/issues/660#issuecomment-2587045734
        self.whisper_model.model.model.unload_model()
        self.whisper_model.model.model.load_model()
        
    def filter_vad_segments(
        self,
        vad_segments: List[Tuple[float, float]],
    ) -> List[int]:
        """
        Filter VAD segments based on minimum and maximum duration.
        """
        filtered_segments_inds = []
        for ind, (start, end) in enumerate(vad_segments):
            duration = end - start
            if duration <= self.MAX_CHUNK_SIZE:
                filtered_segments_inds.append(ind)
            else:
                logger.warning(f"Segment ({start}, {end}) exceeds maximum chunk size of {self.MAX_CHUNK_SIZE} seconds. Skipping.")
        return filtered_segments_inds

    def transcribe(        
        self,
        samples: np.ndarray,
        vad_segments: List[Tuple[float, float]],
        sample_rate: int = 16000,
        align: bool = True,
        diarize_speakers: bool = True,
        redetect_language: bool = False,
        return_speaker_embeddings: bool = False,
        num_speakers: Optional[int] = None,
    ) -> Tuple[Dict[int,TranscribedSegmentMeta], Annotation]:
        # 0. Resample if needed to 16000
        if sample_rate != 16000:
            assert False
        vad_segments_inds = self.filter_vad_segments(vad_segments)
        with timeit(prefix='Language redetection: '):
            if redetect_language:
                result_langs = self.batched_detect_language(samples, [vad_segments[ind] for ind in vad_segments_inds])
                logger.debug(f"Redetected languages: {result_langs}")
                filtered_vad_segments_inds = []
                for seg_ind, (detected_lang, lang_prob) in enumerate(result_langs):
                    if detected_lang == self.language:
                        filtered_vad_segments_inds.append(vad_segments_inds[seg_ind])
                logger.debug(f"Filtered vad segments via language redection [inds]: {vad_segments_inds} -> {filtered_vad_segments_inds}")
                _vad_segments_inds = vad_segments_inds
                vad_segments_inds = filtered_vad_segments_inds
                # if len(filtered_vad_segments_inds) / len(vad_segments_inds) < 0.3:
                    # try:
                    #     import IPython.display as ipd
                    #     for i in range(len(result_langs)):
                    #         start, end = vad_segments[_vad_segments_inds[i]]
                    #         ipd.display(ipd.Audio(samples[int(start*sample_rate):int(end*sample_rate)], rate=sample_rate))
                    # except ImportError:
                    #     pass
        with timeit(prefix='whisper transcribation: '):
            result = self.run_whisper_model(
                samples,
                [vad_segments[ind] for ind in vad_segments_inds],
            )
        with timeit(prefix='alignment: '):
            if align:
                result = whisperx_alignment.align(
                    copy.deepcopy(result['segments']),
                    *self.align_model,
                    samples, self.device,
                    return_char_alignments=False,
                )
                
        with timeit(prefix='segments split: '):
            result['segments'] = self.split_segments(result['segments'], self.language)
                
        with timeit(prefix='diarization: '):
            if diarize_speakers:
                diarize_segments, speaker_embeddings_map, diarization_result = self.apply_diarization_model(
                    samples,
                    min_speakers=num_speakers,
                    max_speakers=num_speakers,
                    return_speaker_embeddings=return_speaker_embeddings,
                )
                diarize_segments['speaker'] = diarize_segments['speaker'].str.lower().str.capitalize()
                result = whisperx_diarize.assign_word_speakers(diarize_segments, result)

        all_words : pd.DataFrame = pd.DataFrame()
        for seg_ind, seg in enumerate(result['segments']):
            aligned_words = pd.DataFrame.from_records(seg['words'])
            if 'speaker' not in aligned_words.columns:
                aligned_words['speaker'] = None
            if not aligned_words.empty:
                aligned_words.loc[:,'segment_index'] = seg_ind
            all_words = pd.concat([all_words, aligned_words], ignore_index=True)
            
        return all_words

    def run_whisper_model(
        self,
        audio_data: np.ndarray,
        vad_segments: List[Tuple[float,float]],
    ):
        if not vad_segments:
            return None

        vad_segments = [{'start' : start, 'end' : end} for start, end in vad_segments]
        logger.info(f"vad_segments : {vad_segments}")

        segments: List[SingleSegment] = []
        for idx, out in enumerate(
            self.whisper_model.__call__(
                audio_data_chunk_gen(audio_data, vad_segments), 
                batch_size=self.batch_size, 
                num_workers=self.num_workers
            )
        ):
            text = out['text']
            if self.batch_size in [0, 1, None]:
                text = text[0]
            # if True:
                # print(f"Transcript: [{round(vad_segments[idx]['start'], 3)} --> {round(vad_segments[idx]['end'], 3)}] {text}")
            segments.append(
                {
                    'text': text.strip(),
                    'start': round(vad_segments[idx]['start'], 3),
                    'end': round(vad_segments[idx]['end'], 3),
                }
            )

        return {'segments': segments, 'language': self.language}

    def split_segments(self, segments: List[Dict[str, Any]], language: str) -> List[Dict[str, Any]]:
        joint_text = ' '.join(s['text'] for s in segments)
        if not joint_text:
            return []

        sentence_split = self.sat_model.split(joint_text)
        if len(sentence_split) == len(segments):
            return segments

        for segment in segments:
            words = segment.get('words')
            if words is None:
                if language not in whisperx_alignment.LANGUAGES_WITHOUT_SPACES:
                    words = [{'word': word} for word in segment['text'].split(' ')]
                    words[0]['start'] = segment['start']
                    words[-1]['end'] = segment['end']
                    segment['words'] = words
                else:
                    segment['words'] = [{'word': segment['text'], 'start': segment['start'], 'end': segment['end']}]

        joint_segment = {
            'text': joint_text,
            'start': segments[0]['start'],
            'end': segments[-1]['end'],
            'words': [word for segment in segments for word in segment['words']],
        }

        new_segments = []
        split_start_ix = 0
        split_end_ix = None
        for sentence in sentence_split:
            sentence_words = normalize_text(sentence.replace('-', ' ')).split(' ')
            for ix, word in enumerate(joint_segment['words'][split_start_ix:]):
                norm_words = normalize_text(word['word'].replace('-', ' ')).split(' ')
                sentence_end = False
                for norm_word in norm_words:
                    if norm_word not in sentence_words:
                        split_end_ix = split_start_ix + ix - 1
                        sentence_end = True
                        break
                    sentence_words.remove(norm_word)
                if sentence_end:
                    break
            else:
                split_end_ix = -1

            new_segments.append(
                {
                    'text': sentence.strip().capitalize(),
                    'start': joint_segment['words'][split_start_ix].get('start'),
                    'end': joint_segment['words'][split_end_ix].get('end'),
                    'words': (
                        joint_segment['words'][split_start_ix : split_end_ix + 1]
                        if split_end_ix != -1
                        else joint_segment['words'][split_start_ix:]
                    ),
                }
            )

            split_start_ix = split_end_ix + 1

        if new_segments[0]['start'] is None:
            new_segments[0]['start'] = joint_segment['start']
        if new_segments[-1]['end'] is None:
            new_segments[-1]['end'] = joint_segment['end']

        return new_segments

    def apply_diarization_model(
        self,
        audio: Union[str, np.ndarray],
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        return_speaker_embeddings: bool = False,
    ) -> Tuple[pd.DataFrame, Dict[str, np.array]]:
        audio_data = {'waveform': torch.from_numpy(audio[None, :]), 'sample_rate': 16000}
        if self.cuda_available:
            with torch.amp.autocast(device_type=self.device, enabled=True), torch.no_grad():
                diarization_result = self.diarize_pipeline.model(
                    audio_data,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    return_embeddings=return_speaker_embeddings,
                )
        else:
            with torch.no_grad():
                diarization_result = self.diarize_pipeline.model(
                    audio_data,
                    min_speakers=min_speakers,
                    max_speakers=max_speakers,
                    return_embeddings=return_speaker_embeddings,
                )
        
        speaker_embeddings = None
        if return_speaker_embeddings:
            segments, speaker_embeddings = diarization_result
        else:
            segments = diarization_result

        speaker_embeddings_map = {}
        if speaker_embeddings is not None:
            for ix, centroid in enumerate(speaker_embeddings):
                ix = str(ix) if ix >= 10 else f'0{ix}'
                speaker_name = f'SPEAKER_{ix}'.lower().capitalize()
                speaker_embeddings_map[speaker_name] = centroid

        diarize_df = pd.DataFrame(segments.itertracks(yield_label=True), columns=['segment', 'label', 'speaker'])
        diarize_df['start'] = diarize_df['segment'].apply(lambda x: x.start)
        diarize_df['end'] = diarize_df['segment'].apply(lambda x: x.end)
        return diarize_df, speaker_embeddings_map, diarization_result
    
    def batched_detect_language(
        self,
        audio_data: np.ndarray,
        vad_segments: List[Tuple[float, float]],
    ) -> List[str]:
        # Inspired by following test: https://github.com/OpenNMT/CTranslate2/blob/617405f4b050e994e829d527da6caa0e0030afe7/python/tests/test_transformers.py#L771-L797
        
        audios = []
        for start, end in vad_segments:
            # We assume that the audio_data is already in the correct format and vad segments are valid.
            assert end - start <= self.MAX_CHUNK_SIZE, f"Segment ({start}, {end}) exceeds maximum chunk size of {self.MAX_CHUNK_SIZE} seconds."
            audios.append(audio_data[int(start * self.SAMPLERATE) : int(end * self.SAMPLERATE)])
            
        def _get_features(audio):
            # Pad after computing the log-Mel spectrogram to match the openai/whisper behavior.
            inputs = self.feature_extractor(audio, padding=False, sampling_rate=16000)
            features = inputs.input_features[0]
            features = np.pad(features, [(0, 0), (0, 3000 - features.shape[-1])])
            return features
        
        def _batchify(features, batch_size):
            # Batchify the features into chunks of batch_size
            return [features[i:i + batch_size] for i in range(0, len(features), batch_size)]

        features = np.stack(list(map(_get_features, audios)))
        
        results = []
        for feats_batch in _batchify(features, self.batch_size):
            feats_batch_ct2 : ctranslate2.StorageView = get_ctranslate2_storage(feats_batch)
            try:
                for result in self.whisper_model.model.model.detect_language(feats_batch_ct2):
                    best_lang, best_prob = result[0]
                    results.append((best_lang[2:-2], best_prob))
            except:
                logger.exception("Error during language detection")
            finally:
                del feats_batch_ct2
        gc.collect()
        torch.cuda.empty_cache()
        return results
    
def transcription_df_to_segments_meta(
    all_words: pd.DataFrame, space_char: str = ' ', seg_ind_col : str = 'segment_index', return_index : bool = False
) -> List[TranscribedSegmentMeta]:
    """ Convert a DataFrame of words with timestamps and speakers into a list of TranscribedSegmentMeta. """
    segments_meta = []
    segments_inds = []
    for segment_index, group in all_words.groupby(seg_ind_col):
        try:
            group = group.sort_values(by='start')
            indexes = group.index.copy()
            group = group.reset_index(drop=True)
            transcription = space_char.join(group['word'].tolist())
            
            if 'start_fixed' in group.columns:
                start = group.loc[group.index.min(),'start_fixed'].item()
                if np.isnan(start):
                    logger.debug(f'start_fixed is nan! {group}')
                    start = group['start'].min()
            else:
                start = group['start'].min()
                
            if 'end_fixed' in group.columns:
                end = group.loc[group.index.max(),'end_fixed'].item()
                if np.isnan(end):
                    logger.debug(f'end_fixed is nan! {group}')
                    end = group['end'].max()
            else:
                end = group['end'].max()
                
            speakers = group['speaker'].unique().tolist()
            avg_cer = group['cer'].mean()
            avg_scr = group['score'].mean()
            
            segments_meta.append(TranscribedSegmentMeta(
                transcription=transcription,
                start=start,
                end=end,
                speakers=speakers,
                avg_cer=avg_cer,
                max_cer=group['cer'].max(),
                init_cer=group['cer'].iloc[0].item(),
                last_cer=group['cer'].iloc[-1].item(),
                avg_scr=avg_scr,
                init_scr=group['score'].iloc[0].item(),
                last_scr=group['score'].iloc[-1].item(),
                start_word_ind=int(indexes[0]),
                end_word_ind=int(indexes[-1])
            ))
            segments_inds.append(segment_index)
        except Exception as ex:
            logger.exception(f'Dropping segment {group}',exc_info=False, stack_info=False)
    if return_index:
        return segments_inds, segments_meta
    else:
        return segments_meta
    
import resampy
import torchaudio

class WhisperXAligner:
    SAMPLERATE = 16000

    def __init__(
        self,
        device: Optional[torch.device] = None,
    ):
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self._align_models: Dict[str, Tuple[Any, dict]] = {}  # lang -> (model, metadata)

    def _get_align_model(self, language: str) -> Tuple[Any, dict]:
        if language not in self._align_models:
            logger.info(f"Loading whisperx align model for language: {language}")
            model, metadata = whisperx.load_align_model(
                language_code=language,
                device=str(self.device),
            )
            self._align_models[language] = (model, metadata)
        return self._align_models[language]

    def prepare_audio(self, audio: Union[str, Path, dict, np.ndarray, torch.Tensor]) -> np.ndarray:
        """Normalize any audio input to a 1D numpy array at 16kHz."""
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
            wav = wav.mean(0).numpy()
            return wav.astype(np.float32)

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
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Align transcript to audio, returning word-level DataFrame.

        Args:
            audio: audio file path, dict(samples=..., samplerate=...), ndarray, or Tensor
            transcript: plain text transcript to align
            language: language code — model loaded lazily and cached per language

        Returns:
            out_df: DataFrame with columns [word, norm_word, start, end, score, cer, decd_word]
            raw_result: full whisperx alignment result dict
        """
        samples = self.prepare_audio(audio)
        duration = len(samples) / self.SAMPLERATE

        align_model, align_metadata = self._get_align_model(language)

        segments = [
            {
                "text": transcript.strip(),
                "start": 0.0,
                "end": duration,
            }
        ]

        result = patched_align(
            transcript=segments,
            model=align_model,
            align_model_metadata=align_metadata,
            audio=samples,
            device=str(self.device),
            return_char_alignments=False,
        )

        records = []
        for seg in result.get("segments", []):
            for w in seg.get("words", []):
                records.append(
                    dict(
                        word=w.get("word", ""),
                        norm_word=w.get("norm_word", w.get("word", "")),
                        start=w.get("start", np.nan),
                        end=w.get("end", np.nan),
                        score=w.get("score", np.nan),
                        cer=w.get("cer", np.nan),
                        decd_word=w.get("decd_word", ""),
                    )
                )

        out_df = pd.DataFrame.from_records(records) if records else pd.DataFrame(
            columns=["word", "norm_word", "start", "end", "score", "cer", "decd_word"]
        )

        return out_df, result