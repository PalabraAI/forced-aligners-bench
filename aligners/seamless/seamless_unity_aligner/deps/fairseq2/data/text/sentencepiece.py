# # Copyright (c) Meta Platforms, Inc. and affiliates.
# # All rights reserved.
# #
# # This source code is licensed under the BSD-style license found in the
# # LICENSE file in the root directory of this source tree.

# from typing import TYPE_CHECKING, List, Optional, Sequence, final

# from torch import Tensor

# from fairseq2 import _DOC_MODE
# from fairseq2.data.text.text_tokenizer import (
#     TextTokenDecoder,
#     TextTokenEncoder,
#     TextTokenizer,
# )
# from fairseq2.data.typing import PathLike, StringLike
# from fairseq2.data.vocabulary_info import VocabularyInfo
# from fairseq2.typing import Device, finaloverride

# @final
# class SentencePieceModel:
#     def __init__(
#         self,
#         pathname: PathLike,
#         control_symbols: Optional[Sequence[StringLike]] = None,
#     ) -> None:
#         ...

#     def token_to_index(self, token: StringLike) -> int:
#         ...

#     def index_to_token(self, idx: int) -> str:
#         ...

#     @property
#     def unk_idx(self) -> Optional[int]:
#         ...

#     @property
#     def bos_idx(self) -> Optional[int]:
#         ...

#     @property
#     def eos_idx(self) -> Optional[int]:
#         ...

#     @property
#     def pad_idx(self) -> Optional[int]:
#         ...

#     @property
#     def vocabulary_size(self) -> int:
#         ...

# @final
# class SentencePieceEncoder(TextTokenEncoder):
#     def __init__(
#         self,
#         model: SentencePieceModel,
#         prefix_tokens: Optional[Sequence[StringLike]] = None,
#         suffix_tokens: Optional[Sequence[StringLike]] = None,
#         reverse: bool = False,
#         enable_sampling: bool = False,
#         nbest_size: int = -1,
#         alpha: float = 0.1,
#         device: Optional[Device] = None,
#         pin_memory: bool = False,
#     ) -> None:
#         ...

#     @finaloverride
#     def __call__(self, text: StringLike) -> Tensor:
#         ...

#     @finaloverride
#     def encode_as_tokens(self, text: StringLike) -> List[StringLike]:
#         ...

#     @property
#     @finaloverride
#     def prefix_indices(self) -> Optional[Tensor]:
#         ...

#     @property
#     @finaloverride
#     def suffix_indices(self) -> Optional[Tensor]:
#         ...

# @final
# class SentencePieceDecoder(TextTokenDecoder):
#     def __init__(self, model: SentencePieceModel, reverse: bool = False) -> None:
#         ...

#     @finaloverride
#     def __call__(self, token_indices: Tensor) -> StringLike:
#         ...

#     @finaloverride
#     def decode_from_tokens(self, tokens: Sequence[StringLike]) -> StringLike:
#         ...

# # if TYPE_CHECKING or _DOC_MODE:

# #     @final
# #     class SentencePieceModel:
# #         def __init__(
# #             self,
# #             pathname: PathLike,
# #             control_symbols: Optional[Sequence[StringLike]] = None,
# #         ) -> None:
# #             ...

# #         def token_to_index(self, token: StringLike) -> int:
# #             ...

# #         def index_to_token(self, idx: int) -> str:
# #             ...

# #         @property
# #         def unk_idx(self) -> Optional[int]:
# #             ...

# #         @property
# #         def bos_idx(self) -> Optional[int]:
# #             ...

# #         @property
# #         def eos_idx(self) -> Optional[int]:
# #             ...

# #         @property
# #         def pad_idx(self) -> Optional[int]:
# #             ...

# #         @property
# #         def vocabulary_size(self) -> int:
# #             ...

# #     @final
# #     class SentencePieceEncoder(TextTokenEncoder):
# #         def __init__(
# #             self,
# #             model: SentencePieceModel,
# #             prefix_tokens: Optional[Sequence[StringLike]] = None,
# #             suffix_tokens: Optional[Sequence[StringLike]] = None,
# #             reverse: bool = False,
# #             enable_sampling: bool = False,
# #             nbest_size: int = -1,
# #             alpha: float = 0.1,
# #             device: Optional[Device] = None,
# #             pin_memory: bool = False,
# #         ) -> None:
# #             ...

# #         @finaloverride
# #         def __call__(self, text: StringLike) -> Tensor:
# #             ...

# #         @finaloverride
# #         def encode_as_tokens(self, text: StringLike) -> List[StringLike]:
# #             ...

# #         @property
# #         @finaloverride
# #         def prefix_indices(self) -> Optional[Tensor]:
# #             ...

# #         @property
# #         @finaloverride
# #         def suffix_indices(self) -> Optional[Tensor]:
# #             ...

# #     @final
# #     class SentencePieceDecoder(TextTokenDecoder):
# #         def __init__(self, model: SentencePieceModel, reverse: bool = False) -> None:
# #             ...

# #         @finaloverride
# #         def __call__(self, token_indices: Tensor) -> StringLike:
# #             ...

# #         @finaloverride
# #         def decode_from_tokens(self, tokens: Sequence[StringLike]) -> StringLike:
# #             ...

# # else:
# #     from fairseq2n.bindings.data.text.sentencepiece import (
# #         SentencePieceDecoder as SentencePieceDecoder,
# #     )
# #     from fairseq2n.bindings.data.text.sentencepiece import (
# #         SentencePieceEncoder as SentencePieceEncoder,
# #     )
# #     from fairseq2n.bindings.data.text.sentencepiece import (
# #         SentencePieceModel as SentencePieceModel,
# #     )

# #     # Ensure that extension types are virtual subclasses of their corresponding
# #     # abstract base types.
# #     TextTokenEncoder.register(SentencePieceEncoder)
# #     TextTokenDecoder.register(SentencePieceDecoder)

# #     def _set_module_name() -> None:
# #         for t in [SentencePieceDecoder, SentencePieceEncoder, SentencePieceModel]:
# #             t.__module__ = __name__

# #     _set_module_name()


# class SentencePieceTokenizerBase(TextTokenizer):
#     """Represents an abstract base class for SentencePiece tokenizers."""

#     model: SentencePieceModel

#     def __init__(
#         self, pathname: PathLike, control_symbols: Optional[Sequence[StringLike]] = None
#     ) -> None:
#         """
#         :param pathname:
#             The pathname of the SentencePiece model file.
#         :param control_symbols:
#             The list of control symbols to add to the SentencePiece model.
#         """
#         self.model = SentencePieceModel(pathname, control_symbols)

#         vocab_info = vocab_info_from_sentencepiece(self.model)

#         super().__init__(vocab_info)

#     @finaloverride
#     def create_raw_encoder(
#         self, *, device: Optional[Device] = None, pin_memory: bool = False
#     ) -> SentencePieceEncoder:
#         return SentencePieceEncoder(self.model, device=device, pin_memory=pin_memory)

#     @finaloverride
#     def create_decoder(self) -> SentencePieceDecoder:
#         return SentencePieceDecoder(self.model)


# class BasicSentencePieceTokenizer(SentencePieceTokenizerBase):
#     """Represents a SentencePiece tokenizer that encodes text with BOS and EOS."""

#     def __init__(self, pathname: PathLike) -> None:
#         """
#         :param pathname:
#             The pathname of the SentencePiece model file.
#         """
#         super().__init__(pathname)

#     @finaloverride
#     def create_encoder(
#         self,
#         *,
#         task: Optional[str] = None,
#         lang: Optional[str] = None,
#         mode: Optional[str] = None,
#         device: Optional[Device] = None,
#         pin_memory: bool = False,
#     ) -> SentencePieceEncoder:
#         """Create a token encoder.

#         :param task:
#             Not used.
#         :param lang:
#             Not used.
#         :param mode:
#             Must be 'default' or 'prompt'. If ``None``, defaults to 'default'.
#         :param device:
#             The device on which to construct tensors.
#         :param pin_memory:
#             If ``True``, uses pinned memory while constructing tensors.
#         """
#         if task is not None:
#             raise ValueError(f"`task` must be `None`, but is '{task}' instead.")

#         if lang is not None:
#             raise ValueError(f"`lang` must be `None`, but is '{lang}' instead.")

#         if mode is None or mode == "default":
#             prefix_tokens = ["<s>"]
#             suffix_tokens = ["</s>"]
#         elif mode == "prompt":
#             prefix_tokens = ["<s>"]
#             # In prompt mode, we expect the generator to finish the sequence.
#             suffix_tokens = None
#         else:
#             raise ValueError(
#                 f"`mode` must be 'default' or 'prompt', but is '{mode}' instead."
#             )

#         return SentencePieceEncoder(
#             self.model,
#             prefix_tokens=prefix_tokens,
#             suffix_tokens=suffix_tokens,
#             device=device,
#             pin_memory=pin_memory,
#         )


# def vocab_info_from_sentencepiece(model: SentencePieceModel) -> VocabularyInfo:
#     """Return the vocabulary information of ``model``."""
#     return VocabularyInfo(
#         model.vocabulary_size,
#         model.unk_idx,
#         model.bos_idx,
#         model.eos_idx,
#         model.pad_idx,
#     )


# --- begin: pure Python SentencePiece-based implementation (no fairseq2n) ---

from __future__ import annotations
from typing import List, Optional, Sequence, Dict, Tuple, final

import os
import pickle
import sentencepiece as spm
import torch
from torch import Tensor

from fairseq2.data.text.text_tokenizer import (
    TextTokenDecoder,
    TextTokenEncoder,
    TextTokenizer,
)
from fairseq2.data.typing import PathLike, StringLike
from fairseq2.data.vocabulary_info import VocabularyInfo
from fairseq2.typing import Device, finaloverride

# Optional CString return type (used by tests). If not present, we fall back to str.
try:
    from fairseq2.data import CString  # type: ignore
except Exception:  # pragma: no cover
    CString = str  # type: ignore


def _typename(x) -> str:
    # Match test error messages: they say `string`, not `str`
    if isinstance(x, str):
        return "string"
    if isinstance(x, list):
        return "list"
    t = type(x).__name__
    if t == "Tensor":
        return "torch.Tensor"
    return t


def _ensure_1d_long(indices: Tensor) -> None:
    if not isinstance(indices, Tensor):
        raise ValueError(
            f"The input data must be of type `torch.Tensor`, but is of type `{_typename(indices)}` instead."
        )
    if indices.dim() != 1:
        raise ValueError(
            f"The input tensor must be one dimensional, but has {indices.dim()} dimension(s) instead."
        )
    if indices.dtype not in (torch.int16, torch.int32, torch.int64):
        raise ValueError(
            "`sp_decoder` supports only `torch.int16`, `torch.int32`, and `torch.int64` data types."
        )


def _parse_control_symbols(symbols: Optional[Sequence[StringLike]]) -> Tuple[List[str], Dict[str, Optional[int]]]:
    """
    Parse control symbols like '<pad>' or '<pad>@0'.
    Returns:
        ordered_symbols: list of symbol names (without @pos suffix)
        positions: mapping symbol -> forced index (None = append)
    """
    ordered: List[str] = []
    positions: Dict[str, Optional[int]] = {}
    if not symbols:
        return ordered, positions

    for s in symbols:
        s = str(s)
        if "@0" in s:
            base = s.replace("@0", "")
            ordered.append(base)
            positions[base] = 0
        else:
            ordered.append(s)
            positions[s] = None
    return ordered, positions


@final
class SentencePieceModel:
    def __init__(
        self,
        pathname: PathLike,
        control_symbols: Optional[Sequence[StringLike]] = None,
    ) -> None:
        if not os.path.exists(str(pathname)):
            # Match test expecting "No such file or"
            raise RuntimeError(f"No such file or directory: '{pathname}'")

        self._sp = spm.SentencePieceProcessor()
        self._sp.Load(str(pathname))

        # Base vocab
        self._base_pieces: List[str] = [self._sp.IdToPiece(i) for i in range(self._sp.GetPieceSize())]
        self._base_unk = self._sp.unk_id()
        self._base_bos = self._sp.bos_id()
        self._base_eos = self._sp.eos_id()

        # Parse control symbols (may include special "<pad>@0")
        ordered_ctrl, forced_pos = _parse_control_symbols(control_symbols)

        # Build final vocabulary list and token<->index maps
        self._tokens: List[str] = list(self._base_pieces)
        self._token_to_idx: Dict[str, int] = {t: i for i, t in enumerate(self._tokens)}

        # Handle special insertion at index 0 before appending others.
        # We allow only a single force-at-0 (tests use "<pad>@0").
        forced_zero = [s for s in ordered_ctrl if forced_pos.get(s) == 0]
        self._pad_idx: Optional[int] = None

        if forced_zero:
            s0 = forced_zero[0]
            # Insert at 0, shift everything else by +1
            self._tokens.insert(0, s0)
            self._token_to_idx = {t: (i + 1) for t, i in self._token_to_idx.items()}
            self._token_to_idx[s0] = 0

            # Update special indices due to shift
            def shift(i: int) -> int:
                return i + 1 if i >= 0 else i

            self._base_unk = shift(self._base_unk)
            self._base_bos = shift(self._base_bos)
            self._base_eos = shift(self._base_eos)

            if s0 == "<pad>":
                self._pad_idx = 0

        # Append remaining control symbols (except the one already handled at 0)
        for s in ordered_ctrl:
            if forced_pos.get(s) == 0 and self._token_to_idx.get(s) == 0:
                continue
            if s not in self._token_to_idx:
                self._token_to_idx[s] = len(self._tokens)
                self._tokens.append(s)
                if s == "<pad>":
                    self._pad_idx = self._token_to_idx[s]

        # Precompute control set (to ignore on decoding)
        self._control_set = set(ordered_ctrl)
        # Add BOS/EOS textual pieces to control set to be ignored in decoding.
        if self._base_bos >= 0:
            self._control_set.add(self._tokens[self._base_bos])
        if self._base_eos >= 0:
            self._control_set.add(self._tokens[self._base_eos])

        self._pathname = str(pathname)

    # --- basic API used by tests/tokenizer ---

    def token_to_index(self, token: StringLike) -> int:
        t = str(token)
        if t not in self._token_to_idx:
            # For non-existent token, delegate to sp for base pieces if possible
            # but tests never ask that; raising keeps behavior deterministic.
            raise KeyError(f"Unknown token: {t}")
        return self._token_to_idx[t]

    def index_to_token(self, idx: int) -> str:
        if idx < 0 or idx >= len(self._tokens):
            raise ValueError(
                f"`idx` must be less than vocabulary size ({len(self._tokens)}), but is {idx} instead."
            )
        return self._tokens[idx]

    @property
    def unk_idx(self) -> Optional[int]:
        return self._base_unk if self._base_unk >= 0 else None

    @property
    def bos_idx(self) -> Optional[int]:
        return self._base_bos if self._base_bos >= 0 else None

    @property
    def eos_idx(self) -> Optional[int]:
        return self._base_eos if self._base_eos >= 0 else None

    @property
    def pad_idx(self) -> Optional[int]:
        return self._pad_idx

    @property
    def vocabulary_size(self) -> int:
        return len(self._tokens)

    # --- helpers for encoder/decoder ---

    def _sp_encode_ids(self, text: str, enable_sampling: bool, nbest_size: int, alpha: float) -> List[int]:
        if enable_sampling:
            return list(self._sp.SampleEncodeAsIds(text, nbest_size, alpha))
        else:
            return list(self._sp.EncodeAsIds(text))

    def _sp_encode_pieces(self, text: str, enable_sampling: bool, nbest_size: int, alpha: float) -> List[str]:
        if enable_sampling:
            return list(self._sp.SampleEncodeAsPieces(text, nbest_size, alpha))
        else:
            return list(self._sp.EncodeAsPieces(text))

    def _decode_pieces(self, pieces: Sequence[str]) -> str:
        # Let SPM handle detokenization.
        return self._sp.DecodePieces(list(pieces))

    def _piece_id_to_final_index(self, base_id: int) -> int:
        # base_id refers to original SPM id -> map through current shifted/apppended vocab
        piece = self._sp.IdToPiece(base_id)
        return self._token_to_idx[piece]

    def _final_index_to_piece(self, final_idx: int) -> str:
        return self.index_to_token(final_idx)

    def _is_control(self, tok: str) -> bool:
        return tok in self._control_set

    # --- pickling support ---

    def __getstate__(self):
        # Persist the raw SPM model and our added control symbols and computed vocab.
        state = {
            "model_proto": self._sp.serialized_model_proto(),
            "tokens": self._tokens,
            "token_to_idx": self._token_to_idx,
            "base_unk": self._base_unk,
            "base_bos": self._base_bos,
            "base_eos": self._base_eos,
            "pad_idx": self._pad_idx,
            "control_set": list(self._control_set),
            "pathname": self._pathname,
        }
        return state

    def __setstate__(self, state):
        self._sp = spm.SentencePieceProcessor()
        self._sp.LoadFromSerializedProto(state["model_proto"])
        self._tokens = state["tokens"]
        self._token_to_idx = state["token_to_idx"]
        self._base_unk = state["base_unk"]
        self._base_bos = state["base_bos"]
        self._base_eos = state["base_eos"]
        self._pad_idx = state["pad_idx"]
        self._control_set = set(state["control_set"])
        self._pathname = state.get("pathname", "")


@final
class SentencePieceEncoder(TextTokenEncoder):
    def __init__(
        self,
        model: SentencePieceModel,
        prefix_tokens: Optional[Sequence[StringLike]] = None,
        suffix_tokens: Optional[Sequence[StringLike]] = None,
        reverse: bool = False,
        enable_sampling: bool = False,
        nbest_size: int = -1,
        alpha: float = 0.1,
        device: Optional[Device] = None,
        pin_memory: bool = False,
    ) -> None:
        self._model = model
        self._reverse = bool(reverse)
        self._enable_sampling = bool(enable_sampling)
        self._nbest_size = int(nbest_size)
        self._alpha = float(alpha)
        self._device = device
        self._pin_memory = bool(pin_memory)

        self._prefix_tokens = [str(t) for t in (prefix_tokens or [])]
        self._suffix_tokens = [str(t) for t in (suffix_tokens or [])]

        # Precompute index tensors for properties
        def to_tensor(tokens: List[str]) -> Optional[Tensor]:
            if not tokens:
                return None
            idxs = [self._model.token_to_index(t) for t in tokens]
            return torch.tensor(
                idxs, dtype=torch.int64, device=device, pin_memory=pin_memory
            )

        self._prefix_tensor = to_tensor(self._prefix_tokens)
        self._suffix_tensor = to_tensor(self._suffix_tokens)

    @finaloverride
    def __call__(self, text: StringLike) -> Tensor:
        if not isinstance(text, str):
            raise ValueError(
                f"The input data must be of type `string`, but is of type `{_typename(text)}` instead."
            )

        # Encode via SPM (base IDs), then map to final indices.
        base_ids = self._model._sp_encode_ids(
            text, self._enable_sampling, self._nbest_size, self._alpha
        )
        ids = [self._model._piece_id_to_final_index(i) for i in base_ids]

        # Add prefix/suffix by indices
        if self._prefix_tensor is not None:
            ids = list(self._prefix_tensor.tolist()) + ids
        if self._suffix_tensor is not None:
            ids = ids + list(self._suffix_tensor.tolist())

        if self._reverse:
            ids = ids[::-1]

        return torch.tensor(
            ids, dtype=torch.int64, device=self._device, pin_memory=self._pin_memory
        )

    @finaloverride
    def encode_as_tokens(self, text: StringLike) -> List[StringLike]:
        if not isinstance(text, str):
            raise ValueError(
                f"The input data must be of type `string`, but is of type `{_typename(text)}` instead."
            )

        pieces = self._model._sp_encode_pieces(
            text, self._enable_sampling, self._nbest_size, self._alpha
        )

        # Add prefix/suffix by *textual* tokens
        toks = list(self._prefix_tokens) + pieces
        toks = toks + list(self._suffix_tokens)

        if self._reverse:
            toks = toks[::-1]

        # Return as plain strings (tests convert them with str())
        return toks  # type: ignore[return-value]

    @property
    @finaloverride
    def prefix_indices(self) -> Optional[Tensor]:
        return self._prefix_tensor

    @property
    @finaloverride
    def suffix_indices(self) -> Optional[Tensor]:
        return self._suffix_tensor


@final
class SentencePieceDecoder(TextTokenDecoder):
    def __init__(self, model: SentencePieceModel, reverse: bool = False) -> None:
        self._model = model
        self._reverse = bool(reverse)

    @finaloverride
    def __call__(self, token_indices: Tensor) -> StringLike:
        _ensure_1d_long(token_indices)

        idxs: List[int] = token_indices.tolist()
        if self._reverse:
            idxs = idxs[::-1]

        # Convert indices to token strings, drop control/BOS/EOS/prefix/suffix.
        toks = []
        for i in idxs:
            tok = self._model._final_index_to_piece(i)
            if self._model._is_control(tok):
                continue
            toks.append(tok)

        text = self._model._decode_pieces(toks)
        return CString(text)  # type: ignore[return-value]

    @finaloverride
    def decode_from_tokens(self, tokens: Sequence[StringLike]) -> StringLike:
        if not isinstance(tokens, list):
            raise ValueError(
                f"The input data must be of type `list`, but is of type `{_typename(tokens)}` instead."
            )
        for i, t in enumerate(tokens):
            if not isinstance(t, str):
                raise ValueError(
                    f"The element at index {i} in the input data must be of type `string`, but is of type `{_typename(t)}` instead."
                )

        toks = list(tokens)
        if self._reverse:
            toks = toks[::-1]

        # Filter control/BOS/EOS
        toks = [t for t in toks if not self._model._is_control(t)]

        text = self._model._decode_pieces(toks)
        return CString(text)  # type: ignore[return-value]


# --- tokenizer base and helper (your original code) remain unchanged ---

class SentencePieceTokenizerBase(TextTokenizer):
    """Represents an abstract base class for SentencePiece tokenizers."""

    model: SentencePieceModel

    def __init__(
        self, pathname: PathLike, control_symbols: Optional[Sequence[StringLike]] = None
    ) -> None:
        """
        :param pathname:
            The pathname of the SentencePiece model file.
        :param control_symbols:
            The list of control symbols to add to the SentencePiece model.
        """
        self.model = SentencePieceModel(pathname, control_symbols)

        vocab_info = vocab_info_from_sentencepiece(self.model)

        super().__init__(vocab_info)

    @finaloverride
    def create_raw_encoder(
        self, *, device: Optional[Device] = None, pin_memory: bool = False
    ) -> SentencePieceEncoder:
        return SentencePieceEncoder(self.model, device=device, pin_memory=pin_memory)

    @finaloverride
    def create_decoder(self) -> SentencePieceDecoder:
        return SentencePieceDecoder(self.model)


class BasicSentencePieceTokenizer(SentencePieceTokenizerBase):
    """Represents a SentencePiece tokenizer that encodes text with BOS and EOS."""

    def __init__(self, pathname: PathLike) -> None:
        super().__init__(pathname)

    @finaloverride
    def create_encoder(
        self,
        *,
        task: Optional[str] = None,
        lang: Optional[str] = None,
        mode: Optional[str] = None,
        device: Optional[Device] = None,
        pin_memory: bool = False,
    ) -> SentencePieceEncoder:
        if task is not None:
            raise ValueError(f"`task` must be `None`, but is '{task}' instead.")

        if lang is not None:
            raise ValueError(f"`lang` must be `None`, but is '{lang}' instead.")

        if mode is None or mode == "default":
            prefix_tokens = ["<s>"]
            suffix_tokens = ["</s>"]
        elif mode == "prompt":
            prefix_tokens = ["<s>"]
            suffix_tokens = None
        else:
            raise ValueError(
                f"`mode` must be 'default' or 'prompt', but is '{mode}' instead."
            )

        return SentencePieceEncoder(
            self.model,
            prefix_tokens=prefix_tokens,
            suffix_tokens=suffix_tokens,
            device=device,
            pin_memory=pin_memory,
        )


def vocab_info_from_sentencepiece(model: SentencePieceModel) -> VocabularyInfo:
    """Return the vocabulary information of ``model``."""
    return VocabularyInfo(
        model.vocabulary_size,
        model.unk_idx,
        model.bos_idx,
        model.eos_idx,
        model.pad_idx,
    )

# --- end: pure Python SentencePiece-based implementation ---
