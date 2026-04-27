"""Language-specific transcript normalization for forced alignment.

Sits on top of the general LLM-based normalization (`llm_api_tn`). For most
languages this is identity; per-language helpers handle cases where the
orthographic transcript and the acoustic content diverge in ways that hurt
the aligner:

- Vietnamese (`vi`): join syllables of a lexical word into one whitespace
  token so the aligner emits word-level (not syllable-level) crops.
- Hindi (`hi`): apply Devanagari schwa deletion so the char sequence the
  aligner sees matches what is actually pronounced.

Two entry points:

- `normalize_for_alignment(text, lang)` — applied to GT at data-prep time.
  Reshapes the GT into the form that gives the best aligner behavior. For
  most langs identity; for vi/hi as above.
- `normalize_for_metric(text, lang)` — applied to BOTH ref and hyp at
  WER/CER time. Applies the alignment-time transform (so the Whisper
  hypothesis matches the data-prep'd GT) and additionally a Mandarin
  Chinese (`zh`) cleanup: collapse the per-character whitespace FLEURS
  uses for zh transcripts (`邓 迪 大 学` → `邓迪大学`). The per-char spaces
  are kept in meta.csv on purpose — they drive Seamless's char-level
  segmentation — but at CER-time they would inflate the score, since
  Whisper output is a char-stream without inter-CJK spaces.

The dispatch function `normalize_for_alignment(text, lang)` is called both at
data-prep time (`dataprep.load_fleurs`) and at WER-comparison time
(`bench_alignment.compute_metric`). It is idempotent for both vi and hi, so
applying twice is safe.
"""

from __future__ import annotations

_VI_TOKENIZER = None


def normalize_for_alignment(text: str, lang: str) -> str:
    if not isinstance(text, str) or not text:
        return text
    if lang == "vi":
        return _vi_join_lexical(text)
    if lang == "hi":
        return _hi_schwa_delete(text)
    return text


def normalize_for_metric(text: str, lang: str) -> str:
    """WER/CER-time normalization. Includes the alignment-time transform
    plus zh whitespace collapse.
    """
    if not isinstance(text, str) or not text:
        return text
    out = normalize_for_alignment(text, lang)
    if lang == "zh":
        out = _zh_collapse_cjk_spaces(out)
    return out


import re as _re

# CJK Unified Ideographs (basic) + Extension A. Covers the chars FLEURS uses
# in Mandarin transcripts.
_CJK_RANGE = r"㐀-䶿一-鿿"
_CJK_SPACE_CJK = _re.compile(rf"([{_CJK_RANGE}])\s+(?=[{_CJK_RANGE}])")


def _zh_collapse_cjk_spaces(text: str) -> str:
    """Drop whitespace between adjacent CJK characters.

    FLEURS' Mandarin transcripts space-separate every Chinese character
    (`邓 迪 大 学`). Whisper's output for the same audio is char-stream
    without spaces, so without collapsing we'd compute CER on a string
    where every other char is a space — the floor would be ~0.5 even
    for a perfect transcription. Spaces around Latin words / Latin-CJK
    boundaries are preserved (those are real word boundaries).

    Idempotent: a second pass finds no space between adjacent CJK chars.
    """
    prev = None
    out = text
    while prev != out:
        prev = out
        out = _CJK_SPACE_CJK.sub(r"\1", out)
    return out


def _vi_join_lexical(text: str) -> str:
    """Join Vietnamese lexical-word syllables into one whitespace token.

    underthesea outputs joined-syllable words with `_`; we strip the marker
    so each lexical word is a single token. Whisper still emits standard
    spaced Vietnamese, so the same transformation is applied to the
    hypothesis at WER time to keep ref/hyp comparable.
    """
    global _VI_TOKENIZER
    if _VI_TOKENIZER is None:
        from underthesea import word_tokenize as _wt
        _VI_TOKENIZER = _wt
    return _VI_TOKENIZER(text, format="text").replace("_", "")


_DEV_CONS_BASE = set(chr(c) for c in range(0x0915, 0x0939 + 1))
_DEV_CONS_NUKTA = set(chr(c) for c in range(0x0958, 0x095F + 1))
_DEV_CONS = _DEV_CONS_BASE | _DEV_CONS_NUKTA
_DEV_DEP_VOWEL = set(chr(c) for c in range(0x093E, 0x094C + 1)) | {
    "ॢ",
    "ॣ",
}
_DEV_INDEP_VOWEL = set(chr(c) for c in range(0x0905, 0x0914 + 1))
_HALANT = "्"
_NUKTA = "़"
_DEV_VOWEL_SIGN_MOD = {"ऀ", "ँ", "ं", "ः", "॑", "॒"}


def _hi_schwa_delete(text: str) -> str:
    """Devanagari→Devanagari schwa deletion, word by word.

    Rules (per Choudhury & Basu 2003, simplified):
      1. The inherent schwa of a word-final consonant is deleted (insert
         halant) in any word containing ≥2 aksharas.
      2. A medial schwa is deleted iff the preceding akshara already has
         an explicit vowel (matra) and the preceding akshara does not end
         with a halant (avoid creating CCC clusters).
      3. The first akshara's schwa is preserved.
      4. Independent vowels and ZWJ/ZWNJ are passed through unchanged.

    Idempotent: re-running on already-deleted output is a no-op because
    rule 1's check (`has_halant or has_dep_vowel`) blocks re-insertion.
    """
    return " ".join(_hi_word_schwa_delete(w) for w in text.split(" "))


def _hi_word_schwa_delete(word: str) -> str:
    if not word:
        return word
    chars = list(word)
    n = len(chars)

    aksharas = []
    i = 0
    leading = 0
    while i < n and chars[i] not in _DEV_CONS and chars[i] not in _DEV_INDEP_VOWEL:
        i += 1
    leading = i
    while i < n:
        c = chars[i]
        if c in _DEV_CONS:
            cons_block_end = i + 1
            if cons_block_end < n and chars[cons_block_end] == _NUKTA:
                cons_block_end += 1
            j = cons_block_end
            has_halant = False
            has_dep_vowel = False
            if j < n and chars[j] == _HALANT:
                has_halant = True
                j += 1
            elif j < n and chars[j] in _DEV_DEP_VOWEL:
                has_dep_vowel = True
                j += 1
            while j < n and chars[j] in _DEV_VOWEL_SIGN_MOD:
                j += 1
            aksharas.append(
                {
                    "start": i,
                    "cons_end": cons_block_end,
                    "end": j,
                    "kind": "cons",
                    "has_halant": has_halant,
                    "has_dep_vowel": has_dep_vowel,
                }
            )
            i = j
        elif c in _DEV_INDEP_VOWEL:
            j = i + 1
            while j < n and chars[j] in _DEV_VOWEL_SIGN_MOD:
                j += 1
            aksharas.append(
                {
                    "start": i,
                    "cons_end": j,
                    "end": j,
                    "kind": "vowel",
                    "has_halant": False,
                    "has_dep_vowel": True,
                }
            )
            i = j
        else:
            i += 1

    trailing_start = aksharas[-1]["end"] if aksharas else leading

    if len(aksharas) < 2:
        return word

    schwa_bearing = [
        a["kind"] == "cons" and not a["has_halant"] and not a["has_dep_vowel"]
        for a in aksharas
    ]
    last = len(aksharas) - 1
    delete = [False] * len(aksharas)
    if schwa_bearing[last]:
        delete[last] = True

    def _has_vowel_after_deletion(idx: int) -> bool:
        a = aksharas[idx]
        if a["kind"] == "vowel" or a["has_dep_vowel"]:
            return True
        if a["has_halant"]:
            return False
        return not delete[idx]

    for k in range(1, last):
        if not schwa_bearing[k]:
            continue
        if not _has_vowel_after_deletion(k - 1):
            continue
        if not _has_vowel_after_deletion(k + 1):
            continue
        delete[k] = True

    out = list(chars[:leading])
    for k, a in enumerate(aksharas):
        out.extend(chars[a["start"]:a["cons_end"]])
        if delete[k]:
            out.append(_HALANT)
        out.extend(chars[a["cons_end"]:a["end"]])
    out.extend(chars[trailing_start:])
    return "".join(out)
