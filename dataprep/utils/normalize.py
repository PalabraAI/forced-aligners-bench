import unicodedata
import re
from jiwer import wer


__all__ = ['SUPPORTED_LANGUAGES', 'SUPPORTED_LANGUAGES_EUROPE', 'SUPPORTED_LANGUAGES_ASIA', 'normalize', 'validate']

SUPPORTED_LANGUAGES_EUROPE = ['en', 'ru', 'de', 'fr', 'it', 'es', 'pt', 'nl', 'pl', 'hu', 'uk', 'ro', 'vi']
SUPPORTED_LANGUAGES_ASIA = ['ko', 'ja', 'zh']
SUPPORTED_LANGUAGES = SUPPORTED_LANGUAGES_EUROPE + SUPPORTED_LANGUAGES_ASIA

ALPHABET = {
    'en': "abcdefghijklmnopqrstuvwxyz'",
    'de': "abcdefghijklmnopqrstuvwxyzßäöü'",
    'fr': "abcdefghijklmnopqrstuvwxyzàâæçèéêëîïôùûüÿœ'",
    'it': "abcdefghijklmnopqrstuvwxyzàèéìîòóù'",
    'es': "abcdefghijklmnopqrstuvwxyzáéíñóúü",
    'pt': "abcdefghijklmnopqrstuvwxyzàáâãçéêíóôõúü",
    'nl': "abcdefghijklmnopqrstuvwxyz'",
    'pl': "abcdefghijklmnoprstuwyzóąćęłńśźż",
    'hu': "abcdefghijklmnopqrstuvwxyzáéíóöúüőű",
    'ro': "abcdefghijklmnopqrstuvwxyzâîășț",
    'vi': "abcdeghiklmnopqrstuvxyàáâãèéêìíòóôõùúýăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ",
    'ru': "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    'uk': "абвгдежзийклмнопрстуфхцчшщьюяєіїґ",
}

def _normalize_common(text):
    text = text.lower()
    # normalize '
    for x in '’‘`ʻ':
        text = text.replace(x, "'")
    # normalize "
    for x in '«»“„”':
        text = text.replace(x, '"')
    # normalize -
    for x in '‑–—−':
        text = text.replace(x, "-")
    # remove main punctuation
    for x in ['.', '!', '?', ',', '…', '।', chr(1567), '。']:  # "।" - hi, chr(1567) - ar, "。" - asia
        text = text.replace(x, ' ')
    # remove the rest punctuation. N.B. ' excluded to avoid apostrophe conflicts
    for x in ['"', '(', ')', '-', ':', ';', '-']:
        text = text.replace(x, ' ')
    # remove leading and trailing apostrophes from each word (preserve internal ones)
    text = ' '.join(word.lstrip("'").rstrip("'") for word in text.split())
    # remove duplicated spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize(lang, text, is_upper=False):
    assert lang in SUPPORTED_LANGUAGES, lang
    if lang in SUPPORTED_LANGUAGES_EUROPE:
        text = _normalize_common(text)
        text = unicodedata.normalize('NFC', text)
        if lang == 'ru':
            text = text.replace('ё', 'е')
        elif lang == 'es':
            text = ' '.join(word.lstrip("¿").lstrip("¡") for word in text.split())
        elif lang == 'nl':
            mapping = {'é': 'e', 'è': 'e', 'ë': 'e', 'ê': 'e',
                       'á': 'a', 'à': 'a', 'ä': 'a',
                       'í': 'i', 'ï': 'i', 'î': 'i',
                       'ó': 'o', 'ò': 'o', 'ö': 'o', 'ô': 'o',
                       'ú': 'u', 'ù': 'u', 'ü': 'u', 'û': 'u'}
            text = ''.join(mapping.get(x, x) for x in text)
        elif lang == 'ro':
            mapping = {'ş': 'ș', 'ţ': 'ț'}
            text = ''.join(mapping.get(x, x) for x in text)
    elif lang in SUPPORTED_LANGUAGES_ASIA:
        for x in ['\n', '『', '』', ' ！', '!', '～', 'ー', 'ロ', '.', '?', '(', ')', '‘', '’', ',', '', '「', '」', '…', '。', '、']:
            text = text.replace(x, ' ')
        text = text.lower().replace(' ', '')
    else:
        assert False
    if is_upper:
        text = text.upper()
    return text

def validate(lang, text, is_upper=False):
    assert lang in SUPPORTED_LANGUAGES
    if lang in SUPPORTED_LANGUAGES_EUROPE:
        alphabet = ALPHABET[lang] + ALPHABET['en']
        if is_upper:
            alphabet = alphabet.upper()
        return all(x in alphabet + ' ' for x in text)
    elif lang in SUPPORTED_LANGUAGES_ASIA:
        assert False, f'{lang} is not supported'
    else:
        assert False, lang


def get_texts_mismatch(lang:str, txt0: str, txt1: str) -> float:
    txt0 = normalize(lang, txt0)
    txt1 = normalize(lang, txt1)
    if not txt0:
        txt0 = '@'
    if not txt1:
        txt1 = '%'
    return (wer(txt0, txt1) + wer(txt1, txt0)) / 2.
