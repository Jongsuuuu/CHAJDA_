"""텍스트 정규화·토큰화"""
import json
import re
import unicodedata
from functools import lru_cache

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    return _WS.sub(" ", text).strip()


def compact(text: str) -> str:
    return re.sub(r"[\s|,·]", "", unicodedata.normalize("NFC", text or "")).lower()


def jamo(text: str) -> str:
    return unicodedata.normalize("NFD", text or "")


# ---------- 인용 비교용 정규화 ----------
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DECIMAL = re.compile(r"(?<=\d)\.(?=\d)")
_GAP = "\ue000"
_DIGIT_GAP = re.compile(r"(?<=\d)[^0-9a-z가-힣\ue001]+(?=\d)")


def quote_norm(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").lower().replace(_GAP, "").replace("\ue001", "")
    s = _THOUSANDS.sub("", s)
    s = _DECIMAL.sub("\ue001", s)
    s = _DIGIT_GAP.sub(_GAP, s)
    s = re.sub(r"[^0-9a-z가-힣\ue000\ue001]", "", s)
    return s.replace("\ue001", ".")


# ---------- 토크나이저 ----------
_TOKEN = re.compile(r"[A-Za-z]+[A-Za-z0-9\-_.]*|\d+(?:[.,]\d+)*|[가-힣]+")
_CODE_TOKEN = re.compile(r"[A-Za-z]+-?\d[\w\-]*")
_KEEP = ("NN", "NR", "XR", "SL", "SN", "SH", "VV", "VA", "MAG")


def whitespace_tokens(text: str):
    return text.lower().split()


@lru_cache(maxsize=1)
def _kiwi():
    from kiwipiepy import Kiwi
    return Kiwi()


def _pick(tokens, text):
    toks = [t.form.lower() for t in tokens if t.tag.startswith(_KEEP)]
    return toks + [m.lower() for m in _CODE_TOKEN.findall(text)]


def kiwi_tokens(text: str):
    return _pick(_kiwi().tokenize(text), text)


def kiwi_tokens_batch(texts):
    return [_pick(res, text) for res, text in zip(_kiwi().tokenize(texts), texts)]


def get_tokenizer(name: str):
    return {"kiwi": kiwi_tokens, "whitespace": whitespace_tokens}[name]


def terms(text: str):
    return _TOKEN.findall(text)


def tokenizer_signature(name: str) -> str:
    try:
        import kiwipiepy
        kv = getattr(kiwipiepy, "__version__", "")
    except Exception:
        kv = ""
    return json.dumps([name, _KEEP, _CODE_TOKEN.pattern, _TOKEN.pattern, kv])
