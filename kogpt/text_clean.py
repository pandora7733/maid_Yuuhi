# -*- coding: utf-8 -*-
"""문서 정규화와 간단한 품질 필터."""
from __future__ import annotations

import re
import unicodedata
import zlib

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MANY_NEWLINES = re.compile(r"\n{3,}")
_SPACES = re.compile(r"[ \t 　]+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n"))
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def hangul_ratio(text: str) -> float:
    """공백을 제외한 글자 중 한글 음절·자모의 비율."""
    n = h = 0
    for ch in text:
        if ch.isspace():
            continue
        n += 1
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3 or 0x3131 <= o <= 0x318E:
            h += 1
    return h / n if n else 0.0


def passes_filter(text: str, min_chars: int, min_hangul_ratio: float) -> bool:
    return len(text) >= min_chars and hangul_ratio(text) >= min_hangul_ratio


def is_val_doc(text: str, val_per_mille: int) -> bool:
    """문서 내용으로 정해지는 train/val 분할. 전처리를 다시 해도 같은 결과가 나옵니다."""
    return zlib.crc32(text.encode("utf-8")) % 1000 < val_per_mille


def doc_hash(text: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")
