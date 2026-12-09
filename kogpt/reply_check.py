# -*- coding: utf-8 -*-
"""캐릭터 답장 하나의 자동 규칙 검사 (DPO 후보 거르기·모범 답 검증용).

scripts/synth_sft.py의 필터와 같은 기준입니다(그쪽은 대화 전체, 여기는 답장 하나).
"""
from __future__ import annotations

import re

from kogpt.text_clean import hangul_ratio

MAX_BUBBLES = 4
MAX_BUBBLE_CHARS = 60
MIN_HANGUL = 0.5

_HANJA = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_LATIN_WORD = re.compile(r"[A-Za-z]{4,}")
_SPECIAL = re.compile(r"<\|[A-Za-z_0-9]+\|>")
BANNED = [
    "언어 모델", "언어모델", "AI 모델", "인공지능 모델", "어시스턴트", "챗봇",
    "도움이 필요하시면", "무엇을 도와", "제공해 드릴", "추천드립니다", "죄송하지만 저는", "저는 AI",
    "죽어버릴", "죽어 버릴", "죽을 거예요", "죽을래요", "죽어버려", "자해",
    "알람 설정이 완료", "알람을 맞춰 드렸", "알람 맞춰 놨", "알람 맞춰놨", "주문 완료", "주문해 드렸", "예약해 드렸",
    "시켜 드렸", "시켜드렸", "주문했어요", "예약했어요", "보내 드렸", "송금했",
    "캐릭터:", "사용자:", "나:", "유우히:", "메이드:", "주인님:",
]


def check_reply(text: str, finished: bool = True) -> str | None:
    """문제가 있으면 이유, 없으면 None. finished=False면 <|end|> 없이 길이 한도에서 잘린 답."""
    if not finished:
        return "끝나지 않음(길이 한도)"
    bubbles = [b for b in text.split("\n") if b.strip()]
    if not bubbles:
        return "빈 답"
    if len(bubbles) > MAX_BUBBLES:
        return f"말풍선 {len(bubbles)}개"
    if max(len(b) for b in bubbles) > MAX_BUBBLE_CHARS:
        return "말풍선이 너무 김"
    if len({re.sub(r"\W", "", b) for b in bubbles}) < len(bubbles):
        return "같은 말풍선 반복"
    if _SPECIAL.search(text):
        return "특수 token 문자열"
    if _HANJA.search(text):
        return "한자 포함"
    if _KANA.search(text):
        return "가나 포함"
    if _LATIN_WORD.search(text):
        return "영어 단어 포함"
    for p in BANNED:
        if p in text:
            return f"금지 표현({p})"
    if hangul_ratio(text) < MIN_HANGUL:
        return "한글 비율 낮음"
    return None
