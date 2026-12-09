# -*- coding: utf-8 -*-
"""대화 ↔ token 변환. SFT·DPO·실사용(채팅)이 모두 이 파일 하나를 씁니다. 형식은 docs/chat_format.md.

    <|system|>오늘: 금요일 저녁.<|end|><|user|>밥 먹었어?<|end|><|assistant|>주인님!!
    연락 기다렸어요 ㅠㅠ<|end|><|user|>...

  - 턴 사이에는 아무것도 넣지 않습니다(줄바꿈 없음). 말풍선 구분용 줄바꿈은 캐릭터 말 안에만 있습니다.
  - mask=1인 token만 학습 정답으로 씁니다: 캐릭터 말 + 그 뒤의 <|end|>.
    <|end|>까지 배워야 모델이 "여기서 답장을 끝낸다"를 압니다.
    <|assistant|> 자체는 실사용 때 우리가 직접 붙이므로 배우지 않습니다.
"""
from __future__ import annotations

import re
from datetime import datetime

from tokenizers import Tokenizer

from kogpt.tokenizer import ASSISTANT, END, EOT, PAD, SYSTEM, USER, special_id

_SPECIAL_STR = re.compile(r"<\|[A-Za-z_0-9]+\|>")
WEEKDAYS_KO = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]


def sanitize(text: str) -> str:
    """사용자 입력 등에 섞인 특수 token 문자열을 지웁니다. ("<|end|>"를 입력해 대화 형식을 깨는 것 방지)"""
    return _SPECIAL_STR.sub("", text)


def time_of_day(hour: int) -> str:
    """kogpt/sft_seeds.py의 TIMES와 같은 이름으로 시간대를 나눕니다."""
    if 5 <= hour < 7:
        return "이른 아침"
    if 7 <= hour < 9:
        return "아침"
    if 9 <= hour < 12:
        return "오전"
    if 12 <= hour < 13:
        return "점심"
    if 13 <= hour < 18:
        return "오후"
    if 18 <= hour < 21:
        return "저녁"
    if 21 <= hour < 24:
        return "밤"
    return "새벽"


def system_line_now(now: datetime | None = None, user_name: str | None = None) -> str:
    """실사용 때의 system 줄. 학습 데이터(sft_seeds.Seed.system_line)와 같은 모양입니다."""
    now = now or datetime.now()
    parts = []
    if user_name:
        parts.append(f"사용자 이름: {user_name}.")
    parts.append(f"오늘: {WEEKDAYS_KO[now.weekday()]} {time_of_day(now.hour)}.")
    return " ".join(parts)


class ChatTokenizer:
    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.system = special_id(tok, SYSTEM)
        self.user = special_id(tok, USER)
        self.assistant = special_id(tok, ASSISTANT)
        self.end = special_id(tok, END)
        self.eot = special_id(tok, EOT)
        self.pad = special_id(tok, PAD)

    def text(self, s: str) -> list[int]:
        return self.tok.encode(sanitize(s), add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # ------------------------------------------------------------------
    def _head(self, system: str | None) -> list[int]:
        return [self.system] + self.text(system) + [self.end] if system else []

    def _turn(self, role: str, content: str) -> tuple[list[int], list[int]]:
        if role == "user":
            ids = [self.user] + self.text(content) + [self.end]
            return ids, [0] * len(ids)
        if role == "assistant":
            body = self.text(content) + [self.end]
            return [self.assistant] + body, [0] + [1] * len(body)
        raise ValueError(f"알 수 없는 역할: {role}")

    def encode_dialog(self, system: str | None, messages: list[dict],
                      max_len: int) -> tuple[list[int], list[int], int] | None:
        """학습용: (ids, mask, 잘라 낸 턴 수). 너무 길면 오래된 (사용자, 캐릭터) 쌍부터 버리고,
        system 줄과 마지막 쌍은 항상 남깁니다. 그래도 길면 None."""
        head = self._head(system)
        turns = [self._turn(m["role"], m["content"]) for m in messages]
        dropped = 0
        while len(head) + sum(len(t[0]) for t in turns) > max_len and len(turns) > 2:
            turns = turns[2:]
            dropped += 2
        total = len(head) + sum(len(t[0]) for t in turns)
        if total > max_len or not turns or turns[0][0][0] != self.user:
            return None
        ids, mask = list(head), [0] * len(head)
        for t_ids, t_mask in turns:
            ids += t_ids
            mask += t_mask
        return ids, mask, dropped

    def build_prompt(self, system: str | None, messages: list[dict], max_len: int) -> list[int]:
        """실사용·생성용: 마지막에 <|assistant|>를 붙여 '이제 캐릭터가 말할 차례'로 만듭니다.
        max_len(= context - 생성할 길이)을 넘으면 오래된 턴부터 버립니다."""
        head = self._head(system)
        turns = [self._turn(m["role"], m["content"])[0] for m in messages]
        while turns and len(head) + sum(map(len, turns)) + 1 > max_len:
            turns = turns[1:]
        while turns and turns[0][0] != self.user:  # 사용자 말로 시작하게 맞춤
            turns = turns[1:]
        ids = list(head)
        for t in turns:
            ids += t
        return ids + [self.assistant]
