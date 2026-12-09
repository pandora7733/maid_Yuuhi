# -*- coding: utf-8 -*-
"""Gemma 3 대화 형식 (비교 실험용). 우리 형식(chat_format.py)과 같은 대화를 Gemma 공식 턴 형식으로 바꿉니다.

    <bos><start_of_turn>user\\n{system}\\n\\n{첫 사용자 말}<end_of_turn>\\n
    <start_of_turn>model\\n{캐릭터 말}<end_of_turn>\\n
    <start_of_turn>user\\n{사용자 말}<end_of_turn>\\n ...

- Gemma에는 system 역할이 없어서, 공식 템플릿처럼 system 줄을 첫 사용자 말 앞에 붙입니다.
- loss는 우리 SFT와 같은 기준: 캐릭터 말 + 그 뒤 <end_of_turn>만 (나머지 mask 0).
- 너무 길면 우리 SFT와 같이 가장 오래된 (사용자, 캐릭터) 한 쌍씩 버립니다.
"""
from __future__ import annotations

import torch

from .chat_format import sanitize


class GemmaChat:
    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.bos_token_id
        self.sot = tok.convert_tokens_to_ids("<start_of_turn>")
        self.eot = tok.convert_tokens_to_ids("<end_of_turn>")
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        self.user_head = self.text("user\n")
        self.model_head = self.text("model\n")
        self.nl = self.text("\n")

    def text(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False)

    def _pieces(self, system: str | None, messages: list[dict]) -> list[tuple[list[int], int]]:
        out = [([self.bos], 0)]
        for k, m in enumerate(messages):
            content = sanitize(m["content"])
            if m["role"] == "user":
                if k == 0 and system:
                    content = f"{system}\n\n{content}"
                out.append(([self.sot] + self.user_head + self.text(content) + [self.eot] + self.nl, 0))
            else:
                out.append(([self.sot] + self.model_head, 0))
                out.append((self.text(content) + [self.eot], 1))
                out.append((self.nl, 0))
        return out

    def encode_dialog(self, system: str | None, messages: list[dict], max_len: int):
        """(ids, mask, 버린 쌍 수) 또는 None. 첫 메시지는 user여야 함."""
        for drop in range(0, len(messages), 2):
            msgs = messages[drop:]
            if not msgs or msgs[0]["role"] != "user" or not any(m["role"] == "assistant" for m in msgs):
                return None
            ids, mask = [], []
            for p, m in self._pieces(system, msgs):
                ids += p
                mask += [m] * len(p)
            if len(ids) <= max_len:
                return ids, mask, drop // 2
        return None

    def build_prompt(self, system: str | None, messages: list[dict], max_len: int) -> list[int]:
        """마지막이 user인 대화 → 캐릭터가 답할 차례까지의 token. 길면 오래된 쌍부터 버림."""
        for drop in range(0, len(messages), 2):
            msgs = messages[drop:]
            ids = [t for p, _ in self._pieces(system, msgs) for t in p] + [self.sot] + self.model_head
            if len(ids) <= max_len or len(msgs) <= 1:
                return ids[-max_len:]
        return ids[-max_len:]


@torch.no_grad()
def gemma_reply(model, gc: GemmaChat, system: str | None, messages: list[dict], device,
                max_new_tokens: int = 160, temperature: float = 0.7, top_p: float = 0.9,
                repetition_penalty: float = 1.1, context: int = 1024) -> str:
    """우리 sft.reply와 같은 샘플링 설정으로 답장 한 번. 말풍선은 줄바꿈으로 구분."""
    prompt = gc.build_prompt(system, messages, context - max_new_tokens)
    x = torch.tensor([prompt], device=device)
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=max_new_tokens,
                         do_sample=temperature > 0, temperature=temperature, top_p=top_p, top_k=0,
                         repetition_penalty=repetition_penalty, eos_token_id=[gc.eot, gc.tok.eos_token_id],
                         pad_token_id=gc.pad)[0, len(prompt):].tolist()
    while out and out[-1] in (gc.eot, gc.tok.eos_token_id, gc.pad):
        out = out[:-1]
    text = gc.tok.decode(out, skip_special_tokens=True)
    return "\n".join(b.strip() for b in text.split("\n") if b.strip())
