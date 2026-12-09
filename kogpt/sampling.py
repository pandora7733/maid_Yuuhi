# -*- coding: utf-8 -*-
"""같은 프롬프트에 답장 여러 개를 한 번에 뽑기 (DPO 후보 생성용).

GPT.generate는 batch 1 기준이라, 여기서는 프롬프트를 k번 복사해 한 batch로 돌립니다.
복사본은 길이가 같아 padding이 필요 없고(위치 embedding이 어긋나지 않음), 각 줄이 끝(<|end|>)에
도달하면 그 줄만 멈춘 것으로 표시합니다.
"""
from __future__ import annotations

import torch

from kogpt.model import GPT


@torch.no_grad()
def sample_k(model: GPT, prompt: list[int], k: int, max_new_tokens: int, stop_ids: set[int],
             temperature: float = 1.0, top_p: float = 0.95, repetition_penalty: float = 1.1,
             valid_vocab: int | None = None, device: torch.device | str = "cpu") -> list[tuple[list[int], bool]]:
    """k개의 (생성 token, 끝까지 갔는지). 끝 token(stop_ids)은 결과에서 뺍니다."""
    model.eval()
    ctx = model.cfg.context_length
    idx = torch.tensor([prompt] * k, device=device)
    done = torch.zeros(k, dtype=torch.bool, device=device)
    ended = torch.zeros(k, dtype=torch.bool, device=device)
    out: list[list[int]] = [[] for _ in range(k)]
    stop = torch.tensor(sorted(stop_ids), device=device)
    for _ in range(max_new_tokens):
        cond = idx[:, -ctx:]
        logits = model(cond)[0][:, -1, :].float()
        if valid_vocab is not None and valid_vocab < logits.size(-1):
            logits[:, valid_vocab:] = float("-inf")
        if repetition_penalty != 1.0:
            seen = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, cond, True)
            pen = torch.where(logits > 0, logits / repetition_penalty, logits * repetition_penalty)
            logits = torch.where(seen, pen, logits)
        if temperature <= 0:
            nxt = logits.argmax(dim=-1)
        else:
            logits = logits / temperature
            if top_p is not None and top_p < 1.0:
                sl, si = torch.sort(logits, descending=True)
                probs = torch.softmax(sl, dim=-1)
                remove = probs.cumsum(dim=-1) - probs > top_p
                sl[remove] = float("-inf")
                logits = torch.full_like(logits, float("-inf")).scatter(1, si, sl)
            nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1).squeeze(1)
        is_stop = torch.isin(nxt, stop)
        for r in range(k):
            if not done[r]:
                if is_stop[r]:
                    ended[r] = True
                else:
                    out[r].append(int(nxt[r]))
        done |= is_stop
        if bool(done.all()):
            break
        idx = torch.cat([idx, nxt.unsqueeze(1)], dim=1)
    return [(out[r], bool(ended[r])) for r in range(k)]
