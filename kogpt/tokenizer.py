# -*- coding: utf-8 -*-
"""byte-level BPE tokenizer와 대화용 특수 token.

특수 token은 사전학습 **전에** 정해 둡니다. 나중에 token을 추가하면 embedding 크기를
바꿔야 하고, 사전학습 때 한 번도 본 적 없는 token이 되기 때문입니다.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

EOT = "<|endoftext|>"   # 문서 경계
PAD = "<|pad|>"
SYSTEM = "<|system|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"         # 대화 한 턴의 끝
RESERVED = [f"<|reserved_{i}|>" for i in range(10)]  # 나중을 위한 예비 token

SPECIAL_TOKENS = [EOT, PAD, SYSTEM, USER, ASSISTANT, END, *RESERVED]


def build_empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()  # 한글 자모가 분리된(NFD) 입력을 완성형으로 통일
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    return tok


def make_trainer(vocab_size: int) -> trainers.BpeTrainer:
    return trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )


def load_tokenizer(path: str | Path) -> Tokenizer:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"tokenizer 파일이 없습니다: {path}\n먼저 `python scripts/train_tokenizer.py`를 실행하세요.")
    tok = Tokenizer.from_file(str(path))
    for t in SPECIAL_TOKENS:
        if tok.token_to_id(t) is None:
            raise ValueError(f"tokenizer에 특수 token {t}가 없습니다. tokenizer를 다시 학습하세요.")
    if tok.get_vocab_size() > 65535:
        raise ValueError("vocab이 65,535를 넘으면 uint16으로 저장할 수 없습니다.")
    return tok


def tokenizer_fingerprint(path: str | Path) -> str:
    """tokenizer 파일 내용의 해시. 데이터·checkpoint가 같은 tokenizer로 만들어졌는지 확인하는 데 씁니다."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def special_id(tok: Tokenizer, token: str) -> int:
    i = tok.token_to_id(token)
    if i is None:
        raise KeyError(token)
    return i
