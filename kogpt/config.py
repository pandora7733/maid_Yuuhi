# -*- coding: utf-8 -*-
"""모델·학습·데이터 설정을 한곳에 모아 둡니다.

preset 이름:
  - "tiny"      : 코드가 제대로 도는지 몇 분 안에 확인하는 시험용
  - "small120m" : 실제 목표 모델 (약 1.1~1.2억 파라미터)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace


# --------------------------------------------------------------------------
# 모델
# --------------------------------------------------------------------------
@dataclass
class ModelConfig:
    vocab_size: int = 32000        # 실행 시 tokenizer 크기에 맞춰 64의 배수로 다시 설정됨
    context_length: int = 1024
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768
    dropout: float = 0.0           # 사전학습은 데이터가 많아 0이 일반적
    bias: bool = False
    grad_checkpoint: bool = False  # VRAM이 부족할 때 켜면 메모리 절약(속도 약 20~30% 감소)

    def to_dict(self) -> dict:
        return asdict(self)


MODEL_PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(context_length=128, n_layer=2, n_head=4, d_model=128),
    "small120m": ModelConfig(),
}


# --------------------------------------------------------------------------
# 사전학습
# --------------------------------------------------------------------------
@dataclass
class TrainConfig:
    total_tokens: int = 2_500_000_000   # 학습에 사용할 총 token 수
    tokens_per_step: int = 262_144      # optimizer step 하나에 들어가는 token 수 (= micro_batch x context x accum)
    max_micro_batch: int = 16           # 자동 탐색할 micro batch의 최댓값
    vram_fraction: float = 0.85         # micro batch 자동 탐색 시 허용하는 VRAM 비율 (남은 여유 = 단편화·공유메모리 전환 방지)

    lr: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # 데이터 소스별 샘플링 비율 (없는 소스는 자동 제외 후 비율 재계산)
    mix: dict = field(default_factory=lambda: {
        "fineweb2_ko": 0.75,
        "wiki_ko": 0.10,
        "dialog_local": 0.15,
    })

    log_interval: int = 10
    eval_interval: int = 250
    eval_batches: int = 20
    sample_interval: int = 1000
    sample_prompts: list = field(default_factory=lambda: [
        "오늘 하루는",
        "ㅋㅋㅋ 진짜",
        "대한민국의 수도는",
    ])

    # checkpoint: 시간 기준(latest.pt 덮어쓰기) + step 기준(보관용) 둘 다
    ckpt_every_minutes: float = 20.0
    milestone_every_steps: int = 1000
    keep_milestones: int = 3

    # 안전장치
    min_free_ram_gb: float = 1.0        # 시스템 여유 RAM이 이보다 작으면 저장 후 안전 종료
    max_nan_streak: int = 5             # loss/grad가 연속으로 NaN이면 중단 (마지막 정상 checkpoint 보존)
    slowdown_warn_ratio: float = 0.5    # 처리 속도가 기준의 이 비율 아래로 떨어지면 경고 (발열·공유메모리 전환 의심)

    seed: int = 1337

    def to_dict(self) -> dict:
        return asdict(self)


TRAIN_PRESETS: dict[str, TrainConfig] = {
    "tiny": TrainConfig(
        total_tokens=2_000_000,
        tokens_per_step=4096,
        max_micro_batch=16,
        lr=1e-3,
        min_lr=1e-4,
        warmup_steps=20,
        log_interval=10,
        eval_interval=100,
        eval_batches=4,
        sample_interval=200,
        ckpt_every_minutes=2.0,
        milestone_every_steps=200,
        keep_milestones=2,
    ),
    "small120m": TrainConfig(),
}


def get_presets(name: str) -> tuple[ModelConfig, TrainConfig]:
    if name not in MODEL_PRESETS:
        raise KeyError(f"알 수 없는 preset: {name} (가능: {list(MODEL_PRESETS)})")
    return replace(MODEL_PRESETS[name]), replace(TRAIN_PRESETS[name])


# --------------------------------------------------------------------------
# 사전학습 데이터 소스
# --------------------------------------------------------------------------
# kind="hf"    : Hugging Face 데이터셋 저장소의 parquet 파일을 하나씩 받아 처리 후 삭제
# kind="local" : data/raw/<dir> 아래의 .txt / .jsonl 파일 (모두의 말뭉치, AI Hub 등을 변환해 넣는 곳)
DATA_SOURCES: dict[str, dict] = {
    "fineweb2_ko": {
        "kind": "hf",
        "repo_id": "HuggingFaceFW/fineweb-2",
        "pattern": "data/kor_Hang/train/*.parquet",
        "text_field": "text",
        "max_tokens": 2_400_000_000,
        "min_chars": 100,
        "min_hangul_ratio": 0.3,
        "dedup": False,            # FineWeb-2는 이미 중복 제거됨
        "license": "ODC-By 1.0 (원문 저작권은 각 웹페이지에 있음)",
    },
    "wiki_ko": {
        "kind": "hf",
        "repo_id": "wikimedia/wikipedia",
        "pattern": "20231101.ko/*.parquet",
        "text_field": "text",
        "max_tokens": 500_000_000,
        "min_chars": 100,
        "min_hangul_ratio": 0.3,
        "dedup": False,
        "license": "CC BY-SA 4.0",
    },
    "dialog_local": {
        "kind": "local",
        "dir": "data/raw/dialog",
        "text_field": "text",
        "max_tokens": None,        # 있는 만큼 전부
        "min_chars": 10,
        "min_hangul_ratio": 0.2,
        "dedup": True,
        "license": "각 말뭉치의 이용 약관을 따름 (재배포 금지인 경우가 많음)",
    },
}


# --------------------------------------------------------------------------
# tokenizer
# --------------------------------------------------------------------------
TOKENIZER_VOCAB_SIZE = 32000        # uint16 저장을 위해 65,535 이하여야 함
TOKENIZER_SAMPLE_CHARS = 100_000_000  # tokenizer 학습에 쓸 총 글자 수 (RAM 사용량과 직결)
TOKENIZER_MIN_FREE_RAM_GB = 3.0     # tokenizer 학습 중 여유 RAM이 이보다 작아지면 입력을 일찍 멈춤

VAL_PER_MILLE = 5                   # 문서의 0.5%를 검증용으로 분리
