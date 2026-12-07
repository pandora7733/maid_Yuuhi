# -*- coding: utf-8 -*-
"""안전한 checkpoint 저장·불러오기.

  - 원자적 저장: 임시 파일에 다 쓴 뒤 이름을 바꿉니다. 저장 도중 꺼져도 이전 checkpoint는 멀쩡합니다.
  - 디스크 여유 확인: 공간이 부족하면 저장을 건너뛰고 경고합니다(학습은 계속).
  - CPU로 불러오기: 불러오는 순간 VRAM이 두 배로 치솟는 것을 막습니다.
"""
from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def state_nbytes(*state_dicts) -> int:
    total = 0

    def walk(o):
        nonlocal total
        if isinstance(o, torch.Tensor):
            total += o.numel() * o.element_size()
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)

    for sd in state_dicts:
        walk(sd)
    return total


def disk_free_bytes(path: Path) -> int:
    return shutil.disk_usage(Path(path)).free


def atomic_torch_save(obj, path: Path, expected_bytes: int | None = None) -> bool:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if expected_bytes is not None:
        free = disk_free_bytes(path.parent)
        if free < expected_bytes * 2 + (512 << 20):
            print(f"[경고] 디스크 여유 공간 부족({free / 2**30:.1f}GB). {path.name} 저장을 건너뜁니다.", flush=True)
            return False
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return True


def rng_state() -> dict:
    st = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except RuntimeError:
            pass  # GPU 개수가 달라진 경우


def load_checkpoint(path: Path) -> dict:
    # 직접 만든 파일만 불러오므로 weights_only=False (난수 상태 등 파이썬 객체 포함)
    return torch.load(path, map_location="cpu", weights_only=False)


def prune_milestones(ckpt_dir: Path, keep: int) -> None:
    ms = sorted(Path(ckpt_dir).glob("step_*.pt"))
    for p in ms[:-keep] if keep > 0 else ms:
        p.unlink(missing_ok=True)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """torch.compile로 감싼 모델에서 원래 모델을 꺼냅니다."""
    return getattr(model, "_orig_mod", model)
