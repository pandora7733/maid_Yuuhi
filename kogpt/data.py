# -*- coding: utf-8 -*-
"""사전학습 데이터: 원본 읽기, token 바이너리 저장, 학습용 샘플링.

RAM을 아끼는 원칙
  1. 원본은 파일 하나(unit)씩 받아 일정 크기 batch로 읽고, 처리 후 지웁니다.
  2. token은 uint16 바이너리 파일에 이어 쓰고(token 1개 = 2 byte),
     학습할 때는 np.memmap으로 필요한 구간만 읽습니다. 데이터가 커져도 RAM 사용량이 거의 그대로입니다.
  3. 전처리는 unit 단위로 커밋합니다. 중간에 죽으면 다음 실행 때 마지막 커밋 지점까지 잘라 내고 이어 갑니다.
"""
from __future__ import annotations

import fnmatch
import json
import os
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
TOKEN_DTYPE = np.uint16


# --------------------------------------------------------------------------
# 원본 문서 읽기
# --------------------------------------------------------------------------
def _retry(fn, what: str, tries: int = 6, base_sleep: float = 5.0):
    """네트워크 오류 등 일시적인 실패를 지수 백오프로 재시도합니다."""
    for i in range(tries):
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = base_sleep * (2 ** i)
            print(f"[재시도] {what} 실패 ({type(e).__name__}: {e}). {wait:.0f}초 후 다시 시도합니다.", flush=True)
            time.sleep(wait)


def list_units(src: dict) -> list[str]:
    """소스를 구성하는 처리 단위(파일) 목록."""
    if src["kind"] == "hf":
        from huggingface_hub import list_repo_files
        files = _retry(lambda: list_repo_files(src["repo_id"], repo_type="dataset"), "파일 목록 조회")
        units = sorted(f for f in files if fnmatch.fnmatch(f, src["pattern"]))
        if not units:
            raise RuntimeError(f"{src['repo_id']}에서 {src['pattern']}에 맞는 파일이 없습니다.")
        return units
    if src["kind"] == "local":
        d = ROOT / src["dir"]
        if not d.exists():
            return []
        return sorted(str(p.relative_to(d)) for p in d.rglob("*")
                      if p.is_file() and p.suffix in (".txt", ".jsonl"))
    raise ValueError(src["kind"])


def _hf_local_path(src: dict, unit: str, cache_dir: Path) -> Path:
    return cache_dir / src["repo_id"].replace("/", "__") / unit


def fetch_unit(src: dict, unit: str, cache_dir: Path) -> Path:
    """unit 파일의 로컬 경로를 돌려줍니다. HF 소스면 필요할 때 내려받습니다."""
    if src["kind"] == "local":
        return ROOT / src["dir"] / unit
    from huggingface_hub import hf_hub_download
    local_dir = cache_dir / src["repo_id"].replace("/", "__")
    target = local_dir / unit
    if target.exists():
        return target
    path = _retry(lambda: hf_hub_download(src["repo_id"], unit, repo_type="dataset", local_dir=str(local_dir)),
                  f"다운로드 {unit}")
    return Path(path)


def release_unit(src: dict, unit: str, cache_dir: Path) -> None:
    """처리가 끝난 HF 파일을 지워 디스크를 아낍니다. 로컬 원본은 지우지 않습니다."""
    if src["kind"] != "hf":
        return
    p = _hf_local_path(src, unit, cache_dir)
    if p.exists():
        p.unlink()


def iter_unit_docs(src: dict, path: Path, batch_rows: int = 1000) -> Iterator[str]:
    """unit 파일 하나에서 문서를 하나씩 꺼냅니다. 파일 전체를 RAM에 올리지 않습니다."""
    field = src.get("text_field", "text")
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        # row group 단위로 읽고 바로 버립니다.
        # iter_batches는 읽은 버퍼를 놓지 않아 10만 문서당 약 0.16GB씩 메모리가 늘어나는 것을 확인함(2026-12-07).
        pf = pq.ParquetFile(path, pre_buffer=False)
        for i in range(pf.num_row_groups):
            for t in pf.read_row_group(i, columns=[field]).column(0).to_pylist():
                if t:
                    yield t
    elif path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                t = json.loads(line).get(field)
                if t:
                    yield t
    elif path.suffix == ".txt":
        # 빈 줄(한 줄 이상)로 구분된 덩어리를 문서 하나로 봅니다.
        buf: list[str] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    buf.append(line.rstrip("\n"))
                elif buf:
                    yield "\n".join(buf)
                    buf = []
        if buf:
            yield "\n".join(buf)
    else:
        raise ValueError(f"지원하지 않는 파일 형식: {path}")


# --------------------------------------------------------------------------
# token 바이너리 저장
# --------------------------------------------------------------------------
class TokenBinWriter:
    """uint16 token을 파일 끝에 이어 쓰는 writer. 커밋되지 않은 꼬리는 열 때 잘라 냅니다."""

    def __init__(self, path: Path, committed_tokens: int):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self.f = open(self.path, "r+b")
        self.f.truncate(committed_tokens * np.dtype(TOKEN_DTYPE).itemsize)
        self.f.seek(0, os.SEEK_END)
        self.n_tokens = committed_tokens

    def write(self, ids: np.ndarray) -> None:
        self.f.write(np.ascontiguousarray(ids, dtype=TOKEN_DTYPE).tobytes())
        self.n_tokens += len(ids)

    def flush(self) -> None:
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self) -> None:
        self.f.close()


def atomic_write_json(path: Path, obj: dict) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default: dict) -> dict:
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return dict(default)


# --------------------------------------------------------------------------
# 학습용 샘플링
# --------------------------------------------------------------------------
class MixtureSampler:
    """여러 소스의 token 파일에서 무작위 구간을 뽑아 batch를 만듭니다.

    batch 내용은 (seed, step, micro_idx)만으로 결정됩니다.
    그래서 학습을 중단했다가 이어도 같은 step에서 같은 데이터를 봅니다.
    """

    def __init__(self, token_dir: Path, mix: dict[str, float], context_length: int, split: str,
                 seed: int, tokenizer_fp: str | None = None, verbose: bool = True):
        self.ctx = context_length
        self.seed = seed
        self.split_code = 0 if split == "train" else 1
        self.arrays: dict[str, np.memmap] = {}
        weights: dict[str, float] = {}
        for name, w in mix.items():
            if w <= 0:
                continue
            d = Path(token_dir) / name
            state = read_json(d / "state.json", {})
            path = d / f"{split}.bin"
            if not path.exists() or path.stat().st_size // 2 < context_length + 1:
                if verbose:
                    print(f"[데이터] {name}/{split}.bin 이 없거나 너무 작아 제외합니다.")
                continue
            if tokenizer_fp and state.get("tokenizer_fp") not in (None, tokenizer_fp):
                raise RuntimeError(
                    f"{name} 데이터는 다른 tokenizer로 만들어졌습니다. "
                    f"data/tokens/{name} 를 지우고 prepare_data.py를 다시 실행하세요.")
            committed = state.get(f"{split}_tokens")
            arr = np.memmap(path, dtype=TOKEN_DTYPE, mode="r")
            if committed is not None and committed < len(arr):
                arr = arr[:committed]  # 커밋되지 않은 꼬리는 쓰지 않음
            self.arrays[name] = arr
            weights[name] = w
        if not self.arrays:
            raise RuntimeError(f"사용할 수 있는 {split} 데이터가 없습니다. prepare_data.py를 먼저 실행하세요.")
        total = sum(weights.values())
        self.names = list(self.arrays)
        self.probs = np.array([weights[n] / total for n in self.names])
        if verbose:
            for n, p in zip(self.names, self.probs):
                print(f"[데이터] {split}: {n:14s} {len(self.arrays[n]):>14,} tokens  비율 {p:.1%}")

    def sizes(self) -> dict[str, int]:
        return {n: len(a) for n, a in self.arrays.items()}

    def _rng(self, step: int, micro: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self.split_code, step, micro])

    def _take(self, arr: np.ndarray, starts: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = np.stack([np.asarray(arr[s:s + self.ctx + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(chunk)
        return t[:, :-1], t[:, 1:]

    def get_batch(self, step: int, micro: int, batch_size: int, source: str | None = None):
        rng = self._rng(step, micro)
        if source is None:
            picks = rng.choice(len(self.names), size=batch_size, p=self.probs)
        else:
            picks = np.full(batch_size, self.names.index(source))
        xs, ys = [], []
        for i in range(batch_size):
            arr = self.arrays[self.names[picks[i]]]
            s = rng.integers(0, len(arr) - self.ctx - 1)
            x, y = self._take(arr, np.array([s]))
            xs.append(x)
            ys.append(y)
        return torch.cat(xs), torch.cat(ys)


def to_device(x: torch.Tensor, y: torch.Tensor, device: torch.device):
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)
