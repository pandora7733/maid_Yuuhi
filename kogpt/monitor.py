# -*- coding: utf-8 -*-
"""RAM·VRAM·온도 모니터링과 안전 종료 신호 처리."""
from __future__ import annotations

import signal

import psutil
import torch

GB = 1024 ** 3


def ram_status() -> dict:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    proc = psutil.Process()
    return {
        "ram_avail_gb": round(vm.available / GB, 2),
        "ram_total_gb": round(vm.total / GB, 2),
        "swap_used_gb": round(sw.used / GB, 2),
        "proc_rss_gb": round(proc.memory_info().rss / GB, 2),
    }


def vram_status(device: torch.device) -> dict:
    if device.type != "cuda":
        return {}
    return {
        "vram_peak_gb": round(torch.cuda.max_memory_allocated(device) / GB, 2),
        "vram_reserved_gb": round(torch.cuda.memory_reserved(device) / GB, 2),
        "vram_total_gb": round(torch.cuda.get_device_properties(device).total_memory / GB, 2),
    }


def gpu_temp(device: torch.device) -> int | None:
    if device.type != "cuda":
        return None
    return gpu_stats(device).get("gpu_temp")


def gpu_stats(device: torch.device) -> dict:
    """GPU 온도(°C)·전력(W)·사용률(%). torch로 못 읽으면(WSL에서 흔함) nvidia-smi로 읽습니다."""
    if device.type != "cuda":
        return {}
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--id={device.index or 0}",
             "--query-gpu=temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip().split(",")
        return {"gpu_temp": round(float(out[0])), "gpu_power_w": round(float(out[1])),
                "gpu_util": round(float(out[2]))}
    except Exception:  # noqa: BLE001
        return {}


class GracefulKiller:
    """Ctrl+C(SIGINT)나 SIGTERM을 받으면 바로 죽지 않고 '저장 후 종료' 플래그를 세웁니다.
    두 번째 Ctrl+C는 즉시 종료합니다."""

    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame):
        if self.requested and signum == signal.SIGINT:
            raise KeyboardInterrupt
        self.requested = True
        print("\n[중단 요청] 현재 step을 마치고 checkpoint를 저장한 뒤 종료합니다. "
              "(즉시 종료하려면 Ctrl+C를 한 번 더)", flush=True)
