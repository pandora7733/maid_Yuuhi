# -*- coding: utf-8 -*-
"""학습 전 환경 점검: GPU, RAM, swap, 디스크, WSL 설정, 대략적인 학습 시간 추정.

실행: python scripts/check_env.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GB = 1024 ** 3
OK, WARN, BAD = "  [OK]  ", "  [주의]", "  [문제]"


def is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def windows_info() -> tuple[int | None, Path | None]:
    """Windows 전체 RAM과 .wslconfig 경로."""
    total = profile = None
    try:
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; $env:USERPROFILE"],
            capture_output=True, text=True, timeout=30).stdout.split()
        total = int(out[0])
        win_profile = out[1]
        profile = Path(subprocess.run(["wslpath", "-u", win_profile], capture_output=True, text=True,
                                      timeout=10).stdout.strip())
    except Exception:  # noqa: BLE001
        pass
    return total, (profile / ".wslconfig") if profile else None


def main() -> None:
    problems = 0
    print("=== Python / 라이브러리 ===")
    print(f"{OK} Python {sys.version.split()[0]}")
    try:
        import torch
        print(f"{OK} torch {torch.__version__} (CUDA {torch.version.cuda})")
    except ImportError:
        print(f"{BAD} torch가 없습니다. requirements.txt를 설치하세요.")
        return
    for mod in ("tokenizers", "huggingface_hub", "pyarrow", "psutil", "numpy"):
        try:
            m = __import__(mod)
            print(f"{OK} {mod} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"{BAD} {mod}가 없습니다.")
            problems += 1

    print("\n=== GPU ===")
    tflops = None
    if not torch.cuda.is_available():
        print(f"{BAD} CUDA GPU를 찾지 못했습니다.")
        problems += 1
    else:
        p = torch.cuda.get_device_properties(0)
        print(f"{OK} {p.name}, VRAM {p.total_memory / GB:.1f}GB, compute capability {p.major}.{p.minor}")
        print(f"{OK if torch.cuda.is_bf16_supported() else WARN} bf16 지원: {torch.cuda.is_bf16_supported()}")
        # bf16 행렬곱 처리량 측정 → 학습 시간 추정
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            a @ b
        torch.cuda.synchronize()
        n, t0 = 20, time.time()
        for _ in range(n):
            a @ b
        torch.cuda.synchronize()
        tflops = 2 * 4096 ** 3 * n / (time.time() - t0) / 1e12
        print(f"{OK} bf16 행렬곱 측정치: {tflops:.1f} TFLOPS")
        # 이미 다른 프로그램이 VRAM을 쓰고 있는지
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / GB
        print(f"{OK if used < 1.5 else WARN} 현재 다른 곳에서 쓰는 VRAM: {used:.1f}GB"
              + ("" if used < 1.5 else "  (게임·브라우저 등을 끄면 학습에 더 쓸 수 있음)"))

    print("\n=== 시스템 RAM / swap / 디스크 ===")
    import psutil
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    print(f"{OK if vm.total / GB >= 14 else WARN} RAM 전체 {vm.total / GB:.1f}GB, 사용 가능 {vm.available / GB:.1f}GB")
    print(f"{OK if sw.total / GB >= 8 else WARN} swap {sw.total / GB:.1f}GB"
          + ("" if sw.total / GB >= 8 else "  (8GB 이상 권장: 순간적인 메모리 급증을 버팀)"))
    free_disk = shutil.disk_usage(ROOT).free / GB
    print(f"{OK if free_disk >= 60 else BAD} 디스크 여유 {free_disk:.0f}GB (권장 60GB 이상: token 약 5GB + 원본 임시 파일 + checkpoint)")
    if free_disk < 60:
        problems += 1

    if is_wsl():
        print("\n=== WSL ===")
        host_total, wslconfig = windows_info()
        if host_total:
            print(f"{OK} Windows 전체 RAM {host_total / GB:.0f}GB, WSL에 할당된 RAM {vm.total / GB:.1f}GB")
        if wslconfig:
            if wslconfig.exists():
                txt = wslconfig.read_text(errors="ignore")
                mem = re.search(r"^\s*memory\s*=\s*(\S+)", txt, re.M)
                swp = re.search(r"^\s*swap\s*=\s*(\S+)", txt, re.M)
                print(f"{OK} .wslconfig 있음: memory={mem.group(1) if mem else '(기본값)'}, "
                      f"swap={swp.group(1) if swp else '(기본값)'}")
            else:
                print(f"{WARN} .wslconfig 없음 → WSL은 기본값(Windows RAM의 절반)을 씁니다.")
            if host_total:
                host_gb = host_total / GB
                rec_mem = max(8, int(host_gb - 8))
                print(f"         권장 설정 파일: {wslconfig}")
                print("         ----------------------------")
                print("         [wsl2]")
                print(f"         memory={rec_mem}GB")
                print("         swap=16GB")
                print("         ----------------------------")
                print("         저장 후 Windows PowerShell에서 `wsl --shutdown` 실행, WSL을 다시 열면 적용됩니다.")
        print(f"{WARN} 노트북 체크리스트(코드로 못 막는 것):")
        print("         - 전원 연결 + Windows 전원 모드 '최고 성능'")
        print("         - 덮개 닫을 때 동작: '아무것도 안 함' (제어판 > 전원 옵션)")
        print("         - Windows Update 일시 중지 (학습 기간 동안)")
        print("         - 냉각 거치대 사용 권장")
        print("         - NVIDIA 제어판 > 3D 설정 > 'CUDA - 시스템 메모리 폴백 정책' = '시스템 메모리 폴백 사용 안 함' 권장")
        print("           (VRAM이 넘칠 때 조용히 느려지는 대신 바로 에러가 나서, 자동 batch 조정이 동작함)")

    if tflops:
        print("\n=== 학습 시간 대략 추정 (small120m, 2.5B tokens) ===")
        n_params = 110e6
        flops = 6 * n_params * 2.5e9 + 6 * 12 * 1024 * 768 * 2.5e9  # 행렬곱 + attention 대략
        for eff in (0.35, 0.5):
            hours = flops / (tflops * 1e12 * eff) / 3600
            print(f"         효율 {eff:.0%} 가정: 약 {hours:.0f}시간")
        print("         (실제 속도는 pretrain.py 로그의 tok/s와 ETA를 보세요)")

    print("\n결과:", "문제 없음" if problems == 0 else f"[문제] {problems}개를 먼저 해결하세요.")


if __name__ == "__main__":
    main()
