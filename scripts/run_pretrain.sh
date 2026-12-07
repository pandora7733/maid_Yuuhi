#!/usr/bin/env bash
# 사전학습 실행 래퍼
#   - 학습 중 Windows가 절전 모드로 들어가지 않게 막습니다 (덮개를 닫는 경우는 전원 설정에서 따로 막아야 함).
#   - 예상치 못하게 죽으면(예: 일시적 오류) 자동으로 이어서 다시 시작합니다. 최대 MAX_RESTARTS번.
#   - 정상 완료, Ctrl+C, RAM 부족, NaN으로 멈춘 경우에는 재시작하지 않습니다.
#   - 모든 출력은 화면과 runs/<이름>/train.log에 함께 남습니다.
#
# 사용법: bash scripts/run_pretrain.sh [pretrain.py 인자...]
#   예) bash scripts/run_pretrain.sh --preset small120m --out runs/pretrain --compile
set -u
cd "$(dirname "$0")/.."

OUT="runs/pretrain"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  [[ "${args[$i]}" == "--out" ]] && OUT="${args[$((i + 1))]}"
done
mkdir -p "$OUT"
LOG="$OUT/train.log"
MAX_RESTARTS=${MAX_RESTARTS:-5}
PY=${PYTHON:-python}
if ! "$PY" -c "import torch, numpy, tokenizers" 2>/dev/null; then
  echo "[run] '$PY'에서 torch/numpy/tokenizers를 찾지 못했습니다. 먼저 'conda activate ko-gpt-maid'를 실행하세요."
  exit 1
fi

# ---- Windows 절전 방지 (WSL에서만) ----
AWAKE_FLAG="$(pwd)/$OUT/.keep_awake"
if command -v powershell.exe >/dev/null 2>&1 && command -v wslpath >/dev/null 2>&1; then
  touch "$AWAKE_FLAG"
  WIN_FLAG="$(wslpath -w "$AWAKE_FLAG")"
  # setsid: 터미널의 Ctrl+C가 이 프로세스로 가지 않게 분리 (플래그 파일이 지워지면 스스로 종료)
  setsid powershell.exe -NoProfile -WindowStyle Hidden -Command "
    \$sig = '[DllImport(\"kernel32.dll\")] public static extern uint SetThreadExecutionState(uint esFlags);';
    \$k = Add-Type -MemberDefinition \$sig -Name 'Pwr' -Namespace 'KoGpt' -PassThru;
    while (Test-Path -LiteralPath '$WIN_FLAG') { [void]\$k::SetThreadExecutionState([uint32]'0x80000001'); Start-Sleep -Seconds 30 };
    [void]\$k::SetThreadExecutionState([uint32]'0x80000000')" >/dev/null 2>&1 &
  echo "[run] Windows 절전 방지 켜짐 (학습이 끝나면 자동 해제)" | tee -a "$LOG"
fi
cleanup() { rm -f "$AWAKE_FLAG"; }
trap cleanup EXIT
# Ctrl+C: python이 저장을 마칠 때까지 기다린 뒤 정리하고 종료
trap 'cleanup; echo "[run] 사용자 중단" | tee -a "$LOG"; exit 130' INT TERM

restarts=0
while true; do
  echo "[run] $(date '+%F %T') 학습 시작 (재시작 ${restarts}/${MAX_RESTARTS})" | tee -a "$LOG"
  # tee는 Ctrl+C를 무시해야 함: tee가 먼저 죽으면 python이 저장 메시지를 출력하다 BrokenPipe로 죽음
  PYTHONUNBUFFERED=1 "$PY" scripts/pretrain.py "$@" 2>&1 | (trap '' INT; tee -a "$LOG")
  code=${PIPESTATUS[0]}
  case $code in
    0)   echo "[run] 정상 종료" | tee -a "$LOG"; break ;;
    3)   echo "[run] RAM 부족으로 종료. 원인을 해결한 뒤 같은 명령으로 다시 실행하세요." | tee -a "$LOG"; break ;;
    4)   echo "[run] NaN으로 종료. lr을 낮추는 등 조치가 필요합니다." | tee -a "$LOG"; break ;;
    130) echo "[run] 사용자 중단" | tee -a "$LOG"; break ;;
  esac
  if dmesg 2>/dev/null | tail -n 50 | grep -qi "out of memory\|oom-kill"; then
    echo "[run] 커널 OOM killer가 프로세스를 종료한 흔적이 있습니다 (시스템 RAM 부족)." | tee -a "$LOG"
  fi
  restarts=$((restarts + 1))
  if ((restarts > MAX_RESTARTS)); then
    echo "[run] 재시작 횟수 초과(종료 코드 $code). 로그를 확인하세요: $LOG" | tee -a "$LOG"
    exit "$code"
  fi
  echo "[run] 종료 코드 $code, 60초 후 latest.pt에서 이어서 다시 시작합니다." | tee -a "$LOG"
  sleep 60
done
