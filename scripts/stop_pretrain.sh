#!/usr/bin/env bash
# 사전학습을 안전하게 멈춥니다: 진행 중인 step을 마치고 latest.pt를 저장한 뒤 종료합니다.
# (pretrain.py가 SIGTERM을 받으면 Ctrl+C 한 번과 똑같이 '저장 후 종료'로 처리합니다.)
#
# 사용:
#   bash scripts/stop_pretrain.sh            # 지금 멈춤
#   bash scripts/stop_pretrain.sh 22:50      # 오늘 22:50에 멈춤 (이미 지났으면 내일 22:50)
#
# 다시 이어서 학습하려면 처음 실행한 명령을 그대로 다시 실행하면 됩니다(latest.pt에서 자동 재개).
set -u
PAT="scripts/pretrain.py --preset"

if [ $# -ge 1 ]; then
  target=$(date -d "$1" +%s) || { echo "[오류] 시각 형식: HH:MM"; exit 1; }
  if [ "$target" -le "$(date +%s)" ]; then
    target=$(date -d "tomorrow $1" +%s)
  fi
  echo "[예약] $(date -d "@$target" '+%m-%d %H:%M')에 사전학습을 멈춥니다. (예약 취소: 이 프로세스를 종료)"
  while [ "$(date +%s)" -lt "$target" ]; do sleep 5; done
fi

pid=$(pgrep -o -f "$PAT")
if [ -z "$pid" ]; then
  echo "[중단] 실행 중인 사전학습이 없습니다."
  exit 1
fi
echo "[중단 요청] $(date '+%H:%M:%S') pid $pid → 현재 step을 마치고 checkpoint를 저장한 뒤 종료합니다."
kill -TERM "$pid"
while kill -0 "$pid" 2>/dev/null; do sleep 2; done
echo "[종료] $(date '+%H:%M:%S') 사전학습 프로세스가 끝났습니다."
