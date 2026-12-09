# -*- coding: utf-8 -*-
"""SFT 대화 합성 진행 상황을 실시간으로 보여 줍니다. (합성 스크립트와 별개로, 다른 터미널에서 실행)

    python scripts/synth_status.py data/sft/synth              # 한 번 출력
    python scripts/synth_status.py data/sft/synth --watch 10   # 10초마다 화면 갱신 (끝내려면 Ctrl+C)

읽기만 하므로 생성 중에 언제 켜고 꺼도 됩니다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def bar(frac: float, width: int = 30) -> str:
    frac = max(0.0, min(1.0, frac))
    n = int(frac * width)
    return "█" * n + "░" * (width - n)


def fmt_h(hours: float | None) -> str:
    if hours is None:
        return "?"
    m = int(round(hours * 60))
    return f"{m // 60}시간 {m % 60}분" if m >= 60 else f"{m}분"


def render(d: Path, window_min: int) -> str:
    prog = {}
    if (d / "progress.json").exists():
        try:
            prog = json.loads((d / "progress.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prog = {}
    ok = read_jsonl(d / "dialogs.jsonl")
    rej = read_jsonl(d / "rejected.jsonl")
    target = prog.get("target") or len(ok) or 1
    now = time.time()

    def epoch(r):
        try:
            return datetime.strptime(r["ts"], "%Y-%m-%d %H:%M:%S").timestamp()
        except (KeyError, ValueError):
            return 0

    recent_ok = [r for r in ok if now - epoch(r) <= window_min * 60]
    recent_rej = [r for r in rej if now - epoch(r) <= window_min * 60]
    # 시작한 지 window보다 짧으면 실제 경과 시간으로 나눔 (처음 몇 분에 속도가 낮게 나오지 않게)
    span_min = window_min
    if prog.get("started_epoch"):
        span_min = max(0.5, min(window_min, (now - prog["started_epoch"]) / 60))
    rate = len(recent_ok) / span_min * 60  # 시간당
    left = max(0, target - len(ok))
    eta = left / rate if rate > 0 else None
    tot = len(recent_ok) + len(recent_rej)
    acc = len(recent_ok) / tot if tot else None

    status = prog.get("status", "알 수 없음")
    age = now - prog.get("updated_epoch", 0)
    if status == "running" and age > 30:
        status = f"응답 없음 ({int(age)}초 동안 갱신 안 됨 → 프로세스가 죽었을 수 있음)"
    status_ko = {"running": "생성 중", "done": "완료", "stopped": "중단됨"}.get(status, status)

    lines = []
    lines.append(f"SFT 대화 합성 현황  [{time.strftime('%H:%M:%S')}]  {d}")
    lines.append(f"상태: {status_ko}   모델: {prog.get('model', '?')}   시작: {prog.get('started', '?')}")
    lines.append("")
    lines.append(f"생성 완료  {len(ok):>6,} / {target:,}   {bar(len(ok) / target)} {len(ok) / target:.1%}")
    lines.append(f"최근 {span_min:.0f}분: 성공 {len(recent_ok)}개, 거절 {len(recent_rej)}개"
                 + (f" (통과율 {acc:.0%})" if acc is not None else "")
                 + f"  →  시간당 약 {rate:,.0f}개")
    lines.append(f"남은 개수 {left:,}개  예상 남은 시간 {fmt_h(eta)}"
                 + (f"  (완료 예상 {time.strftime('%m-%d %H:%M', time.localtime(now + eta * 3600))})" if eta else ""))
    lanes = prog.get("lanes", [])
    if lanes:
        lines.append("")
        lines.append("키별      진행 중  성공   거절   429   오류  상태")
        for l in lanes:
            state = "정지: " + l["dead"][:40] if l.get("dead") else "정상"
            lines.append(f"{l['name']:<8} {l['inflight']:>5}/{l['workers']:<3} {l['ok']:>5} {l['rej']:>6} "
                         f"{l['n429']:>5} {l['errors']:>5}  {state}")
        lines.append("(성공·거절·429는 이번 실행 기준)")
    if ok:
        cats = Counter(r["seed"]["category"] for r in ok)
        lines.append("")
        lines.append("분류별: " + ", ".join(f"{k} {v}" for k, v in cats.most_common()))
    if rej:
        reasons = Counter(r["reason"].split("(")[0] for r in rej)
        lines.append("거절 이유: " + ", ".join(f"{k} {v}" for k, v in reasons.most_common(6)))
    if ok:
        last = ok[-1]
        first_user = last["messages"][0]["content"].split("\n")[0][:30]
        first_bot = last["messages"][1]["content"].split("\n")[0][:30]
        lines.append("")
        lines.append(f"최근 생성 [{last['id']}] {last['seed']['situation'][:30]}…")
        lines.append(f"  나    : {first_user}")
        lines.append(f"  유우히: {first_bot}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", default="data/sft/synth")
    ap.add_argument("--watch", type=float, default=0, help="N초마다 화면 갱신 (0이면 한 번만)")
    ap.add_argument("--window", type=int, default=10, help="속도 계산에 쓸 최근 구간(분)")
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.exists():
        print(f"{d} 폴더가 없습니다. 합성을 먼저 시작하세요.")
        return 1
    if not args.watch:
        print(render(d, args.window))
        return 0
    try:
        while True:
            text = render(d, args.window)
            sys.stdout.write("\033[2J\033[H" + text + f"\n\n({args.watch:g}초마다 갱신, 끝내려면 Ctrl+C. 생성은 계속됩니다)\n")
            sys.stdout.flush()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print()
        return 0


if __name__ == "__main__":
    sys.exit(main())
