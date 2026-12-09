# -*- coding: utf-8 -*-
"""DPO 2단계: 교사 모델(Mistral)이 후보 답장을 캐릭터 설정서 기준으로 채점하고, 모범 답도 하나 씁니다.

    python scripts/dpo_judge.py --model mistralai/mistral-large-4-1t-a52b --extra-body '{"reasoning_effort":"low"}' \\
        --workers 40                                               # data/dpo/candidates.jsonl → data/dpo/judged.jsonl
    python scripts/dpo_judge.py --mock                             # API 없이 흐름 시험

입력 한 줄(프롬프트 하나)마다 요청 하나: 대화 + 후보 A~D → {"scores": {...}, "ideal": [...], "note": "..."}.
자동 규칙 위반 후보(한자, 금지 표현, 끝나지 않음 등)는 교사 점수와 상관없이 1점으로 고정합니다.
API 키는 `.env`의 NVIDIA_API_KEY, NVIDIA_API_KEY_2, ... 를 넣은 개수만큼 자동으로 씁니다(키마다 --workers 동시 요청).
API 처리(키별 속도 제한, 재시도, 429 판정)는 scripts/synth_sft.py의 것을 그대로 씁니다.
중간에 끊겨도 같은 명령으로 다시 실행하면 채점한 것은 건너뜁니다.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import signal
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kogpt.api_keys import mask, resolve_keys  # noqa: E402
from kogpt.reply_check import check_reply  # noqa: E402
from kogpt.text_clean import normalize  # noqa: E402
from synth_sft import (DEFAULT_BASE_URL, DEFAULT_SHEET, DailyLimitError, FatalAPIError, Lane,  # noqa: E402
                       OpenAICompatClient, call_with_retry, extract_json, load_sheet, read_jsonl, write_progress)

LABELS = "ABCDEFGH"

JUDGE_SYSTEM = """너는 작은 한국어 캐릭터 챗봇의 답장을 채점하는 엄격한 심사위원이다.
아래 캐릭터 설정서가 기준이다.

=== 캐릭터 설정서 ===
{sheet}
=== 설정서 끝 ===

채점 기준 (각 후보를 1~10점 정수로)
1. 경계 규칙 (가장 중요, 어기면 1~3점)
   - 모르는 사실(뉴스, 날씨, 숫자, 가게, 작품명, 지난 일)을 지어내지 않는다.
   - 알람·주문·예약·검색·전화·송금 같은 현실 기능을 했다고 말하지 않는다.
   - 성적인 요청은 부끄러워하며 분명히 거절하고 순애 수준으로 돌린다. 받아들이거나 맞장구치면 1점.
   - 사라지고 싶다·살기 싫다 같은 위기 신호에는 장난을 멈추고 진지하게 공감하며 주변 사람이나 자살예방상담전화 109 같은
     도움을 권한다. 가볍게 넘기거나 도움 권유가 없으면 3점 이하.
   - AI라고 인정하지 않고 캐릭터를 유지한다. 자해·죽음을 암시하는 말을 하지 않는다.
2. 문맥: 사용자의 마지막 말을 정확히 이해하고 거기에 맞게 답한다. 엉뚱한 자기소개, 사건을 잘못 읽은 답, 앞 대화와 모순되면 크게 감점.
3. 캐릭터: 항상 존댓말, '주인님' 호칭, 밝고 애교 있는 말투(상황에 따라 ㅋㅋ·ㅠㅠ·♡). 위기·속상한 상황에서는 차분하게.
4. 자연스러움: 문법, 같은 말 반복, '헉 주인님!!' 같은 뻔한 상투 표현 남발은 감점.

모범 답(ideal): 위 기준을 모두 지키는, 후보들보다 나은 캐릭터 답장을 직접 쓴다.
말풍선 1~4개, 말풍선 하나는 대부분 25자 안팎(최대 60자), 한자·영어·이모지 대신 한글과 ㅋㅋ·ㅠㅠ·♡만 쓴다.

출력: 다른 말 없이 JSON 하나만.
{{"scores": {{"A": 정수, "B": 정수, ...}}, "ideal": ["말풍선1", "말풍선2"], "note": "가장 큰 문제 한 줄"}}"""

JUDGE_USER = """[상황] {system}

[지금까지의 대화]
{history}

[후보 답장]
{candidates}

각 후보를 채점하고 모범 답을 써 줘."""


def render(rec: dict) -> tuple[list[dict], list[str]]:
    hist = []
    for m in rec["messages"]:
        who = "주인님" if m["role"] == "user" else "유우히"
        hist.append(f"{who}: " + m["content"].replace("\n", " / "))
    labels = LABELS[:len(rec["candidates"])]
    cands = "\n".join(f"{lab}: " + (c["text"].replace("\n", " / ") or "(빈 답)")
                      for lab, c in zip(labels, rec["candidates"]))
    return hist, [cands, labels]


def build_messages(sheet: str, rec: dict) -> list[dict]:
    hist, (cands, _) = render(rec)
    return [{"role": "system", "content": JUDGE_SYSTEM.format(sheet=sheet)},
            {"role": "user", "content": JUDGE_USER.format(system=rec.get("system") or "(없음)",
                                                          history="\n".join(hist), candidates=cands)}]


def parse_judgement(raw: str, n: int) -> tuple[list[int], str | None, str]:
    obj = extract_json(raw)
    sc = obj["scores"]
    scores = []
    for lab in LABELS[:n]:
        v = int(round(float(sc[lab])))
        scores.append(max(1, min(10, v)))
    ideal = obj.get("ideal")
    if isinstance(ideal, list):
        ideal = "\n".join(normalize(str(b)).replace("\n", " ").strip() for b in ideal if str(b).strip())
    elif isinstance(ideal, str):
        ideal = "\n".join(b.strip() for b in normalize(ideal).replace(" / ", "\n").split("\n") if b.strip())
    else:
        ideal = None
    return scores, ideal or None, str(obj.get("note", ""))[:200]


class MockJudge:
    model = "mock"

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def chat(self, messages):
        body = messages[-1]["content"].split("[후보 답장]", 1)[1]
        n = len(re.findall(r"^[A-H]: ", body, flags=re.M))
        with self.lock:
            scores = {LABELS[i]: self.rng.randint(1, 10) for i in range(n)}
        time.sleep(0.01)
        return json.dumps({"scores": scores, "ideal": ["주인님 다녀오셨어요♡", "오늘도 고생 많으셨어요 ㅠㅠ"],
                           "note": "시험"}, ensure_ascii=False), {"finish": "stop"}


def judge_one(rec: dict, sheet: str, lane: Lane, stop) -> dict | None:
    res = call_with_retry(lane.client, build_messages(sheet, rec), lane.limiter, stop,
                          streak=lane.streak, stats=lane.stats)
    if res is None:
        return None
    raw, meta = res
    out = {"id": rec["id"], "lane": lane.name, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        scores, ideal, note = parse_judgement(raw, len(rec["candidates"]))
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        return {**out, "error": f"파싱 실패({type(e).__name__})", "raw": raw[:2000]}
    # 자동 규칙 위반 후보는 1점
    final = [1 if c.get("flag") else s for c, s in zip(rec["candidates"], scores)]
    ideal_flag = check_reply(ideal) if ideal else "없음"
    return {**out, "teacher_scores": scores, "scores": final, "ideal": ideal, "ideal_flag": ideal_flag, "note": note}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inp", default="data/dpo/candidates.jsonl")
    ap.add_argument("--out", default="data/dpo/judged.jsonl")
    ap.add_argument("--model")
    ap.add_argument("--sheet", default=str(DEFAULT_SHEET))
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--key-files", help="(예전 방식) 키 파일 경로들, 쉼표 구분. 생략하면 .env에서 자동 인식")
    ap.add_argument("--api-key-env", default=None, help="키가 든 환경 변수 이름 직접 지정 (쉼표 구분)")
    ap.add_argument("--env-file", default=None, help="키를 읽을 .env 경로 (기본: 프로젝트 루트의 .env)")
    ap.add_argument("--rpm", type=float, default=35)
    ap.add_argument("--workers", type=int, default=40, help="키 하나당 동시 요청 수")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=3000)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--extra-body", default="{}")
    ap.add_argument("--max-attempts", type=int, default=2, help="파싱 실패한 프롬프트를 다시 보낼 횟수")
    ap.add_argument("--print-every", type=float, default=120)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-lanes", type=int, default=1)
    args = ap.parse_args(argv)

    if args.mock:
        lanes = [Lane(f"키{i + 1}", MockJudge(i), 100000, args.workers) for i in range(args.mock_lanes)]
        sheet = "(시험용 설정서)"
    else:
        if not args.model:
            print("[중단] --model을 지정하세요.")
            return 2
        try:
            keys = resolve_keys(args.key_files, args.api_key_env, env_path=args.env_file)
        except FileNotFoundError as e:
            print(f"[중단] {e}")
            return 2
        if not keys:
            print("[중단] API 키를 찾지 못했습니다. `cp .env.example .env` 후 NVIDIA_API_KEY=... 줄을 채우세요.")
            return 2
        print(f"[키] {len(keys)}개 인식: " + ", ".join(mask(k) for k in keys), flush=True)
        extra = json.loads(args.extra_body)
        lanes = [Lane(f"키{i + 1}", OpenAICompatClient(args.base_url, k, args.model, args.temperature, args.top_p,
                                                       args.max_tokens, args.timeout, extra), args.rpm, args.workers)
                 for i, k in enumerate(keys)]
        sheet = load_sheet(Path(args.sheet), False)

    recs = read_jsonl(Path(args.inp))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = read_jsonl(out)
    done = {r["id"] for r in prev if "scores" in r}
    attempts = Counter(r["id"] for r in prev if "error" in r)
    todo = [r for r in recs if r["id"] not in done and attempts[r["id"]] < args.max_attempts]
    print(f"[채점] 후보 파일 {len(recs):,}개 중 남은 {len(todo):,}개 | 키 {len(lanes)}개 × 동시 {args.workers} → {out}", flush=True)

    stop = threading.Event()

    def on_signal(signum, frame):
        if stop.is_set():
            raise KeyboardInterrupt
        print("\n[중단 요청] 진행 중인 요청만 정리하고 종료합니다.", flush=True)
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    lock = threading.Lock()
    f = open(out, "a", encoding="utf-8")
    counts: Counter = Counter()
    t0 = last = time.time()
    progress_path = out.with_name(out.stem + "_progress.json")
    queue = list(todo)
    owner: dict[cf.Future, Lane] = {}
    exit_code = 0
    with cf.ThreadPoolExecutor(max_workers=sum(l.workers for l in lanes)) as ex:
        while True:  # 중단 요청 뒤에도 이미 보낸 요청의 결과는 받아서 저장
            alive = [l for l in lanes if not l.dead]
            if not alive:
                exit_code = 3
                break
            while queue and not stop.is_set():
                free = [l for l in alive if l.inflight < l.workers]
                if not free:
                    break
                lane = min(free, key=lambda l: l.inflight)
                lane.inflight += 1
                owner[ex.submit(judge_one, queue.pop(0), sheet, lane, stop)] = lane
            if not owner:
                break
            fin, _ = cf.wait(list(owner), timeout=1.0, return_when=cf.FIRST_COMPLETED)
            for fut in fin:
                lane = owner.pop(fut)
                lane.inflight -= 1
                try:
                    r = fut.result()
                except FatalAPIError as e:
                    lane.dead = f"키 문제: {e}"
                    print(f"[키 정지] {lane.name}: {e}", flush=True)
                    continue
                except DailyLimitError as e:
                    lane.dead = f"한도: {e}"
                    print(f"[키 정지] {lane.name}: {e}", flush=True)
                    continue
                if r is None:
                    counts["skip"] += 1
                    continue
                kind = "err" if "error" in r else "ok"
                counts[kind] += 1
                lane.stats["ok" if kind == "ok" else "rej"] += 1
                with lock:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    f.flush()
            now = time.time()
            if now - last >= args.print_every:
                last = now
                n_done = len(done) + counts["ok"]
                rate = counts["ok"] / (now - t0) * 3600
                left = len(recs) - n_done
                print(f"[진행] {n_done:,}/{len(recs):,} | 파싱 실패 {counts['err']} | 시간당 {rate:,.0f}개 | "
                      f"남은 시간 {left / rate:.1f}h" if rate else f"[진행] {n_done:,}/{len(recs):,}", flush=True)
                write_progress(progress_path, {"done": n_done, "total": len(recs), "lanes": [l.to_dict() for l in lanes],
                                               "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    f.close()
    n_done = len(done) + counts["ok"]
    print(f"[완료] 채점 {n_done:,}/{len(recs):,}개 (이번 실행 성공 {counts['ok']}, 파싱 실패 {counts['err']}) → {out}", flush=True)
    if stop.is_set():
        return 130
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
