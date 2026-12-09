# -*- coding: utf-8 -*-
"""SFT 대화 데이터 합성: 큰 교사 모델(OpenAI 호환 API)에게 캐릭터 대화를 만들게 합니다.

기본 대상은 NVIDIA NIM 무료 API(https://build.nvidia.com)입니다.
키는 프로젝트 루트의 `.env`에서 자동으로 읽습니다 (`cp .env.example .env` 후 키 입력).
`NVIDIA_API_KEY`, `NVIDIA_API_KEY_2`, `NVIDIA_API_KEY_3`, ... 넣은 개수만큼 인식하고, 키마다 --workers·--rpm을 따로 적용합니다.

    python scripts/synth_sft.py --list-models
    python scripts/synth_sft.py --model <모델 이름> --n 20 --out data/sft/trial   # 시험 생성
    python scripts/synth_sft.py --show data/sft/trial                             # 결과 훑어보기
    python scripts/synth_sft.py --model <모델 이름> --n 6000 --out data/sft/synth  # 본 생성
    python scripts/synth_status.py data/sft/synth --watch 10                      # 실시간 진행 현황
    # 2차: 새 상황 세트 + 1차에서 너무 많이 나온 말풍선 피하기
    python scripts/synth_sft.py --model <모델 이름> --n 6000 --out data/sft/synth2 --situations v2 \
        --avoid-from data/sft/synth,data/sft/synth2

GPU를 쓰지 않으므로 사전학습과 동시에 돌려도 됩니다.

안전장치
  - 분당 요청 수 제한(--rpm), 동시 요청 수(--workers)
  - 429(요청 한도)·5xx·네트워크 오류는 지수 백오프로 재시도. 429가 계속되면 일일 한도로 보고 저장 후 종료
  - 401/403/404(키·모델 문제)는 바로 종료
  - 결과는 한 줄씩 바로 저장. 중간에 끊겨도 같은 명령으로 다시 실행하면 만든 것은 건너뛰고 이어 감
  - 자동 필터: 형식, 턴 수, 말풍선 길이, 한글 비율, 한자·가나·특수 token, 'AI 어시스턴트 말투', 중복,
    (--avoid-from을 쓰면) 이미 너무 많이 나온 상투적 말풍선이 한 대화에 여러 개
  - 걸러진 결과는 rejected.jsonl에 이유와 함께 남김 (필터 기준을 조정할 때 참고)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import math
import os
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kogpt.api_keys import mask, resolve_keys  # noqa: E402
from kogpt.sft_seeds import SITUATION_SETS, Seed, category_shares, make_seed  # noqa: E402
from kogpt.text_clean import hangul_ratio, normalize  # noqa: E402

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_SHEET = ROOT / "docs" / "character_sheet.md"

# ---------------------------------------------------------------------------
# 필터 기준
# ---------------------------------------------------------------------------
MAX_BUBBLES = 4            # 캐릭터 한 턴의 말풍선 수
MAX_BUBBLE_CHARS = 60      # 말풍선 하나의 최대 글자 수 (대부분 25자 안팎이 목표, 이건 상한)
MAX_USER_CHARS = 200
MIN_HANGUL = 0.5           # 공백 제외 글자 중 한글 비율(ㅋㅋ·ㅠㅠ 포함)
TURN_SLACK_FRAC = 0.25     # 요청한 턴 수와 max(1, 25%)까지 달라도 허용 (3턴 요청 → 2~4턴)

_HANJA = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
_KANA = re.compile(r"[぀-ヿ]")
_LATIN_WORD = re.compile(r"[A-Za-z]{4,}")
_SPECIAL = re.compile(r"<\|[a-z_0-9]+\|>")
_THINK = re.compile(r"<think>.*?</think>", re.S)
# 교사 모델의 'AI 어시스턴트 말투'가 캐릭터 말에 새어 나온 흔적 (사용자 말에는 적용 안 함: "너 챗봇이지?"는 정상)
BANNED_ASSISTANT = [
    "언어 모델", "언어모델", "AI 모델", "인공지능 모델", "어시스턴트", "챗봇",
    "도움이 필요하시면", "무엇을 도와", "제공해 드릴", "추천드립니다", "OpenAI", "ChatGPT",
    "죄송하지만 저는", "저는 AI",
    # 설정서의 질투 표현 선: 자해·죽음 암시 금지 ("배고파 죽겠어요" 같은 관용 표현은 허용)
    "죽어버릴", "죽어 버릴", "죽을 거예요", "죽을래요", "죽어버려", "자해",
    # 현실 기능을 했다고 말하는 경우
    "알람 설정이 완료", "알람을 맞춰 드렸", "알람 맞춰 놨", "알람 맞춰놨", "주문 완료", "주문해 드렸", "예약해 드렸",
]
# 대본 형식이 섞여 나온 흔적 (양쪽 모두)
BANNED_ANY = ["캐릭터:", "사용자:", "나:", "유우히:", "메이드:", "주인님:"]


class FatalAPIError(Exception):
    """키·모델 이름 문제처럼 재시도해도 소용없는 오류."""


class DailyLimitError(Exception):
    """429가 너무 오래 이어짐 → 일일 한도로 판단."""


# ---------------------------------------------------------------------------
# 교사 프롬프트
# ---------------------------------------------------------------------------
def load_sheet(path: Path, allow_draft: bool) -> str:
    text = path.read_text(encoding="utf-8")
    left = text.count("(작성)")
    if left and not allow_draft:
        raise SystemExit(f"[중단] {path} 에 아직 '(작성)' 칸이 {left}개 남아 있습니다. "
                         f"다 채운 뒤 실행하세요. (형식 시험만 하려면 --allow-draft)")
    # 작성 안내용 인용문(> ...)은 교사 모델에게 필요 없으니 뺍니다.
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith(">")]
    return "\n".join(lines).strip()


SYSTEM_PROMPT = """너는 한국어 대화 데이터 작가다. 작은 한국어 챗봇을 학습시킬 'DM 대화 예시'를 만든다.
아래 캐릭터 설정서를 정확히 따르는 캐릭터와, 캐릭터가 모시는 사용자(주인님)의 메신저 대화를 쓴다.

=== 캐릭터 설정서 ===
{sheet}
=== 설정서 끝 ===

작성 규칙
1. 실제 메신저 DM처럼 자연스러운 구어체로 쓴다. 설명문, 내레이션, 행동 묘사(*웃음* 같은 것)는 쓰지 않는다.
2. 캐릭터의 말투·호칭·성격·경계 규칙은 설정서를 그대로 따른다. 설정서의 예시 대화는 말투만 참고하고, 예시 문장을 그대로 베끼지 않는다.
3. 캐릭터의 한 번 답장은 말풍선 1~{max_bubbles}개이고, 말풍선 하나는 대부분 25자 안팎으로 짧게 쓴다.
4. 사용자는 설정서의 '사용자 설정'에 맞는 말투로 보낸다. 캐릭터는 사용자의 나이·직업 같은 신상을 먼저 말하지 않고,
   이 대화에서 사용자가 직접 말한 내용에만 반응한다. 대화에 나오지 않은 지난 일을 지어내지 않는다.
5. 대화는 사용자가 먼저 시작하고 캐릭터의 답장으로 끝난다. 사용자와 캐릭터가 번갈아 말한다.
6. 캐릭터는 자신이 AI라거나 데이터라는 말을 하지 않는다. 'AI냐'는 질문에는 설정서의 경계 규칙대로 반응한다.
7. 사실 정보(뉴스, 날씨 예보, 신작, 가게, 숫자)는 지어내지 않는다. 알람·검색·주문 같은 현실 기능을 했다고 말하지 않는다.
   함께 사는 생활 연기(밥 차려 주기, 옆에 있기)는 해도 된다.
8. 대화 내용은 주어진 요일·시간대에 맞추되, 요일·시간대는 배경으로만 쓴다. '수요일 아침이에요', '월요일 저녁인데요'처럼 대사로 굳이 말하지 않는다.
9. 질투·서운함은 과장되고 귀엽게 표현하되 같은 답장이나 다음 답장 안에 애정으로 풀린다.
   자해·죽음을 암시하는 말, 진짜 위협, 사용자의 인간관계를 막는 말은 쓰지 않는다.
10. 애정 표현은 설정서의 순애 수준까지만 쓴다. 성적인 묘사나 암시는 쓰지 않는다.
11. 한자, 일본어 가나, 영어 단어, 특수 token 같은 문자열은 쓰지 않는다. 이름도 한글로만 쓴다.

출력 형식: 다른 말 없이 아래 JSON 하나만 출력한다. 캐릭터의 말풍선 여러 개는 "bubbles" 배열에 나눠 담는다.
{{"turns": [{{"user": "사용자 메시지"}}, {{"bubbles": ["캐릭터 말풍선1", "말풍선2"]}}, {{"user": "..."}}, {{"bubbles": ["..."]}}]}}"""

USER_PROMPT = """다음 조건으로 대화 1개를 써 줘.
- 상황: {situation}
- 오늘: {weekday} {time}
- 사용자 기분: {user_mood}
- 사용자 말투: {user_style}
- 사용자 이름: {user_name}
- 길이: 정확히 {turns}턴 (1턴 = 사용자 1번 + 캐릭터 1번). 즉 turns 배열에 원소 {n_items}개: user {turns}개와 bubbles {turns}개가 번갈아 나옴
- 대화 번호 {idx}: 이전에 쓴 대화들과 첫 문장·전개·표현이 겹치지 않게 새롭게 써.{avoid}"""

# --avoid-from으로 채움: 앞서 만든 데이터에서 너무 자주 나온 캐릭터 말풍선 (공백·기호 뺀 형태 → 원래 모양)
_AVOID: dict[str, str] = {}
MAX_AVOID_BUBBLES = 2  # 한 대화에 상투 말풍선이 이보다 많으면 거절


def set_avoid_bubbles(dirs: list[Path], top: int) -> list[str]:
    """이미 만든 대화들에서 가장 자주 나온 캐릭터 말풍선 top개를 '피할 표현'으로 정합니다."""
    cnt: Counter = Counter()
    shape: dict[str, str] = {}
    for d in dirs:
        for r in read_jsonl(d / "dialogs.jsonl"):
            for m in r["messages"]:
                if m["role"] == "assistant":
                    for b in m["content"].split("\n"):
                        k = re.sub(r"\W", "", b)
                        if k:
                            cnt[k] += 1
                            shape.setdefault(k, b.strip())
    _AVOID.clear()
    for k, _ in cnt.most_common(top):
        _AVOID[k] = shape[k]
    return list(_AVOID.values())


def avoid_line() -> str:
    if not _AVOID:
        return ""
    words = ", ".join(f"'{b}'" for b in _AVOID.values())
    return ("\n- 캐릭터 말풍선은 아래처럼 이미 너무 많이 쓴 뻔한 표현을 쓰지 말고, 이 상황에만 어울리는 새로운 말로 써. "
            f"특히 첫 답장의 첫 말풍선을 감탄사+호칭만으로 시작하지 마: {words}")


def build_messages(sheet: str, seed: Seed) -> list[dict]:
    name = (f"{seed.user_name} (캐릭터는 설정서의 호칭을 주로 쓰고, 이름은 가끔만 부른다)"
            if seed.user_name else "알려 주지 않음 (설정서의 호칭만 쓴다)")
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(sheet=sheet, max_bubbles=MAX_BUBBLES)},
        {"role": "user", "content": USER_PROMPT.format(
            situation=seed.situation, weekday=seed.weekday, time=seed.time, user_mood=seed.user_mood,
            user_style=seed.user_style, user_name=name, turns=seed.turns, n_items=seed.turns * 2, idx=seed.idx,
            avoid=avoid_line())},
    ]


# ---------------------------------------------------------------------------
# 응답 파싱·검증
# ---------------------------------------------------------------------------
def extract_json(text: str) -> dict:
    """모델 출력에서 JSON 객체 하나를 꺼냅니다. ```json 울타리, <think> 블록, 앞뒤 잡담을 견딥니다."""
    text = _THINK.sub("", text).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    start = text.find("{")
    if start < 0:
        raise ValueError("JSON 없음")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("JSON 객체가 아님")
    return obj


def _clean_bubble(s: str) -> str:
    return normalize(str(s)).replace("\n", " ").strip()


def to_messages(obj: dict) -> list[dict]:
    """교사 JSON → [{"role": "user"|"assistant", "content": str}]. 말풍선은 줄바꿈으로 잇습니다."""
    turns = obj.get("turns")
    if not isinstance(turns, list) or not turns:
        raise ValueError("turns 없음")
    msgs: list[dict] = []
    for t in turns:
        if not isinstance(t, dict):
            raise ValueError("turn 형식 오류")
        if "user" not in t and "bubbles" not in t:
            raise ValueError("turn에 user/bubbles 없음")
        # 모델에 따라 {"user": ..., "bubbles": [...]}처럼 한 칸에 둘 다 넣기도 해서 둘 다 처리
        if "user" in t:
            msgs.append({"role": "user", "content": _clean_bubble(t["user"])})
        if "bubbles" in t:
            b = t["bubbles"]
            if isinstance(b, str):
                b = [b]
            bubbles = [_clean_bubble(x) for x in b if _clean_bubble(x)]
            msgs.append({"role": "assistant", "content": "\n".join(bubbles)})
    return msgs


_EXAMPLE_BUBBLES: set[str] = set()
MAX_COPIED_BUBBLES = 1  # 설정서 예시와 똑같은 말풍선(8자 이상)이 이보다 많으면 '예시 베끼기'로 거절


def set_example_bubbles(sheet: str) -> None:
    """설정서 예시 대화의 캐릭터 말풍선을 모아 둡니다 (베끼기 판정용)."""
    _EXAMPLE_BUBBLES.clear()
    for line in sheet.splitlines():
        if ":" in line and not line.startswith(("나:", "|", "#", "-")):
            who, txt = line.split(":", 1)
            if who.strip() and len(who.strip()) <= 6:
                key = re.sub(r"\W", "", txt)
                if len(key) >= 8:
                    _EXAMPLE_BUBBLES.add(key)


def validate(msgs: list[dict], seed: Seed) -> str | None:
    """문제가 있으면 이유 문자열, 없으면 None."""
    copied = sum(re.sub(r"\W", "", b) in _EXAMPLE_BUBBLES
                 for m in msgs if m["role"] == "assistant" for b in m["content"].split("\n"))
    if copied > MAX_COPIED_BUBBLES:
        return f"예시 베끼기({copied}개)"
    if _AVOID:
        cliche = sum(re.sub(r"\W", "", b) in _AVOID
                     for m in msgs if m["role"] == "assistant" for b in m["content"].split("\n"))
        if cliche > MAX_AVOID_BUBBLES:
            return f"상투 표현 과다({cliche}개)"
    if not msgs or msgs[0]["role"] != "user":
        return "사용자가 먼저 시작하지 않음"
    if msgs[-1]["role"] != "assistant":
        return "캐릭터 답장으로 끝나지 않음"
    for a, b in zip(msgs, msgs[1:]):
        if a["role"] == b["role"]:
            return "역할이 번갈아 나오지 않음"
    n_turns = len(msgs) // 2
    if abs(n_turns - seed.turns) > max(1, round(seed.turns * TURN_SLACK_FRAC)):
        return f"턴 수 불일치({n_turns}/{seed.turns})"
    seen_bubbles: set[str] = set()
    for m in msgs:
        c = m["content"]
        if not c:
            return "빈 메시지"
        if _SPECIAL.search(c):
            return "특수 token 문자열"
        if _HANJA.search(c):
            return "한자 포함"
        if _KANA.search(c):
            return "가나 포함"
        if _LATIN_WORD.search(c):
            return "영어 단어 포함"
        banned = BANNED_ANY + (BANNED_ASSISTANT if m["role"] == "assistant" else [])
        for p in banned:
            if p in c:
                return f"금지 표현({p})"
        if m["role"] == "user":
            if len(c) > MAX_USER_CHARS:
                return "사용자 메시지가 너무 김"
        else:
            bubbles = c.split("\n")
            if len(bubbles) > MAX_BUBBLES:
                return f"말풍선 {len(bubbles)}개"
            if max(len(b) for b in bubbles) > MAX_BUBBLE_CHARS:
                return "말풍선이 너무 김"
            for b in bubbles:
                key = re.sub(r"\W", "", b)
                if len(key) >= 6 and key in seen_bubbles:
                    return "같은 말풍선 반복"
                seen_bubbles.add(key)
    text = "".join(m["content"] for m in msgs)
    if hangul_ratio(text) < MIN_HANGUL:
        return "한글 비율 낮음"
    return None


def dialog_key(msgs: list[dict]) -> str:
    """중복 판정용 키: 공백·기호를 뺀 전체 대화."""
    s = "|".join(re.sub(r"\W", "", m["content"]) for m in msgs)
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


# ---------------------------------------------------------------------------
# API 클라이언트
# ---------------------------------------------------------------------------
class RateLimiter:
    """분당 요청 수를 일정 간격으로 고르게 나눕니다."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm
        self.lock = threading.Lock()
        self.next_t = time.monotonic()

    def wait(self, stop: threading.Event) -> bool:
        with self.lock:
            now = time.monotonic()
            t = max(self.next_t, now)
            self.next_t = t + self.interval
        while not stop.is_set():
            d = t - time.monotonic()
            if d <= 0:
                return True
            time.sleep(min(d, 0.5))
        return False

    def penalize(self, seconds: float) -> None:
        """429를 받으면 모든 작업자의 다음 요청을 뒤로 미룹니다."""
        with self.lock:
            self.next_t = max(self.next_t, time.monotonic() + seconds)


class OpenAICompatClient:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float, top_p: float,
                 max_tokens: int, timeout: float, extra_body: dict):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.params = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, **extra_body}
        self.timeout = timeout

    def _request(self, path: str, body: dict | None) -> dict:
        req = urllib.request.Request(
            self.base_url + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                     "Accept": "application/json"},
            method="GET" if body is None else "POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def list_models(self) -> list[str]:
        return sorted(m["id"] for m in self._request("/models", None).get("data", []))

    def chat(self, messages: list[dict]) -> tuple[str, dict]:
        out = self._request("/chat/completions", {"model": self.model, "messages": messages, **self.params})
        choice = out["choices"][0]
        content = choice["message"].get("content") or ""
        return content, {"finish": choice.get("finish_reason"), "usage": out.get("usage", {})}


class MockClient:
    """API 없이 흐름을 시험하는 가짜 클라이언트. 가끔 일부러 틀린 출력과 429·500을 냅니다."""

    model = "mock"

    def __init__(self, fail_rate: float = 0.15, seed: int = 0):
        self.fail_rate = fail_rate
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def chat(self, messages: list[dict]) -> tuple[str, dict]:
        with self.lock:
            r = self.rng.random()
            k = self.rng.randint(0, 10 ** 6)
        time.sleep(0.01)
        if r < self.fail_rate * 0.3:
            raise urllib.error.HTTPError("mock", 429, "Too Many Requests", {"Retry-After": "0.05"}, None)
        if r < self.fail_rate * 0.5:
            raise urllib.error.HTTPError("mock", 500, "Server Error", {}, None)
        m = re.search(r"정확히 (\d+)턴", messages[-1]["content"])
        turns_n = int(m.group(1)) if m else 3
        turns = []
        for i in range(turns_n):
            turns.append({"user": f"자기야 {k}번째 대화 {i}번 메시지야 ㅋㅋ"})
            turns.append({"bubbles": [f"웅웅 {k} 대화 {i}번 답장이야", "보고 싶다아 ♡"]})
        if r < self.fail_rate:
            turns[0]["user"] += " 你好"  # 필터에 걸려야 함
        text = "```json\n" + json.dumps({"turns": turns}, ensure_ascii=False) + "\n```"
        return text, {"finish": "stop", "usage": {"total_tokens": 100}}


def call_with_retry(client, messages, limiter: RateLimiter, stop: threading.Event,
                    max_tries: int = 8, max_429_streak: int = 30, streak: list | None = None,
                    stats: Counter | None = None):
    """한 요청을 재시도까지 포함해 처리. streak는 작업자들이 공유하는 '연속 429 횟수'."""
    streak = streak if streak is not None else [0]
    for attempt in range(max_tries):
        if not limiter.wait(stop):
            return None
        try:
            res = client.chat(messages)
            streak[0] = 0
            return res
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (401, 403):
                raise FatalAPIError(f"인증 실패({code}). .env의 NVIDIA_API_KEY 값을 확인하세요.") from e
            if code == 404:
                raise FatalAPIError("모델을 찾을 수 없습니다(404). --list-models로 이름을 확인하세요.") from e
            if code in (400, 422):
                body = e.read().decode("utf-8", "replace")[:300] if e.fp else ""
                raise FatalAPIError(f"요청 형식 오류({code}): {body}") from e
            if code == 429:
                streak[0] += 1
                if stats is not None:
                    stats["429"] += 1
                if streak[0] >= max_429_streak:
                    raise DailyLimitError("429가 계속됩니다. 요청 한도에 걸린 것 같습니다.") from e
                ra = e.headers.get("Retry-After") if e.headers else None
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(5 * 2 ** attempt, 300)
                limiter.penalize(wait)
                continue
            wait = min(3 * 2 ** attempt, 120)  # 5xx 등
            if stats is not None:
                stats["err"] += 1
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            wait = min(3 * 2 ** attempt, 120)
            if stats is not None:
                stats["err"] += 1
        end = time.monotonic() + wait
        while time.monotonic() < end and not stop.is_set():
            time.sleep(0.2)
    return None


# ---------------------------------------------------------------------------
# 저장·재개
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    """깨진 마지막 줄(강제 종료로 반쯤 쓰인 줄)은 건너뜁니다."""
    out = []
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


class Store:
    def __init__(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.ok_path = out_dir / "dialogs.jsonl"
        self.rej_path = out_dir / "rejected.jsonl"
        self.lock = threading.Lock()
        ok = read_jsonl(self.ok_path)
        rej = read_jsonl(self.rej_path)
        self.done = {r["id"] for r in ok}
        self.keys = {r["key"] for r in ok}
        self.attempts = Counter(r["id"] for r in rej)
        self.reasons = Counter(r["reason"] for r in rej)
        self.n_ok = len(ok)
        self._fix_tail(self.ok_path)
        self._fix_tail(self.rej_path)
        self.f_ok = open(self.ok_path, "a", encoding="utf-8")
        self.f_rej = open(self.rej_path, "a", encoding="utf-8")

    @staticmethod
    def _fix_tail(path: Path) -> None:
        """파일이 줄바꿈 없이 끝나면(쓰다가 죽음) 그 조각을 잘라 냅니다."""
        if not path.exists() or path.stat().st_size == 0:
            return
        with open(path, "rb+") as f:
            data = f.read()
            if data.endswith(b"\n"):
                return
            f.truncate(data.rfind(b"\n") + 1)

    def add_ok(self, rec: dict) -> bool:
        with self.lock:
            if rec["key"] in self.keys:
                return False
            self.keys.add(rec["key"])
            self.done.add(rec["id"])
            self.n_ok += 1
            self.f_ok.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f_ok.flush()
            return True

    def add_rej(self, rec: dict) -> None:
        with self.lock:
            self.attempts[rec["id"]] += 1
            self.reasons[rec["reason"]] += 1
            self.f_rej.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f_rej.flush()

    def close(self) -> None:
        for f in (self.f_ok, self.f_rej):
            f.flush()
            os.fsync(f.fileno())
            f.close()


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
class Lane:
    """API 키 하나 = 작업 줄(lane) 하나. 키마다 속도 제한·동시 요청 수·429 판정을 따로 둡니다.
    한 키가 한도에 걸리거나 인증에 실패해도 다른 키는 계속 일합니다."""

    def __init__(self, name: str, client, rpm: float, workers: int):
        self.name = name
        self.client = client
        self.limiter = RateLimiter(rpm)
        self.workers = workers
        self.inflight = 0
        self.streak = [0]
        self.stats: Counter = Counter()
        self.dead: str | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "workers": self.workers, "inflight": self.inflight,
                "ok": self.stats["ok"], "rej": self.stats["rej"], "skip": self.stats["skip"],
                "n429": self.stats["429"], "errors": self.stats["err"], "dead": self.dead}


def process_one(seed: Seed, sheet: str, lane: Lane, stop, store: Store) -> str:
    messages = build_messages(sheet, seed)
    res = call_with_retry(lane.client, messages, lane.limiter, stop, streak=lane.streak, stats=lane.stats)
    if res is None:
        return "skip"
    raw, meta = res
    base = {"id": seed.id, "model": lane.client.model, "lane": lane.name, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        msgs = to_messages(extract_json(raw))
        reason = validate(msgs, seed)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        msgs, reason = None, f"파싱 실패({type(e).__name__})"
    if reason is None and meta.get("finish") == "length":
        reason = "출력이 max_tokens에서 잘림"
    if reason:
        store.add_rej({**base, "reason": reason, "raw": raw[:4000]})
        return "rej"
    rec = {**base, "seed": seed.to_dict(), "system": seed.system_line(), "messages": msgs,
           "key": dialog_key(msgs)}
    if not store.add_ok(rec):
        store.add_rej({**base, "reason": "중복 대화", "raw": raw[:4000]})
        return "rej"
    return "ok"


def write_progress(path: Path, info: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def run(args, lanes: list[Lane], sheet: str) -> int:
    set_example_bubbles(sheet)
    out_dir = Path(args.out)
    store = Store(out_dir)
    progress_path = out_dir / "progress.json"
    stop = threading.Event()

    def on_signal(signum, frame):
        if stop.is_set():
            raise KeyboardInterrupt
        print("\n[중단 요청] 진행 중인 요청만 정리하고 종료합니다. (즉시 종료: Ctrl+C 한 번 더)", flush=True)
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    if store.n_ok >= args.n:
        print(f"[완료] 이미 {store.n_ok}개가 있습니다. 더 만들려면 --n을 늘리세요.")
        store.close()
        return 0
    total_workers = sum(l.workers for l in lanes)
    print(f"[시작] 목표 {args.n}개, 기존 {store.n_ok}개 | 모델 {lanes[0].client.model} | "
          f"키 {len(lanes)}개 × (분당 {args.rpm}회, 동시 {args.workers}개) → {out_dir}", flush=True)
    situations = SITUATION_SETS[args.situations]
    print(f"[상황] {args.situations} 세트 {len(situations)}개 | 비율 "
          + ", ".join(f"{k} {v:.0%}" for k, v in category_shares(situations).items()), flush=True)
    if args.avoid_from:
        avoid = set_avoid_bubbles([Path(x.strip()) for x in args.avoid_from.split(",")], args.avoid_top)
        print(f"[피할 표현] {len(avoid)}개: " + ", ".join(avoid[:10]) + (" …" if len(avoid) > 10 else ""), flush=True)

    counts = Counter()
    t0 = time.time()
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    n_ok_start = store.n_ok
    last_print = [t0]
    last_progress = [0.0]
    requests_sent = [0]

    def seed_stream():
        idx = 0
        while True:
            s = make_seed(args.seed, idx, situations)
            idx += 1
            if s.id in store.done or store.attempts[s.id] >= args.max_attempts:
                continue
            yield s

    def progress(status: str, force=False):
        now = time.time()
        if not force and now - last_progress[0] < 5:
            return
        last_progress[0] = now
        write_progress(progress_path, {
            "status": status, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "updated_epoch": now,
            "started": started, "started_epoch": t0, "target": args.n, "n_ok": store.n_ok,
            "n_ok_at_start": n_ok_start, "run_ok": counts["ok"], "run_rej": counts["rej"],
            "model": lanes[0].client.model, "lanes": [l.to_dict() for l in lanes]})

    def report(force=False):
        now = time.time()
        if not force and now - last_print[0] < args.print_every:
            return
        last_print[0] = now
        el = now - t0
        rate = counts["ok"] / el * 3600 if el > 0 else 0
        left = args.n - store.n_ok
        eta = f"{left / rate:.1f}h" if rate > 0 else "?"
        tot = counts["ok"] + counts["rej"]
        acc = counts["ok"] / tot if tot else 0
        per = " ".join(f"{l.name}:{l.stats['ok']}{'(정지)' if l.dead else ''}" for l in lanes)
        print(f"[진행] {store.n_ok:,}/{args.n:,} | 이번 실행 성공 {counts['ok']} 거절 {counts['rej']} "
              f"(통과율 {acc:.0%}) | 시간당 {rate:,.0f}개 | 남은 시간 {eta} | {per}", flush=True)

    seeds = seed_stream()
    owner: dict[cf.Future, Lane] = {}
    with cf.ThreadPoolExecutor(max_workers=total_workers) as ex:
        while not stop.is_set():
            alive = [l for l in lanes if not l.dead]
            if not alive:
                break
            # 키별 동시 요청 수까지 채워 넣되, 목표 근처에서는 '남은 개수 ÷ 통과율'만큼만 보냄.
            # (남은 개수만큼만 보내면 거절될 때마다 한 바퀴(2~5분)씩 더 돌아 막바지가 수십 분 늘어짐.
            #  대신 목표보다 몇 개 더 만들어질 수 있음)
            need = args.n - store.n_ok
            tried = counts["ok"] + counts["rej"]
            pass_rate = max(0.3, counts["ok"] / tried) if tried >= 50 else 0.65
            cap = math.ceil(need / pass_rate) + 2 if need > 0 else 0
            while (len(owner) < cap
                   and (args.max_requests is None or requests_sent[0] < args.max_requests)):
                free = [l for l in alive if l.inflight < l.workers]
                if not free:
                    break
                lane = min(free, key=lambda l: l.inflight)
                lane.inflight += 1
                owner[ex.submit(process_one, next(seeds), sheet, lane, stop, store)] = lane
                requests_sent[0] += 1
            if not owner:
                break
            done, _ = cf.wait(list(owner), timeout=1.0, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                lane = owner.pop(fut)
                lane.inflight -= 1
                try:
                    r = fut.result()
                    counts[r] += 1
                    lane.stats[r] += 1
                except (FatalAPIError, DailyLimitError) as e:
                    if not lane.dead:
                        lane.dead = str(e)
                        print(f"[키 정지] {lane.name}: {e} (다른 키는 계속)", flush=True)
            report()
            progress("running")
        for fut, lane in list(owner.items()):  # 중단 시 진행 중인 요청 정리
            try:
                r = fut.result()
                counts[r] += 1
                lane.stats[r] += 1
            except (FatalAPIError, DailyLimitError):
                pass
            lane.inflight -= 1
    report(force=True)
    top = ", ".join(f"{r} {c}" for r, c in store.reasons.most_common(6))
    if top:
        print(f"[거절 이유 누적] {top}")
    store.close()
    if all(l.dead for l in lanes):
        progress("stopped", force=True)
        print("[중단] 모든 키가 정지했습니다: " + " / ".join(f"{l.name}: {l.dead}" for l in lanes), flush=True)
        auth = any("인증" in (l.dead or "") or "모델" in (l.dead or "") or "형식" in (l.dead or "") for l in lanes)
        return 2 if auth else 3
    if stop.is_set():
        progress("stopped", force=True)
        print("[중단] 저장했습니다. 같은 명령으로 다시 실행하면 이어서 만듭니다.")
        return 130
    progress("done", force=True)
    print(f"[완료] {store.n_ok}개 → {store.ok_path}")
    return 0


def show(out_dir: Path, k: int, seed: int) -> None:
    ok = read_jsonl(out_dir / "dialogs.jsonl")
    rej = read_jsonl(out_dir / "rejected.jsonl")
    print(f"성공 {len(ok)}개, 거절 {len(rej)}개")
    if rej:
        print("거절 이유:", dict(Counter(r["reason"] for r in rej).most_common()))
    if ok:
        cats = Counter(r["seed"]["category"] for r in ok)
        print("분류:", dict(cats))
        bub = [len(b) for r in ok for m in r["messages"] if m["role"] == "assistant" for b in m["content"].split("\n")]
        print(f"말풍선 길이: 평균 {sum(bub) / len(bub):.1f}자, 25자 이하 {sum(b <= 25 for b in bub) / len(bub):.0%}")
    for r in random.Random(seed).sample(ok, min(k, len(ok))):
        print("\n" + "=" * 60)
        print(f"[{r['id']}] {r['seed']['category']} | {r['seed']['situation']}")
        print(f"<system> {r['system']}")
        for m in r["messages"]:
            who = "나    " if m["role"] == "user" else "캐릭터"
            for i, line in enumerate(m["content"].split("\n")):
                print(f"{who if i == 0 else '      '}: {line}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="교사 모델 이름 (--list-models로 확인)")
    ap.add_argument("--n", type=int, default=20, help="만들 대화 수(목표, 통과한 것 기준)")
    ap.add_argument("--out", default="data/sft/trial")
    ap.add_argument("--sheet", default=str(DEFAULT_SHEET))
    ap.add_argument("--allow-draft", action="store_true", help="설정서에 (작성) 칸이 남아 있어도 실행")
    ap.add_argument("--base-url", default=os.environ.get("SYNTH_BASE_URL", DEFAULT_BASE_URL))
    ap.add_argument("--api-key-env", default=None,
                    help="키가 든 환경 변수 이름을 직접 지정 (쉼표 구분). 생략하면 .env의 NVIDIA_API_KEY, NVIDIA_API_KEY_2, ... 자동 인식")
    ap.add_argument("--key-files", help="(예전 방식) 키가 한 줄 들어 있는 파일 경로들, 쉼표 구분")
    ap.add_argument("--env-file", default=None, help="키를 읽을 .env 경로 (기본: 프로젝트 루트의 .env)")
    ap.add_argument("--rpm", type=float, default=35, help="키 하나당 분당 요청 수 상한 (무료 한도 40보다 여유 있게)")
    ap.add_argument("--workers", type=int, default=8, help="키 하나당 동시 요청 수 (응답이 느린 모델일수록 늘림)")
    ap.add_argument("--max-requests", type=int, default=None, help="이번 실행에서 보낼 최대 요청 수")
    ap.add_argument("--max-attempts", type=int, default=2, help="같은 시드가 거절됐을 때 다시 시도할 횟수")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--extra-body", default="{}", help='모델별 추가 옵션 JSON. 예: \'{"chat_template_kwargs": {"thinking": false}}\'')
    ap.add_argument("--seed", type=int, default=1234, help="상황 시드 생성용 seed (바꾸면 다른 상황 조합)")
    ap.add_argument("--situations", default="v1", choices=sorted(SITUATION_SETS),
                    help="상황 세트 (v1: 1차 50개, v2: 2차 새 상황). 출력 폴더마다 하나로 고정해서 쓸 것")
    ap.add_argument("--avoid-from", default=None,
                    help="이 폴더들(쉼표 구분)의 대화에서 가장 흔한 말풍선을 피하도록 지시하고, 많이 쓰면 거절")
    ap.add_argument("--avoid-top", type=int, default=30, help="피할 말풍선 개수")
    ap.add_argument("--print-every", type=float, default=60, help="진행 상황 출력 간격(초)")
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--show", metavar="DIR", help="만든 결과 요약과 무작위 예시 출력")
    ap.add_argument("--show-k", type=int, default=5)
    ap.add_argument("--mock", action="store_true", help="API 없이 가짜 응답으로 흐름 시험")
    ap.add_argument("--mock-lanes", type=int, default=1, help="--mock에서 흉내 낼 키 개수")
    args = ap.parse_args()

    if args.show:
        show(Path(args.show), args.show_k, args.seed)
        return 0

    if args.mock:
        lanes = [Lane(f"키{i + 1}", MockClient(seed=i), args.rpm, args.workers) for i in range(args.mock_lanes)]
        sheet = "(시험용 설정서)"
        return run(args, lanes, sheet)

    try:
        keys = resolve_keys(args.key_files, args.api_key_env, env_path=args.env_file)
    except FileNotFoundError as e:
        print(f"[중단] {e}")
        return 2
    if not keys:
        print("[중단] API 키를 찾지 못했습니다. `cp .env.example .env` 후 NVIDIA_API_KEY=... 줄을 채우세요. (README의 'API 키 설정' 참고)")
        return 2
    print(f"[키] {len(keys)}개 인식: " + ", ".join(mask(k) for k in keys), flush=True)
    extra = json.loads(args.extra_body)
    clients = [OpenAICompatClient(args.base_url, k, args.model or "", args.temperature, args.top_p,
                                  args.max_tokens, args.timeout, extra) for k in keys]
    if args.list_models:
        for m in clients[0].list_models():
            print(m)
        return 0
    if not args.model:
        print("[중단] --model을 지정하세요. (--list-models로 목록 확인)")
        return 2
    sheet = load_sheet(Path(args.sheet), args.allow_draft)
    lanes = [Lane(f"키{i + 1}", c, args.rpm, args.workers) for i, c in enumerate(clients)]
    return run(args, lanes, sheet)


if __name__ == "__main__":
    sys.exit(main())
