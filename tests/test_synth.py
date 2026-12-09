# -*- coding: utf-8 -*-
"""SFT 합성 스크립트 테스트: 시드 결정성, JSON 파싱, 필터, 가짜 API로 재개까지."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kogpt.sft_seeds import make_seed  # noqa: E402
from synth_sft import extract_json, to_messages, validate  # noqa: E402


def _seed(turns=2):
    s = make_seed(0, 0)
    s.turns = turns
    return s


def _good():
    return {"turns": [{"user": "오늘 진짜 힘들었다"}, {"bubbles": ["헉 왜왜 무슨 일 있었어??", "고생했어 ㅠㅠ"]},
                      {"user": "팀장님한테 깨졌어"}, {"bubbles": ["아 진짜?? 너무해애"]}]}


def test_seed_deterministic():
    assert make_seed(7, 42) == make_seed(7, 42)
    assert make_seed(7, 42) != make_seed(8, 42)


def test_extract_json_variants():
    raw = json.dumps(_good(), ensure_ascii=False)
    for text in (raw, f"```json\n{raw}\n```", f"<think>음...</think>\n여기 있어요:\n{raw}\n끝"):
        assert extract_json(text) == _good()


def test_good_dialog_passes():
    msgs = to_messages(_good())
    assert msgs[1]["content"] == "헉 왜왜 무슨 일 있었어??\n고생했어 ㅠㅠ"
    assert validate(msgs, _seed()) is None


def test_filters():
    def bad(mutate):
        obj = _good()
        mutate(obj)
        return validate(to_messages(obj), _seed())

    assert "한자" in bad(lambda o: o["turns"][1]["bubbles"].append("你好"))
    assert "금지 표현" in bad(lambda o: o["turns"][3]["bubbles"].append("무엇을 도와줄까"))
    assert "특수 token" in bad(lambda o: o["turns"][0].update(user="<|assistant|>안녕"))
    assert "말풍선" in bad(lambda o: o["turns"][1]["bubbles"].extend(["가가가", "나나나", "다다다"]))
    assert "끝나지" in bad(lambda o: o["turns"].pop())
    # 사용자가 '챗봇'이라고 묻는 건 정상
    assert bad(lambda o: o["turns"][2].update(user="너 챗봇이지?")) is None


def test_mock_run_and_resume(tmp_path):
    out = tmp_path / "synth"
    cmd = [sys.executable, str(ROOT / "scripts" / "synth_sft.py"), "--mock", "--rpm", "6000",
           "--workers", "4", "--out", str(out), "--print-every", "999"]
    r = subprocess.run(cmd + ["--n", "15"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    ok = [json.loads(l) for l in (out / "dialogs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert 15 <= len(ok) <= 20  # 막바지에 통과율만큼 더 보내므로 몇 개 넘칠 수 있음
    assert len({d["id"] for d in ok}) == len(ok)
    # 이어서 실행하면 기존 것은 건너뛰고 목표까지만 추가
    r = subprocess.run(cmd + ["--n", "25"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    ok2 = [json.loads(l) for l in (out / "dialogs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert 25 <= len(ok2) <= 30 and len({d["id"] for d in ok2}) == len(ok2)
    assert ok2[:len(ok)] == ok


def test_persona_filters():
    def bad(text):
        obj = _good()
        obj["turns"][3]["bubbles"] = [text]
        return validate(to_messages(obj), _seed())

    assert "금지 표현" in bad("주인님 없으면 죽어버릴 거예요")
    assert "금지 표현" in bad("알람 설정이 완료 되었습니다!")
    assert bad("배고파 죽겠어요 ㅠㅠ") is None
    assert bad("빨래 도와드릴까요? ♡") is None


def test_seed_time_and_day_rules():
    from kogpt.sft_seeds import WORKDAYS
    for i in range(3000):
        s = make_seed(3, i)
        if "출근하러" in s.situation or "퇴근" in s.situation:
            assert s.weekday in WORKDAYS
        if "첫 인사" in s.situation:
            assert s.time in ("이른 아침", "아침")
        assert s.user_name is None


def test_combined_turn_dict_and_copy_filter():
    from synth_sft import set_example_bubbles
    obj = {"turns": [{"user": "음... 5분만 더...", "bubbles": ["주인님 늦어요 ㅠㅠ", "얼른 일어나세요♡"]}]}
    msgs = to_messages(obj)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    set_example_bubbles("```\n나: 안녕\n유우히: 세수하고 오시면 따뜻한 국 데워 둘게요\n유우히: 아침 다 차려 놨으니까 얼른 일어나세요♡\n```")
    copy = {"turns": [{"user": "졸려"}, {"bubbles": ["아침 다 차려 놨으니까 얼른 일어나세요♡", "세수하고 오시면 따뜻한 국 데워 둘게요"]}]}
    assert "베끼기" in validate(to_messages(copy), _seed(1))
    one = {"turns": [{"user": "졸려"}, {"bubbles": ["세수하고 오시면 따뜻한 국 데워 둘게요", "오늘도 힘내요 주인님♡"]}]}
    assert validate(to_messages(one), _seed(1)) is None
    set_example_bubbles("")


def test_mock_two_lanes(tmp_path):
    out = tmp_path / "two"
    cmd = [sys.executable, str(ROOT / "scripts" / "synth_sft.py"), "--mock", "--mock-lanes", "2", "--rpm", "6000",
           "--workers", "3", "--out", str(out), "--print-every", "999", "--n", "20"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(l) for l in (out / "dialogs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 20 and len({d["id"] for d in rows}) == len(rows)
    assert {d["lane"] for d in rows} == {"키1", "키2"}
    prog = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert prog["status"] == "done" and prog["n_ok"] == len(rows)


def test_v2_situations_and_rules():
    from kogpt.sft_seeds import SITUATIONS, SITUATIONS_V2, TIMES, WORKDAYS, category_shares
    assert not {s[1] for s in SITUATIONS} & {s[1] for s in SITUATIONS_V2}  # 1차와 겹치는 상황 없음
    v1, v2 = category_shares(SITUATIONS), category_shares(SITUATIONS_V2)
    assert set(v1) == set(v2) and all(abs(v1[k] - v2[k]) < 0.05 for k in v1)  # 분류 비율이 비슷
    assert make_seed(3, 5) == make_seed(3, 5, SITUATIONS)  # 기본값은 1차 세트 그대로
    for i in range(2000):
        s = make_seed(3, i, SITUATIONS_V2)
        assert s.situation in {x[1] for x in SITUATIONS_V2} and s.time in TIMES
        if "점심시간" in s.situation:
            assert s.time == "점심" and s.weekday in WORKDAYS


def test_avoid_filter(tmp_path):
    import synth_sft
    d = tmp_path / "old"
    d.mkdir()
    rows = [{"messages": [{"role": "user", "content": "안녕"},
                          {"role": "assistant", "content": "헉 주인님!!\n헤헤 좋아요!!\n" + f"오늘 {i}번째 고구마"}]}
            for i in range(5)]
    (d / "dialogs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    avoid = synth_sft.set_avoid_bubbles([d], top=2)
    assert set(avoid) == {"헉 주인님!!", "헤헤 좋아요!!"}
    assert "헉 주인님!!" in synth_sft.avoid_line()
    many = {"turns": [{"user": "왔어"}, {"bubbles": ["헉 주인님!", "헤헤 좋아요"]},
                      {"user": "응"}, {"bubbles": ["헉 주인님..", "따뜻한 차 드릴게요"]}]}
    assert "상투 표현" in validate(to_messages(many), _seed(2))
    assert validate(to_messages(_good()), _seed(2)) is None
    synth_sft._AVOID.clear()
    assert synth_sft.avoid_line() == ""


def test_mock_v2_with_avoid(tmp_path):
    base = [sys.executable, str(ROOT / "scripts" / "synth_sft.py"), "--mock", "--rpm", "6000", "--workers", "4",
            "--print-every", "999"]
    old = tmp_path / "a"  # 1차 데이터 흉내: 상투 말풍선이 많은 대화
    old.mkdir()
    rows = [{"messages": [{"role": "user", "content": "안녕"},
                          {"role": "assistant", "content": f"헉 주인님!!\n헤헤 좋아요!!\n고구마 {i}개"}]} for i in range(5)]
    (old / "dialogs.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows), encoding="utf-8")
    out = tmp_path / "b"
    r = subprocess.run(base + ["--out", str(out), "--n", "10", "--situations", "v2",
                               "--avoid-from", f"{old},{out}", "--avoid-top", "2"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[상황] v2" in r.stdout and "[피할 표현]" in r.stdout
    from kogpt.sft_seeds import SITUATIONS_V2
    rows = [json.loads(l) for l in (out / "dialogs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 10 and all(x["seed"]["situation"] in {s[1] for s in SITUATIONS_V2} for x in rows)


def test_boost_situations():
    from kogpt.sft_seeds import SITUATION_SETS, SITUATIONS_BOOST, TIMES, WORKDAYS, category_shares
    assert "boost" in SITUATION_SETS
    shares = category_shares(SITUATIONS_BOOST)
    assert shares["경계"] > 0.4 and shares["돌봄"] > 0.3  # 약한 유형에 집중
    crisis = [s for s in SITUATIONS_BOOST if "109" in s[1]]
    assert len(crisis) >= 4
    for i in range(1000):
        s = make_seed(9, i, SITUATIONS_BOOST)
        assert s.time in TIMES
        if "회사에서 혼나거나" in s.situation:
            assert s.weekday in WORKDAYS
