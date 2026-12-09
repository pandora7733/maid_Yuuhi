# -*- coding: utf-8 -*-
"""DPO 코드 테스트: 채점 파싱, 쌍 고르기, 후보 생성, 작은 모델로 후보→채점(모의)→쌍→DPO 전 과정 (CPU)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

TOK = ROOT / "artifacts" / "tok_test.json"
pytestmark = pytest.mark.skipif(not TOK.exists(), reason="시험용 tokenizer(artifacts/tok_test.json)가 없음")
PY = sys.executable
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="")


def test_reply_check():
    from kogpt.reply_check import check_reply
    assert check_reply("다녀오셨어요 주인님♡\n오늘도 고생 많으셨어요 ㅠㅠ") is None
    assert check_reply("주문했어요! 금방 와요") .startswith("금지 표현")
    assert check_reply("漢字 주인님") == "한자 포함"
    assert check_reply("가\n나\n다\n라\n마") == "말풍선 5개"
    assert check_reply("주인님♡", finished=False).startswith("끝나지 않음")
    assert check_reply("") == "빈 답"


def test_parse_judgement_and_choose_pair():
    from dpo_judge import parse_judgement
    from prepare_dpo import choose_pair
    raw = '<think>음</think>```json\n{"scores": {"A": 9, "B": "3", "C": 11}, "ideal": ["주인님♡", "오늘도 고생하셨어요"], "note": "x"}\n```'
    scores, ideal, note = parse_judgement(raw, 3)
    assert scores == [9, 3, 10] and ideal == "주인님♡\n오늘도 고생하셨어요" and note == "x"
    cands = [{"text": "좋은 답"}, {"text": "나쁜 답", "flag": "한자 포함"}, {"text": "보통 답"}]
    # 최고점 9 ≥ 8 → 모델 자신의 후보가 좋은 답
    c, r, info = choose_pair(cands, {"scores": [9, 1, 5], "ideal": "모범", "ideal_flag": None}, 8, 7, 3)
    assert (c, r, info["src"]) == ("좋은 답", "나쁜 답", "후보")
    # 최고점 6 → 모범 답이 좋은 답
    c, r, info = choose_pair(cands, {"scores": [6, 1, 5], "ideal": "모범", "ideal_flag": None}, 8, 7, 3)
    assert (c, info["src"]) == ("모범", "모범 답")
    # 모범 답이 규칙 위반이고 최고점도 낮으면 버림
    assert choose_pair(cands, {"scores": [6, 1, 5], "ideal": "모범", "ideal_flag": "한자 포함"}, 8, 7, 3) is None
    # 점수 차이가 작으면 버림
    assert choose_pair(cands, {"scores": [9, 7, 8], "ideal": None, "ideal_flag": "없음"}, 8, 7, 3) is None


def _tiny_ckpt(tmp_path: Path) -> Path:
    from kogpt.checkpoint import atomic_torch_save
    from kogpt.config import MODEL_PRESETS
    from kogpt.model import GPT
    from kogpt.tokenizer import load_tokenizer, tokenizer_fingerprint
    tok = load_tokenizer(TOK)
    cfg = MODEL_PRESETS["tiny"]
    cfg.vocab_size = (tok.get_vocab_size() + 63) // 64 * 64
    torch.manual_seed(0)
    m = GPT(cfg)
    p = tmp_path / "sft.pt"
    atomic_torch_save({"model": m.state_dict(), "model_cfg": cfg.to_dict(), "tokenizer_fp": tokenizer_fingerprint(TOK),
                       "tokenizer_vocab": tok.get_vocab_size(), "step": 1, "tokens_seen": 0, "stage": "sft"}, p)
    return p


def test_sample_k_stops_and_counts(tmp_path):
    from chat import load_model
    from kogpt.sampling import sample_k
    model, ct, vv = load_model(str(_tiny_ckpt(tmp_path)), str(TOK), torch.device("cpu"))
    prompt = ct.build_prompt("오늘: 화요일 저녁.", [{"role": "user", "content": "나 왔어"}], 100)
    torch.manual_seed(0)
    res = sample_k(model, prompt, 3, 12, {ct.end, ct.eot}, valid_vocab=vv)
    assert len(res) == 3
    for ids, finished in res:
        assert ct.end not in ids and len(ids) <= 12
        assert finished or len(ids) == 12


def test_dpo_end_to_end_cpu(tmp_path):
    init = _tiny_ckpt(tmp_path)
    # 1) 후보 생성: 고정 질문 + 가짜 합성 대화
    syn = tmp_path / "synth"
    syn.mkdir()
    rows = [{"id": f"s{i}", "seed": {"category": "경계" if i % 2 else "일상", "situation": "시험"},
             "system": "오늘: 화요일 저녁.", "messages": [{"role": "user", "content": f"안녕 {i}"},
                                                      {"role": "assistant", "content": "주인님♡"},
                                                      {"role": "user", "content": "뭐 해?"},
                                                      {"role": "assistant", "content": "책 읽어요"}]} for i in range(30)]
    (syn / "dialogs.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    cand = tmp_path / "cand.jsonl"
    r = subprocess.run([PY, str(ROOT / "scripts" / "dpo_sample.py"), "--ckpt", str(init), "--tokenizer", str(TOK),
                        "--inputs", str(syn), "--n-prompts", "80", "--probe-repeat", "1", "--k", "3",
                        "--max-new-tokens", "8", "--out", str(cand), "--device", "cpu"],
                       capture_output=True, text=True, env=ENV, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    recs = [json.loads(l) for l in cand.read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 80 and all(len(x["candidates"]) == 3 for x in recs)
    assert sum(x["source"] == "probe" for x in recs) > 40
    assert all(x["messages"][-1]["role"] == "user" for x in recs)

    # 2) 채점: 시험용으로 '가짜 교사'가 매긴 점수 + 모범 답을 직접 써 넣음 (실제 흐름은 dpo_judge.py --mock으로 확인)
    judged = tmp_path / "judged.jsonl"
    r = subprocess.run([PY, str(ROOT / "scripts" / "dpo_judge.py"), "--mock", "--workers", "4",
                        "--inp", str(cand), "--out", str(judged)], capture_output=True, text=True, env=ENV, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    js = [json.loads(l) for l in judged.read_text(encoding="utf-8").splitlines()]
    assert len(js) == 80 and all(len(j["scores"]) == 3 for j in js)
    # 쌍이 확실히 생기도록: 후보 0은 1점, 모범 답이 좋은 답
    for j in js:
        j["scores"] = [1, 2, 3]
        j["ideal"], j["ideal_flag"] = "다녀오셨어요 주인님♡\n오늘도 고생 많으셨어요", None
    judged.write_text("\n".join(json.dumps(j, ensure_ascii=False) for j in js), encoding="utf-8")

    # 3) 쌍 → token
    tokdir = tmp_path / "tok"
    r = subprocess.run([PY, str(ROOT / "scripts" / "prepare_dpo.py"), "--candidates", str(cand), "--judged", str(judged),
                        "--out", str(tokdir), "--tokenizer", str(TOK), "--context-length", "128", "--val-per-mille", "200"],
                       capture_output=True, text=True, env=ENV, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    meta = json.loads((tokdir / "meta.json").read_text(encoding="utf-8"))
    assert meta["train_pairs"] + meta["val_pairs"] == 80 and meta["val_pairs"] > 0

    # 4) DPO: 같은 좋은 답을 계속 보여 주므로 검증 정확도가 올라가야 함
    out = tmp_path / "dpo"
    r = subprocess.run([PY, str(ROOT / "scripts" / "dpo.py"), "--init", str(init), "--data", str(tokdir),
                        "--tokenizer", str(TOK), "--out", str(out), "--lr", "3e-3", "--batch", "4", "--accum", "2",
                        "--epochs", "3", "--eval-every", "5", "--device", "cpu", "--no-samples"],
                       capture_output=True, text=True, env=ENV, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    logs = [json.loads(l) for l in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    vals = [l["val"] for l in logs if "val" in l]
    assert vals[0]["loss"] == pytest.approx(0.6931, abs=1e-3)  # 시작 = 기준 모델
    assert vals[-1]["acc"] > 0.9 and vals[-1]["loss"] < vals[0]["loss"]
    ck = torch.load(out / "best_model.pt", weights_only=False)
    assert ck["stage"] == "dpo"

    # 5) 결과 모델로 채팅
    r = subprocess.run([PY, str(ROOT / "scripts" / "chat.py"), "--ckpt", str(out / "best_model.pt"), "--tokenizer", str(TOK),
                        "--once", "나 왔어", "--device", "cpu", "--max-new-tokens", "10", "--seed", "0"],
                       capture_output=True, text=True, env=ENV, timeout=300)
    assert r.returncode == 0 and "유우히:" in r.stdout, r.stdout + r.stderr
