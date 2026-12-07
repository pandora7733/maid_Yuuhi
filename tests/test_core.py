# -*- coding: utf-8 -*-
"""핵심 부품 테스트: 모델, 정제, 바이너리 저장·재개, 샘플러 결정성, 사전학습 이어하기."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from kogpt.config import ModelConfig  # noqa: E402
from kogpt.data import MixtureSampler, TokenBinWriter, atomic_write_json  # noqa: E402
from kogpt.model import GPT  # noqa: E402
from kogpt.text_clean import hangul_ratio, is_val_doc, normalize, passes_filter  # noqa: E402

TINY = ModelConfig(vocab_size=320, context_length=32, n_layer=2, n_head=4, d_model=64)


def test_model_shapes_and_tying():
    m = GPT(TINY)
    x = torch.randint(0, 320, (2, 32))
    logits, loss = m(x, x)
    assert logits.shape == (2, 32, 320)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert m.lm_head.weight.data_ptr() == m.tok_emb.weight.data_ptr()


def test_causal():
    """뒤쪽 token을 바꿔도 앞쪽 위치의 출력은 그대로여야 함."""
    m = GPT(TINY).eval()
    x = torch.randint(0, 320, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 320
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:])


def test_ignore_index_mask():
    m = GPT(TINY)
    x = torch.randint(0, 320, (1, 8))
    t = x.clone()
    t[0, :4] = -100
    _, loss = m(x, t)
    assert torch.isfinite(loss)


def test_generate_stops_and_respects_vocab():
    torch.manual_seed(0)
    m = GPT(TINY)
    ids = torch.zeros((1, 3), dtype=torch.long)
    out = m.generate(ids, 20, temperature=1.0, top_k=None, top_p=0.9, valid_vocab=300)
    assert out.shape[1] <= 23
    assert out[0, 3:].max() < 300


def test_normalize_and_filter():
    assert normalize("안녕\r\n\n\n\n하세요  \t 반가워") == "안녕\n\n하세요 반가워"
    assert normalize("한") == "한"  # NFD → NFC
    assert hangul_ratio("abc 가나") == pytest.approx(2 / 5)
    assert not passes_filter("짧음", 10, 0.3)
    assert is_val_doc("같은 문서", 5) == is_val_doc("같은 문서", 5)


def test_bin_writer_truncates_uncommitted(tmp_path):
    p = tmp_path / "train.bin"
    w = TokenBinWriter(p, 0)
    w.write(np.arange(10, dtype=np.uint16))
    w.flush()
    w.write(np.arange(5, dtype=np.uint16))  # 커밋 안 된 꼬리
    w.close()
    w = TokenBinWriter(p, 10)                # 커밋된 길이로 다시 열기
    w.close()
    assert np.array_equal(np.fromfile(p, dtype=np.uint16), np.arange(10))


def _make_tokens(d: Path, name: str, n: int, fp: str = "x"):
    (d / name).mkdir(parents=True)
    rng = np.random.default_rng(0)
    for split, k in (("train", n), ("val", n // 10)):
        rng.integers(0, 300, k).astype(np.uint16).tofile(d / name / f"{split}.bin")
    atomic_write_json(d / name / "state.json", {"tokenizer_fp": fp, "train_tokens": n, "val_tokens": n // 10})


def test_sampler_deterministic_and_mix(tmp_path):
    _make_tokens(tmp_path, "a", 5000)
    _make_tokens(tmp_path, "b", 5000)
    s = MixtureSampler(tmp_path, {"a": 0.5, "b": 0.5, "missing": 0.2}, 32, "train", seed=1, verbose=False)
    assert s.names == ["a", "b"]
    x1, y1 = s.get_batch(7, 0, 4)
    x2, y2 = s.get_batch(7, 0, 4)
    assert torch.equal(x1, x2) and torch.equal(x1[:, 1:], y1[:, :-1])
    x3, _ = s.get_batch(8, 0, 4)
    assert not torch.equal(x1, x3)
    with pytest.raises(RuntimeError):
        MixtureSampler(tmp_path, {"a": 1.0}, 32, "train", seed=1, tokenizer_fp="other", verbose=False)


def test_pretrain_resume_matches_continuous(tmp_path, monkeypatch):
    """끊었다가 이어서 학습한 결과가 한 번에 학습한 결과와 같아야 함."""
    tokenizers = pytest.importorskip("tokenizers")
    from kogpt.tokenizer import build_empty_tokenizer, make_trainer, tokenizer_fingerprint
    import pretrain

    tok = build_empty_tokenizer()
    texts = ["주인님 오늘도 수고하셨어요", "오늘 하루는 어땠어?", "대한민국의 수도는 서울이다"] * 50
    tok.train_from_iterator(texts, trainer=make_trainer(400))
    tok_path = tmp_path / "tok.json"
    tok.save(str(tok_path))
    data = tmp_path / "tokens"
    fp = tokenizer_fingerprint(tok_path)
    for n in ("fineweb2_ko", "wiki_ko"):
        _make_tokens(data, n, 20000, fp)

    # tiny preset을 테스트용으로 더 작게, CPU에서
    from kogpt import config as C
    monkeypatch.setitem(C.MODEL_PRESETS, "tiny", ModelConfig(context_length=32, n_layer=1, n_head=2, d_model=32))
    monkeypatch.setattr(C.TRAIN_PRESETS["tiny"], "tokens_per_step", 256)
    monkeypatch.setattr(C.TRAIN_PRESETS["tiny"], "eval_interval", 1000)
    monkeypatch.setattr(C.TRAIN_PRESETS["tiny"], "sample_interval", 1000)
    monkeypatch.setattr(C.TRAIN_PRESETS["tiny"], "milestone_every_steps", 1000)
    common = ["--preset", "tiny", "--tokenizer", str(tok_path), "--data", str(data), "--device", "cpu",
              "--micro-batch", "4", "--total-tokens", str(256 * 12)]

    assert pretrain.main(common + ["--out", str(tmp_path / "full")]) == 0
    assert pretrain.main(common + ["--out", str(tmp_path / "split"), "--max-steps", "5"]) == 0
    assert pretrain.main(common + ["--out", str(tmp_path / "split")]) == 0

    def losses(run):
        recs = [json.loads(l) for l in open(tmp_path / run / "log.jsonl")]
        return {r["step"]: r["loss"] for r in recs if "loss" in r}

    full, split = losses("full"), losses("split")
    assert full[10] == pytest.approx(split[10], abs=1e-4)
    a = torch.load(tmp_path / "full" / "final_model.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "split" / "final_model.pt", weights_only=False)["model"]
    for k in a:
        assert torch.allclose(a[k], b[k], atol=1e-5), k
