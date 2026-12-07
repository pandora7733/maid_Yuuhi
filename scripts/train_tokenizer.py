# -*- coding: utf-8 -*-
"""byte-level BPE tokenizer 학습.

각 소스에서 비율대로 문서를 뽑아 tokenizer를 학습합니다.
RAM 보호: 여유 RAM이 TOKENIZER_MIN_FREE_RAM_GB 아래로 떨어지면 입력을 일찍 멈추고 그때까지 본 텍스트로 학습합니다.

실행: python scripts/train_tokenizer.py [--vocab-size 32000] [--sample-chars 100000000]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import psutil  # noqa: E402

from kogpt import config as C  # noqa: E402
from kogpt.data import fetch_unit, iter_unit_docs, list_units  # noqa: E402
from kogpt.text_clean import normalize, passes_filter  # noqa: E402
from kogpt.tokenizer import build_empty_tokenizer, make_trainer, tokenizer_fingerprint  # noqa: E402


def sample_texts(sources: dict, budgets: dict[str, int], cache_dir: Path, min_free_ram_gb: float):
    stats = {}
    for name, src in sources.items():
        budget = budgets[name]
        got = 0
        units = list_units(src)
        if not units:
            print(f"[tokenizer] {name}: 파일 없음, 건너뜀")
            continue
        print(f"[tokenizer] {name}: 최대 {budget:,}자 샘플링")
        stop = False
        for unit in units:
            path = fetch_unit(src, unit, cache_dir)  # prepare_data가 재사용하도록 지우지 않음
            for i, raw in enumerate(iter_unit_docs(src, path)):
                text = normalize(raw)
                if not passes_filter(text, src["min_chars"], src["min_hangul_ratio"]):
                    continue
                yield text
                got += len(text)
                if got >= budget:
                    stop = True
                    break
                if i % 2000 == 0 and psutil.virtual_memory().available / 2**30 < min_free_ram_gb:
                    print(f"\n[tokenizer] 여유 RAM이 {min_free_ram_gb}GB 아래로 떨어져 {name} 샘플링을 일찍 멈춥니다.")
                    stop = True
                    break
            if stop:
                break
        stats[name] = got
        print(f"\n[tokenizer] {name}: {got:,}자 사용")
    sample_texts.stats = stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=C.TOKENIZER_VOCAB_SIZE)
    ap.add_argument("--sample-chars", type=int, default=C.TOKENIZER_SAMPLE_CHARS)
    ap.add_argument("--sources", nargs="*", default=None, help="사용할 소스 이름 (기본: 전부)")
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--cache-dir", default=str(ROOT / "data" / "cache"))
    args = ap.parse_args(argv)

    if args.vocab_size > 65535:
        raise SystemExit("vocab-size는 65,535 이하여야 합니다 (uint16 저장).")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} 가 이미 있습니다. tokenizer를 바꾸면 기존 token 데이터·checkpoint를 쓸 수 없습니다.\n"
                         "정말 다시 만들려면 파일을 직접 지운 뒤 실행하세요.")

    names = args.sources or list(C.DATA_SOURCES)
    # 원본이 없는 소스(예: 대화 말뭉치를 아직 안 넣은 경우)는 빼고, 그 몫을 나머지 소스에 나눠 줌
    names = [n for n in names if list_units(C.DATA_SOURCES[n])]
    if not names:
        raise SystemExit("사용할 수 있는 원본 데이터가 없습니다.")
    print(f"[tokenizer] 사용할 소스: {names}")
    sources = {n: C.DATA_SOURCES[n] for n in names}
    # 학습 mix 비율에 맞춰 글자 예산을 나눔 (대화 소스는 최소 20% 보장: 구어체 token이 잘 만들어지도록)
    mix = C.TRAIN_PRESETS["small120m"].mix
    w = {n: mix.get(n, 0.1) for n in names}
    if "dialog_local" in w:
        w["dialog_local"] = max(w["dialog_local"], 0.2)
    tot = sum(w.values())
    budgets = {n: int(args.sample_chars * w[n] / tot) for n in names}

    tok = build_empty_tokenizer()
    trainer = make_trainer(args.vocab_size)
    t0 = time.time()
    tok.train_from_iterator(
        sample_texts(sources, budgets, Path(args.cache_dir), C.TOKENIZER_MIN_FREE_RAM_GB), trainer=trainer)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))

    print(f"\n완료: {out}  (vocab {tok.get_vocab_size():,}, {time.time() - t0:.0f}초, "
          f"fingerprint {tokenizer_fingerprint(out)})")
    print(f"사용한 글자 수: {getattr(sample_texts, 'stats', {})}")
    for s in ["주인님~ 오늘도 수고하셨어요 ♡", "ㅋㅋㅋㅋ 진짜 웃겨 ㅠㅠ", "대한민국의 수도는 서울이다."]:
        enc = tok.encode(s)
        print(f"  {s!r} → {len(enc.ids)} tokens: {[tok.decode([i]) for i in enc.ids]}")


if __name__ == "__main__":
    main()
