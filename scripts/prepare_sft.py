# -*- coding: utf-8 -*-
"""합성한 SFT 대화(jsonl)를 학습용 token 파일로 바꿉니다.

    python scripts/prepare_sft.py                                  # data/sft/synth → data/sft/tokens
    python scripts/prepare_sft.py --inputs data/sft/synth data/sft/extra --out data/sft/tokens

출력 (data/sft/tokens/)
  train.npz, val.npz : ids(uint16, 이어 붙인 token), mask(uint8, 1 = 학습 정답), offsets(int64, 대화 경계)
  meta.json          : 대화 수, token 수, 길이 분포, tokenizer 지문
검증용은 대화 내용 해시로 5%를 떼어 둡니다(다시 돌려도 같은 대화가 val로 감).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kogpt.chat_format import ChatTokenizer  # noqa: E402
from kogpt.config import ModelConfig  # noqa: E402
from kogpt.data import atomic_write_json  # noqa: E402
from kogpt.tokenizer import load_tokenizer, tokenizer_fingerprint  # noqa: E402


def read_dialogs(paths: list[Path]) -> list[dict]:
    out, seen = [], set()
    for d in paths:
        f = d / "dialogs.jsonl" if d.is_dir() else d
        if not f.exists():
            print(f"[건너뜀] {f} 없음")
            continue
        n = 0
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                key = r.get("key") or json.dumps(r["messages"], ensure_ascii=False)
                if key in seen:
                    continue
                seen.add(key)
                out.append(r)
                n += 1
        print(f"[입력] {f}: {n:,}개")
    return out


def is_val(r: dict, val_per_mille: int) -> bool:
    key = r.get("key") or json.dumps(r["messages"], ensure_ascii=False)
    return zlib.crc32(key.encode("utf-8")) % 1000 < val_per_mille


def save_split(path: Path, seqs: list[tuple[list[int], list[int]]]) -> None:
    lens = np.array([len(s[0]) for s in seqs], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    ids = np.fromiter((t for s in seqs for t in s[0]), dtype=np.uint16, count=int(lens.sum()))
    mask = np.fromiter((t for s in seqs for t in s[1]), dtype=np.uint8, count=int(lens.sum()))
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, ids=ids, mask=mask, offsets=offsets)
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", default=["data/sft/synth"])
    ap.add_argument("--out", default="data/sft/tokens")
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--context-length", type=int, default=ModelConfig().context_length)
    ap.add_argument("--val-per-mille", type=int, default=50, help="검증용 비율(천분율). 50 = 5%%")
    args = ap.parse_args(argv)

    tok = load_tokenizer(args.tokenizer)
    ct = ChatTokenizer(tok)
    dialogs = read_dialogs([Path(p) for p in args.inputs])
    if not dialogs:
        print("[중단] 대화가 없습니다.")
        return 1

    max_len = args.context_length + 1  # 입력 x = ids[:-1]이 context 길이를 넘지 않게
    splits: dict[str, list] = {"train": [], "val": []}
    n_trunc = n_skip = 0
    for r in dialogs:
        enc = ct.encode_dialog(r.get("system"), r["messages"], max_len)
        if enc is None:
            n_skip += 1
            continue
        ids, mask, dropped = enc
        n_trunc += dropped > 0
        splits["val" if is_val(r, args.val_per_mille) else "train"].append((ids, mask))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"tokenizer_fp": tokenizer_fingerprint(args.tokenizer), "tokenizer_vocab": tok.get_vocab_size(),
            "context_length": args.context_length, "inputs": args.inputs,
            "skipped_too_long": n_skip, "truncated": n_trunc}
    for name, seqs in splits.items():
        if not seqs:
            print(f"[경고] {name} 대화가 0개입니다.")
            continue
        save_split(out / f"{name}.npz", seqs)
        lens = np.array([len(s[0]) for s in seqs])
        n_tgt = sum(sum(s[1]) for s in seqs)
        meta[name] = {"dialogs": len(seqs), "tokens": int(lens.sum()), "target_tokens": int(n_tgt),
                      "len_mean": round(float(lens.mean()), 1), "len_p50": int(np.percentile(lens, 50)),
                      "len_p95": int(np.percentile(lens, 95)), "len_max": int(lens.max())}
        print(f"[{name}] 대화 {len(seqs):,}개 | token {lens.sum():,} (학습 정답 {n_tgt:,}, {n_tgt / lens.sum():.0%}) | "
              f"길이 평균 {lens.mean():.0f}, 중앙 {np.percentile(lens, 50):.0f}, 95% {np.percentile(lens, 95):.0f}, "
              f"최대 {lens.max()}")
    atomic_write_json(out / "meta.json", meta)
    print(f"[완료] {out} (잘라 낸 대화 {n_trunc}, 너무 길어 뺀 대화 {n_skip})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
