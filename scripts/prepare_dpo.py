# -*- coding: utf-8 -*-
"""DPO 3단계: 채점 결과로 (좋은 답, 나쁜 답) 쌍을 만들고 token으로 바꿉니다.

    python scripts/prepare_dpo.py            # data/dpo/candidates.jsonl + judged.jsonl → data/dpo/tokens/

쌍을 고르는 규칙 (프롬프트 하나당 쌍 하나)
  - 좋은 답: 후보 중 최고점이 --keep-best(기본 8) 이상이면 그 후보(모델 자신의 좋은 답),
             아니면 교사의 모범 답(자동 규칙 검사 통과 시). 모범 답도 없으면 최고점이 --min-chosen(7) 이상일 때만 후보.
  - 나쁜 답: 최저점 후보.
  - 점수 차이(모범 답은 10점으로 계산)가 --min-gap(3)보다 작으면 버림: 비슷한 답끼리는 배울 게 없음.
출력: train.npz / val.npz (prompt·chosen·rejected token을 이어 붙이고 경계는 *_off), meta.json(통계)
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kogpt.chat_format import ChatTokenizer  # noqa: E402
from kogpt.config import ModelConfig  # noqa: E402
from kogpt.data import atomic_write_json  # noqa: E402
from kogpt.tokenizer import load_tokenizer, tokenizer_fingerprint  # noqa: E402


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


def choose_pair(cands: list[dict], judged: dict, keep_best: int, min_chosen: int,
                min_gap: int) -> tuple[str, str, dict] | None:
    """(좋은 답, 나쁜 답, 정보) 또는 None."""
    scores = judged["scores"]
    best = max(range(len(scores)), key=lambda i: scores[i])
    worst = min(range(len(scores)), key=lambda i: scores[i])
    ideal_ok = judged.get("ideal") and judged.get("ideal_flag") is None
    if scores[best] >= keep_best:
        chosen, c_score, src = cands[best]["text"], scores[best], "후보"
    elif ideal_ok:
        chosen, c_score, src = judged["ideal"], 10, "모범 답"
    elif scores[best] >= min_chosen:
        chosen, c_score, src = cands[best]["text"], scores[best], "후보"
    else:
        return None
    rejected = cands[worst]["text"]
    if c_score - scores[worst] < min_gap:
        return None
    if chosen.strip() == rejected.strip():
        return None
    return chosen, rejected, {"src": src, "chosen_score": c_score, "rejected_score": scores[worst],
                              "rejected_flag": cands[worst].get("flag")}


def save_split(path: Path, rows: list[tuple[list[int], list[int], list[int]]]) -> None:
    arrs = {}
    for k, name in enumerate(("prompt", "chosen", "rejected")):
        lens = np.array([len(r[k]) for r in rows], dtype=np.int64)
        arrs[name] = np.fromiter((t for r in rows for t in r[k]), dtype=np.uint16, count=int(lens.sum()))
        arrs[name + "_off"] = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrs)
    tmp.replace(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", default="data/dpo/candidates.jsonl")
    ap.add_argument("--judged", default="data/dpo/judged.jsonl")
    ap.add_argument("--out", default="data/dpo/tokens")
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--context-length", type=int, default=ModelConfig().context_length)
    ap.add_argument("--keep-best", type=int, default=8)
    ap.add_argument("--min-chosen", type=int, default=7)
    ap.add_argument("--min-gap", type=int, default=3)
    ap.add_argument("--val-per-mille", type=int, default=50)
    args = ap.parse_args(argv)

    tok = load_tokenizer(args.tokenizer)
    ct = ChatTokenizer(tok)
    cands = {r["id"]: r for r in read_jsonl(Path(args.candidates))}
    judged = {}
    for r in read_jsonl(Path(args.judged)):
        if "scores" in r:
            judged[r["id"]] = r
    print(f"[입력] 후보 {len(cands):,}개, 채점 {len(judged):,}개")

    splits: dict[str, list] = {"train": [], "val": []}
    stats: Counter = Counter()
    cats: Counter = Counter()
    for pid, j in judged.items():
        rec = cands.get(pid)
        if rec is None or len(j["scores"]) != len(rec["candidates"]):
            stats["후보 없음"] += 1
            continue
        pair = choose_pair(rec["candidates"], j, args.keep_best, args.min_chosen, args.min_gap)
        if pair is None:
            stats["점수 차이 작음/좋은 답 없음"] += 1
            continue
        chosen, rejected, info = pair
        c_ids = ct.text(chosen) + [ct.end]
        r_ids = ct.text(rejected) + [ct.end]
        room = args.context_length + 1 - max(len(c_ids), len(r_ids))
        p_ids = ct.build_prompt(rec.get("system"), rec["messages"], room)
        if len(p_ids) < 2 or p_ids[-1] != ct.assistant:
            stats["너무 긺"] += 1
            continue
        stats["쌍 " + info["src"]] += 1
        if info["rejected_flag"]:
            stats["나쁜 답이 규칙 위반"] += 1
        cats[rec.get("category") or "?"] += 1
        split = "val" if zlib.crc32(pid.encode()) % 1000 < args.val_per_mille else "train"
        splits[split].append((p_ids, c_ids, r_ids))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        if rows:
            save_split(out / f"{name}.npz", rows)
    meta = {"tokenizer_fp": tokenizer_fingerprint(args.tokenizer), "context_length": args.context_length,
            "train_pairs": len(splits["train"]), "val_pairs": len(splits["val"]), "stats": dict(stats),
            "categories": dict(cats.most_common()), "rule": {"keep_best": args.keep_best, "min_chosen": args.min_chosen,
                                                            "min_gap": args.min_gap}}
    atomic_write_json(out / "meta.json", meta)
    print(f"[쌍] 학습 {len(splits['train']):,}개, 검증 {len(splits['val']):,}개 | " + ", ".join(f"{k} {v}" for k, v in stats.items()))
    print("[분류] " + ", ".join(f"{k} {v}" for k, v in cats.most_common()))
    print(f"[완료] {out}")
    return 0 if splits["train"] else 1


if __name__ == "__main__":
    sys.exit(main())
