# -*- coding: utf-8 -*-
"""DPO 1단계: SFT 모델이 같은 대화에 답장 후보 k개를 씁니다 (GPU, API 안 씀).

    python scripts/dpo_sample.py                                     # runs/sft_v2/best_model.pt, 2,000개 프롬프트 × 4
    python scripts/dpo_sample.py --ckpt runs/sft_v1/best_model.pt --n-prompts 300

프롬프트(답장 직전까지의 대화)는 두 곳에서 모읍니다.
  1. 합성 대화에서 무작위 지점까지 자른 것: 실제 대화 분포. 경계·돌봄 분류는 2배 자주 뽑음(약한 유형)
  2. kogpt/dpo_probes.py의 고정 질문: 점검에서 틀린 유형을 확실히 포함 (--probe-repeat번씩)
후보마다 자동 규칙 검사(kogpt/reply_check.py) 결과를 함께 저장합니다. 위반 후보는 채점 때 자동으로 '나쁜 답'이 됩니다.
출력: data/dpo/candidates.jsonl (한 줄 = 프롬프트 하나). 중간에 끊겨도 같은 명령으로 이어서 합니다.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

from chat import load_model  # noqa: E402
from kogpt.dpo_probes import PROBES  # noqa: E402
from kogpt.reply_check import check_reply  # noqa: E402
from kogpt.sampling import sample_k  # noqa: E402

WEAK_CATEGORIES = {"경계": 2.0, "돌봄": 2.0}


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


def build_prompts(inputs: list[Path], n: int, probe_repeat: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pool = []
    for d in inputs:
        for r in read_jsonl(d / "dialogs.jsonl" if d.is_dir() else d):
            w = WEAK_CATEGORIES.get(r.get("seed", {}).get("category"), 1.0)
            pool.append((w, d.name, r))
    probes = []
    for i, (cat, system, turns) in enumerate(PROBES):
        msgs = [{"role": "user" if j % 2 == 0 else "assistant", "content": t} for j, t in enumerate(turns)]
        for rep in range(probe_repeat):
            probes.append({"id": f"probe{i:03d}-{rep}", "source": "probe", "category": cat,
                           "system": system, "messages": msgs})
    n_dialog = max(0, n - len(probes))
    out = []
    if pool and n_dialog:
        picks = rng.choices(pool, weights=[p[0] for p in pool], k=n_dialog * 2)
        seen = set()
        for _, src, r in picks:
            msgs = r["messages"]
            user_turns = [i for i, m in enumerate(msgs) if m["role"] == "user"]
            cut = rng.choice(user_turns)
            pid = f"{src}-{r['id']}-t{cut}"
            if pid in seen:
                continue
            seen.add(pid)
            out.append({"id": pid, "source": src, "category": r.get("seed", {}).get("category"),
                        "situation": r.get("seed", {}).get("situation"), "system": r.get("system"),
                        "messages": msgs[:cut + 1]})
            if len(out) >= n_dialog:
                break
    out += probes
    rng.shuffle(out)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "sft_v2" / "best_model.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--inputs", nargs="+", default=["data/sft/synth", "data/sft/synth2", "data/sft/synth_boost"])
    ap.add_argument("--out", default="data/dpo/candidates.jsonl")
    ap.add_argument("--n-prompts", type=int, default=2000)
    ap.add_argument("--probe-repeat", type=int, default=4, help="고정 질문 하나를 몇 번 넣을지 (매번 다른 후보가 나옴)")
    ap.add_argument("--k", type=int, default=4, help="프롬프트당 후보 수")
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=1.0, help="후보끼리 달라야 비교가 되므로 채팅(0.7)보다 높게")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if not Path(args.ckpt).exists():
        print(f"[중단] {args.ckpt}이 없습니다.")
        return 1
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    model, ct, vv = load_model(args.ckpt, args.tokenizer, device)
    prompts = build_prompts([Path(p) for p in args.inputs if Path(p).exists()], args.n_prompts,
                            args.probe_repeat, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in read_jsonl(out)}
    todo = [p for p in prompts if p["id"] not in done]
    print(f"[후보 생성] {Path(args.ckpt)} | 프롬프트 {len(prompts):,}개 (이미 {len(done):,}개 완료) × 후보 {args.k}개 → {out}",
          flush=True)
    ctx = model.cfg.context_length
    t0 = time.time()
    n_flag = n_cand = 0
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    with open(out, "a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            prompt = ct.build_prompt(p["system"], p["messages"], ctx - args.max_new_tokens)
            with amp:
                res = sample_k(model, prompt, args.k, args.max_new_tokens, {ct.end, ct.eot}, args.temperature,
                               args.top_p, args.repetition_penalty, vv, device)
            cands = []
            for ids, finished in res:
                text = "\n".join(b.strip() for b in ct.decode(ids).split("\n") if b.strip())
                flag = check_reply(text, finished)
                cands.append({"text": text, "finished": finished, "flag": flag})
                n_cand += 1
                n_flag += flag is not None
            f.write(json.dumps({**p, "policy": str(args.ckpt), "candidates": cands}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[진행] {len(done) + i:,}/{len(prompts):,} | 규칙 위반 후보 {n_flag / max(1, n_cand):.0%} | "
                      f"{i / el:.1f}개/초 | 남은 시간 {(len(todo) - i) / (i / el) / 60:.1f}분", flush=True)
    print(f"[완료] {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
