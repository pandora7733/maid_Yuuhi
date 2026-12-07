# -*- coding: utf-8 -*-
"""학습된 모델로 텍스트 이어 쓰기.

실행 예
  python scripts/generate.py --ckpt runs/pretrain/latest.pt --prompt "오늘 하루는"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from kogpt.checkpoint import load_checkpoint  # noqa: E402
from kogpt.config import ModelConfig  # noqa: E402
from kogpt.model import GPT  # noqa: E402
from kogpt.tokenizer import EOT, load_tokenizer, special_id, tokenizer_fingerprint  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--prompt", default="오늘 하루는")
    ap.add_argument("--n", type=int, default=3, help="생성할 개수")
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    ck = load_checkpoint(Path(args.ckpt))
    tok = load_tokenizer(args.tokenizer)
    if ck.get("tokenizer_fp") != tokenizer_fingerprint(args.tokenizer):
        print("[주의] checkpoint를 만들 때와 다른 tokenizer입니다. 출력이 깨질 수 있습니다.")
    model = GPT(ModelConfig(**ck["model_cfg"])).to(args.device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"step {ck.get('step')} / {ck.get('tokens_seen', 0) / 1e6:.0f}M tokens 학습된 모델\n")

    ids = torch.tensor([tok.encode(args.prompt).ids], device=args.device)
    for i in range(args.n):
        out = model.generate(ids, args.max_new_tokens, args.temperature, args.top_k, args.top_p,
                             args.repetition_penalty, stop_ids={special_id(tok, EOT)},
                             valid_vocab=tok.get_vocab_size())
        print(f"--- {i + 1} ---\n{tok.decode(out[0].tolist())}\n")


if __name__ == "__main__":
    main()
