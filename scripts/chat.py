# -*- coding: utf-8 -*-
"""유우히와 대화하기 (터미널).

    python scripts/chat.py                                   # runs/sft/best_model.pt
    python scripts/chat.py --ckpt runs/dpo/best_model.pt
    python scripts/chat.py --once "나 왔어"                   # 한 번만 묻고 끝냄 (시험용)

명령: /reset 대화 기록 지우기, /quit 끝내기
system 줄("오늘: 금요일 저녁.")은 컴퓨터의 현재 요일·시각으로 자동으로 만듭니다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:  # 터미널 입력 편집을 readline이 맡게 함: 한글을 지울 때 글자 단위로 지워짐
    import readline  # noqa: F401
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from kogpt.chat_format import ChatTokenizer, sanitize, system_line_now  # noqa: E402
from kogpt.checkpoint import load_checkpoint  # noqa: E402
from kogpt.config import ModelConfig  # noqa: E402
from kogpt.model import GPT  # noqa: E402
from kogpt.tokenizer import load_tokenizer, tokenizer_fingerprint  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from sft import reply  # noqa: E402


def load_model(ckpt: str, tokenizer: str, device: torch.device) -> tuple[GPT, ChatTokenizer, int]:
    ck = load_checkpoint(Path(ckpt))
    tok = load_tokenizer(tokenizer)
    if ck.get("tokenizer_fp") != tokenizer_fingerprint(tokenizer):
        print("[주의] checkpoint를 만들 때와 다른 tokenizer입니다. 출력이 깨질 수 있습니다.")
    cfg = dict(ck["model_cfg"], dropout=0.0)
    model = GPT(ModelConfig(**cfg))
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    return model, ChatTokenizer(tok), tok.get_vocab_size()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(ROOT / "runs" / "sft" / "best_model.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--once", default=None, help="이 말 하나에만 답하고 끝냄")
    ap.add_argument("--system", default=None, help="system 줄 직접 지정 (기본: 현재 요일·시간대)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if not Path(args.ckpt).exists():
        print(f"[중단] {args.ckpt}이 없습니다. SFT(scripts/sft.py)를 먼저 끝내세요.")
        return 1
    gen = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
               repetition_penalty=args.repetition_penalty)
    if Path(args.ckpt).is_dir():  # 비교 실험의 Gemma 모델 (HF 형식 폴더, 예: runs/gemma1b_sft/best)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from kogpt.gemma_chat import GemmaChat, gemma_reply
        gc = GemmaChat(AutoTokenizer.from_pretrained(args.ckpt))
        model = AutoModelForCausalLM.from_pretrained(args.ckpt, dtype=torch.bfloat16).to(device).eval()

        def answer(history: list[dict]) -> str:
            return gemma_reply(model, gc, args.system or system_line_now(), history, device, **gen)
    else:
        model, ct, valid_vocab = load_model(args.ckpt, args.tokenizer, device)

        def answer(history: list[dict]) -> str:
            system = args.system or system_line_now()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                return reply(model, ct, system, history, device, valid_vocab=valid_vocab, **gen)

    def show(text: str) -> None:
        for b in (text.split("\n") if text else ["(말 없음)"]):
            print(f"유우히: {b}", flush=True)

    if args.once is not None:
        show(answer([{"role": "user", "content": sanitize(args.once)}]))
        return 0

    print(f"[{Path(args.ckpt).name}] {args.system or system_line_now()}  (/reset 기록 지우기, /quit 끝내기)\n")
    history: list[dict] = []
    while True:
        try:
            line = input("나: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        except UnicodeDecodeError:
            print("(입력이 깨졌어요. 한 번 더 입력해 주세요)\n")
            continue
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return 0
        if line == "/reset":
            history = []
            print("(대화 기록을 지웠습니다)\n")
            continue
        history.append({"role": "user", "content": sanitize(line)})
        text = answer(history)
        history.append({"role": "assistant", "content": text})
        show(text)
        print()


if __name__ == "__main__":
    sys.exit(main())
