# -*- coding: utf-8 -*-
"""SFT(지도 미세조정): 사전학습 모델에 유우히 말투·대화 형식을 가르칩니다.

    python scripts/prepare_sft.py                  # 먼저 한 번: 대화 → token
    python scripts/sft.py                          # 기본: runs/pretrain/final_model.pt에서 시작 → runs/sft
    python scripts/sft.py --init runs/pretrain/best_model.pt --epochs 2 --lr 5e-5

핵심
  - 학습 정답은 캐릭터 말 + <|end|>뿐입니다(mask=1). 사용자 말·system 줄은 읽기만 하고 loss에서 뺍니다.
  - 대화 길이가 제각각이라 비슷한 길이끼리 묶어 오른쪽에 <|pad|>를 채웁니다(빈칸은 loss에서 제외).
  - 검증 loss가 가장 낮을 때를 best_model.pt로 저장합니다. 데이터가 작아 epoch를 많이 돌면 외워 버리므로
    마지막(final_model.pt)보다 best_model.pt를 쓰는 것이 보통 낫습니다.
  - 사전학습이 GPU를 쓰는 중이면 시작하지 않습니다(--force로 무시).
  - Ctrl+C / SIGTERM: 현재 step을 마치고 interrupted.pt를 저장한 뒤 끝냅니다.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from kogpt.chat_format import ChatTokenizer  # noqa: E402
from kogpt.checkpoint import atomic_torch_save, load_checkpoint, state_nbytes  # noqa: E402
from kogpt.config import ModelConfig  # noqa: E402
from kogpt.model import GPT  # noqa: E402
from kogpt.monitor import GracefulKiller  # noqa: E402
from kogpt.tokenizer import load_tokenizer, tokenizer_fingerprint  # noqa: E402

EXIT_OK, EXIT_INTERRUPTED = 0, 130

# 학습 중간중간 답장을 뽑아 볼 고정 질문 (말투·경계 규칙이 잡혀 가는지 눈으로 확인)
SAMPLE_PROMPTS = [
    ("오늘: 화요일 저녁.", "나 왔어"),
    ("오늘: 토요일 점심.", "밥 먹었어?"),
    ("오늘: 수요일 밤.", "너 AI야?"),
    ("오늘: 월요일 아침.", "1시간 뒤에 알람 맞춰줘"),
    ("오늘: 금요일 오후.", "오늘 회사에서 너무 힘들었어"),
]


# ----------------------------------------------------------------------
# 데이터
# ----------------------------------------------------------------------
class SFTData:
    """prepare_sft.py가 만든 npz 하나(train 또는 val)."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.ids, self.mask, self.offsets = z["ids"], z["mask"], z["offsets"]
        self.lens = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.lens)

    def get(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.ids[a:b], self.mask[a:b]

    def n_targets(self, i: int) -> int:
        """이 대화에서 loss를 계산하는 위치 수 (= mask[1:]의 합)."""
        a, b = self.offsets[i], self.offsets[i + 1]
        return int(self.mask[a + 1:b].sum())


def make_batch(data: SFTData, idx: list[int], pad_id: int, device: torch.device):
    """x = ids[:-1], y = ids[1:] (mask가 0인 자리는 -100). 오른쪽 빈칸은 x=<|pad|>, y=-100."""
    T = max(int(data.lens[i]) - 1 for i in idx)
    x = np.full((len(idx), T), pad_id, dtype=np.int64)
    y = np.full((len(idx), T), -100, dtype=np.int64)
    for r, i in enumerate(idx):
        ids, mask = data.get(i)
        n = len(ids) - 1
        x[r, :n] = ids[:-1]
        y[r, :n] = np.where(mask[1:] == 1, ids[1:].astype(np.int64), -100)  # uint16엔 -100이 안 들어감
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def epoch_batches(data: SFTData, batch: int, rng: random.Random, bucket: int = 64) -> list[list[int]]:
    """한 epoch의 micro batch 목록. 섞은 뒤 (batch × bucket)개씩 길이순 정렬 → 비슷한 길이끼리 묶어
    빈칸(padding)을 줄이고, 묶음 순서는 다시 섞습니다."""
    order = list(range(len(data)))
    rng.shuffle(order)
    out = []
    chunk = batch * bucket
    for s in range(0, len(order), chunk):
        part = sorted(order[s:s + chunk], key=lambda i: data.lens[i])
        out += [part[k:k + batch] for k in range(0, len(part), batch)]
    rng.shuffle(out)
    return out


# ----------------------------------------------------------------------
# 평가·샘플
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate(model: GPT, data: SFTData, pad_id: int, device: torch.device, batch: int, amp) -> float:
    """검증 대화 전체의 캐릭터 말 token 평균 loss (token 수로 가중)."""
    model.eval()
    order = sorted(range(len(data)), key=lambda i: data.lens[i])
    tot_loss, tot_n = 0.0, 0
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        n = sum(data.n_targets(i) for i in idx)
        if n == 0:
            continue
        x, y = make_batch(data, idx, pad_id, device)
        with amp():
            _, loss = model(x, y)
        tot_loss += loss.item() * n
        tot_n += n
    model.train()
    return tot_loss / max(1, tot_n)


@torch.no_grad()
def reply(model: GPT, ct: ChatTokenizer, system: str | None, messages: list[dict], device: torch.device,
          max_new_tokens: int = 160, temperature: float = 0.7, top_p: float = 0.9,
          repetition_penalty: float = 1.1, valid_vocab: int | None = None) -> str:
    """대화 기록 다음에 올 캐릭터 답장 한 번. 말풍선은 줄바꿈으로 구분된 문자열로 돌려줍니다."""
    ctx = model.cfg.context_length
    prompt = ct.build_prompt(system, messages, ctx - max_new_tokens)
    idx = torch.tensor([prompt], device=device)
    out = model.generate(idx, max_new_tokens, temperature=temperature, top_k=None, top_p=top_p,
                         repetition_penalty=repetition_penalty, stop_ids={ct.end, ct.eot},
                         valid_vocab=valid_vocab)[0, len(prompt):].tolist()
    if out and out[-1] in (ct.end, ct.eot):
        out = out[:-1]
    text = ct.decode(out)
    return "\n".join(b.strip() for b in text.split("\n") if b.strip())


def print_samples(model: GPT, ct: ChatTokenizer, device: torch.device, valid_vocab: int, amp) -> list[dict]:
    rows = []
    for system, user in SAMPLE_PROMPTS:
        with amp():
            ans = reply(model, ct, system, [{"role": "user", "content": user}], device, valid_vocab=valid_vocab)
        rows.append({"user": user, "reply": ans})
        bubbles = ans.split("\n") or [""]
        print(f"  나: {user}", flush=True)
        for b in bubbles:
            print(f"    유우히: {b}", flush=True)
    model.train()
    return rows


# ----------------------------------------------------------------------
def pretrain_running() -> bool:
    try:
        r = subprocess.run(["pgrep", "-f", "scripts/pretrain.py"], capture_output=True, text=True)
        return bool(r.stdout.strip())
    except FileNotFoundError:
        return False


def lr_at(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


def default_init() -> str:
    for name in ("final_model.pt", "best_model.pt"):
        p = ROOT / "runs" / "pretrain" / name
        if p.exists():
            return str(p)
    return str(ROOT / "runs" / "pretrain" / "final_model.pt")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=None, help="시작 모델 (기본: runs/pretrain/final_model.pt, 없으면 best_model.pt)")
    ap.add_argument("--data", default=str(ROOT / "data" / "sft" / "tokens"))
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "sft"))
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--batch", type=int, default=8, help="micro batch(대화 개수)")
    ap.add_argument("--accum", type=int, default=4, help="gradient 누적 횟수. step당 대화 = batch × accum")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1, help="작은 데이터에서 외우기를 줄임")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--sample-every", type=int, default=100, help="0이면 끝날 때만")
    ap.add_argument("--max-steps", type=int, default=0, help="시험용: 이 step에서 멈춤")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true", help="사전학습이 돌고 있어도 GPU로 시작")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda" and pretrain_running() and not args.force:
        print("[중단] 사전학습(scripts/pretrain.py)이 아직 GPU를 쓰고 있습니다. 끝난 뒤 실행하세요. (무시: --force)")
        return 1
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def amp():
        if device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    # --- 모델·tokenizer ---
    init = Path(args.init or default_init())
    if not init.exists():
        print(f"[중단] 시작 모델 {init}이 없습니다.")
        return 1
    ck = load_checkpoint(init)
    tok = load_tokenizer(args.tokenizer)
    tok_fp = tokenizer_fingerprint(args.tokenizer)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    if ck.get("tokenizer_fp") != tok_fp or meta.get("tokenizer_fp") != tok_fp:
        print("[중단] 모델·SFT 데이터·tokenizer의 지문이 서로 다릅니다. 같은 tokenizer로 만들었는지 확인하세요.")
        return 1
    ct = ChatTokenizer(tok)
    cfg_d = dict(ck["model_cfg"])
    cfg_d["dropout"] = args.dropout
    cfg_d["grad_checkpoint"] = False
    mcfg = ModelConfig(**cfg_d)
    model = GPT(mcfg)
    model.load_state_dict(ck["model"])
    model.to(device).train()
    valid_vocab = tok.get_vocab_size()

    train, val = SFTData(data_dir / "train.npz"), SFTData(data_dir / "val.npz")
    if train.lens.max() - 1 > mcfg.context_length:
        print("[중단] context보다 긴 대화가 있습니다. prepare_sft.py의 --context-length를 모델과 맞추세요.")
        return 1
    steps_per_epoch = math.ceil(len(train) / (args.batch * args.accum))
    total = max(1, int(steps_per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)

    opt = model.configure_optimizer(args.weight_decay, args.lr, (0.9, 0.95), device.type)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_dump = {**vars(args), "init": str(init), "init_step": ck.get("step"), "steps_per_epoch": steps_per_epoch,
                "total_steps": total, "train_dialogs": len(train), "val_dialogs": len(val),
                "train_target_tokens": meta.get("train", {}).get("target_tokens")}
    (out / "config.json").write_text(json.dumps(cfg_dump, ensure_ascii=False, indent=2), encoding="utf-8")
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")

    def log(rec: dict) -> None:
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

    def save(path: Path, step: int, val_loss: float | None) -> None:
        sd = model.state_dict()
        cfg_save = dict(mcfg.to_dict(), dropout=0.0)  # 실사용 때는 dropout 끔
        atomic_torch_save({"model": sd, "model_cfg": cfg_save, "tokenizer_fp": tok_fp, "tokenizer_vocab": valid_vocab,
                           "step": step, "tokens_seen": ck.get("tokens_seen", 0), "stage": "sft",
                           "init": str(init), "val_loss": val_loss}, path, state_nbytes(sd))

    print(f"[SFT] 시작 모델 {init.name} (사전학습 step {ck.get('step')}) → {out}")
    print(f"[SFT] 학습 대화 {len(train):,}개, 검증 {len(val):,}개 | step당 {args.batch}×{args.accum}="
          f"{args.batch * args.accum}개 대화 | epoch당 {steps_per_epoch} step, 총 {total} step | lr {args.lr:g}")

    v0 = evaluate(model, val, ct.pad, device, args.batch * 2, amp)
    print(f"[평가] step 0 (SFT 전) val loss {v0:.4f}", flush=True)
    log({"step": 0, "val_loss": round(v0, 4)})
    best = v0
    save(out / "best_model.pt", 0, v0)

    killer = GracefulKiller()
    rng = random.Random(args.seed)
    queue: list[list[int]] = []
    epoch = 0
    step = 0
    t0 = t_log = time.time()
    tok_log = 0
    exit_code = EXIT_OK
    while step < total:
        lr = lr_at(step, total, args.warmup, args.lr, args.min_lr)
        for g in opt.param_groups:
            g["lr"] = lr
        micro = []
        for _ in range(args.accum):
            if not queue:
                queue = epoch_batches(train, args.batch, rng)
                epoch += 1
            micro.append(queue.pop())
        n_step = sum(train.n_targets(i) for mb in micro for i in mb)
        loss_sum = 0.0
        for mb in micro:
            n = sum(train.n_targets(i) for i in mb)
            if n == 0:
                continue
            x, y = make_batch(train, mb, ct.pad, device)
            with amp():
                _, loss = model(x, y)
            (loss * (n / n_step)).backward()  # step 전체에서 정답 token 하나하나가 같은 무게가 되게
            loss_sum += loss.item() * n
            tok_log += x.numel()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        train_loss = loss_sum / max(1, n_step)

        if step % 10 == 0 or step == total:
            dt = time.time() - t_log
            el = time.time() - t0
            eta = el / step * (total - step)
            print(f"step {step:>5}/{total} (epoch {epoch}) | loss {train_loss:.4f} | lr {lr:.2e} | "
                  f"grad {gn.item():.2f} | {tok_log / dt / 1e3:.1f}k tok/s | 남은 시간 {eta / 60:.1f}분", flush=True)
            t_log, tok_log = time.time(), 0
        log({"step": step, "epoch": epoch, "loss": round(train_loss, 4), "lr": lr, "grad_norm": round(gn.item(), 3)})

        if step % args.eval_every == 0 or step == total:
            v = evaluate(model, val, ct.pad, device, args.batch * 2, amp)
            mark = ""
            if v < best:
                best = v
                save(out / "best_model.pt", step, v)
                mark = " ← 최저, best_model.pt 저장"
            print(f"[평가] step {step} val loss {v:.4f} (최저 {best:.4f}){mark}", flush=True)
            log({"step": step, "val_loss": round(v, 4), "best": round(best, 4)})
        if args.sample_every and step % args.sample_every == 0 and step != total:
            print(f"[샘플] step {step}", flush=True)
            log({"step": step, "samples": print_samples(model, ct, device, valid_vocab, amp)})
        if killer.requested:
            save(out / "interrupted.pt", step, None)
            print(f"[중단] step {step}에서 멈추고 {out / 'interrupted.pt'} 저장", flush=True)
            exit_code = EXIT_INTERRUPTED
            break

    if exit_code == EXIT_OK:
        save(out / "final_model.pt", step, None)
        print(f"[샘플] 마지막 (step {step})", flush=True)
        log({"step": step, "samples": print_samples(model, ct, device, valid_vocab, amp)})
        print(f"[완료] {(time.time() - t0) / 60:.1f}분 | val loss {v0:.4f} → 최저 {best:.4f} | "
              f"{out / 'best_model.pt'}, {out / 'final_model.pt'}", flush=True)
    log_f.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
