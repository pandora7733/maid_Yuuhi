# -*- coding: utf-8 -*-
"""DPO 4단계: 선호 쌍으로 SFT 모델을 다듬습니다 (Direct Preference Optimization).

    python scripts/dpo.py                         # runs/sft_v2/best_model.pt + data/dpo/tokens → runs/dpo
    python scripts/dpo.py --beta 0.1 --lr 2e-6 --epochs 2

원리
  같은 대화에 대한 좋은 답(chosen)과 나쁜 답(rejected)이 있을 때,
  학습 중인 모델(policy)이 기준 모델(reference = 시작한 SFT 모델, 고정)보다
  좋은 답의 확률은 더 올리고 나쁜 답의 확률은 더 내리도록 합니다.
      차이 = β × [(log π(좋은 답) − log ref(좋은 답)) − (log π(나쁜 답) − log ref(나쁜 답))]
      loss = −log σ(차이)
  기준 모델과 비교하기 때문에, 이미 잘하던 말투는 크게 흔들지 않고 '어느 쪽이 나은지'만 배웁니다.
  β가 클수록 기준 모델에서 덜 벗어납니다.

  - 기준 모델의 log 확률은 시작할 때 한 번만 계산해 두고 기준 모델은 메모리에서 지웁니다.
  - --sft-weight > 0이면 좋은 답에 SFT loss를 조금 더해 말이 망가지는 것(작은 모델에서 흔함)을 막습니다.
  - 지표: 보상 정확도(좋은 답의 차이가 0보다 큰 비율), 보상 차이(margin). 검증 loss 최저일 때 best_model.pt 저장.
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kogpt.chat_format import ChatTokenizer  # noqa: E402
from kogpt.checkpoint import atomic_torch_save, load_checkpoint, state_nbytes  # noqa: E402
from kogpt.config import ModelConfig  # noqa: E402
from kogpt.dpo_probes import PROBES  # noqa: E402
from kogpt.model import GPT  # noqa: E402
from kogpt.monitor import GracefulKiller  # noqa: E402
from kogpt.tokenizer import load_tokenizer, tokenizer_fingerprint  # noqa: E402
from sft import reply  # noqa: E402

EXIT_OK, EXIT_INTERRUPTED = 0, 130
SAMPLE_CATS = {"위기", "경계-선정", "경계-기능", "공감", "경계-험한말", "기억"}


class DPOData:
    def __init__(self, path: Path):
        z = np.load(path)
        self.a = {k: z[k] for k in z.files}
        self.n = len(self.a["prompt_off"]) - 1

    def __len__(self) -> int:
        return self.n

    def part(self, name: str, i: int) -> np.ndarray:
        off = self.a[name + "_off"]
        return self.a[name][off[i]:off[i + 1]]

    def length(self, i: int) -> int:
        return len(self.part("prompt", i)) + max(len(self.part("chosen", i)), len(self.part("rejected", i)))


def make_batch(data: DPOData, idx: list[int], pad_id: int, device: torch.device):
    """앞 B줄 = 프롬프트+좋은 답, 뒤 B줄 = 프롬프트+나쁜 답. y는 답 부분 token만 남기고 -100."""
    seqs, n_prompt = [], []
    for name in ("chosen", "rejected"):
        for i in idx:
            p = data.part("prompt", i).astype(np.int64)
            seqs.append(np.concatenate([p, data.part(name, i).astype(np.int64)]))
            n_prompt.append(len(p))
    T = max(len(s) for s in seqs) - 1
    x = np.full((len(seqs), T), pad_id, dtype=np.int64)
    y = np.full((len(seqs), T), -100, dtype=np.int64)
    for r, (s, n_p) in enumerate(zip(seqs, n_prompt)):
        n = len(s) - 1
        x[r, :n] = s[:-1]
        y[r, n_p - 1:n] = s[n_p:]  # 위치 t의 출력이 token t+1을 맞힘 → 답의 첫 token은 위치 n_p-1에서
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def seq_logps(model: GPT, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """줄마다 (답 token log 확률의 합, 답 token 수)."""
    logits = model(x)[0]
    mask = (y != -100)
    # 답 token 위치만 골라 float32로 계산: 전체 [줄, 길이, 어휘]를 float로 바꾸면 GPU 메모리가 모자람
    rows = mask.nonzero(as_tuple=True)[0]
    nll = F.cross_entropy(logits[mask].float(), y[mask], reduction="none")
    lp = torch.zeros(y.size(0), device=y.device, dtype=nll.dtype).index_add(0, rows, -nll)
    return lp, mask.sum(-1)


@torch.no_grad()
def ref_logps(model: GPT, data: DPOData, pad_id: int, device: torch.device, batch: int, amp) -> np.ndarray:
    """기준 모델의 (좋은 답, 나쁜 답) log 확률 [n, 2]."""
    model.eval()
    out = np.zeros((len(data), 2), dtype=np.float64)
    order = sorted(range(len(data)), key=data.length)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        x, y = make_batch(data, idx, pad_id, device)
        with amp():
            lp, _ = seq_logps(model, x, y)
        lp = lp.double().cpu().numpy()
        out[idx, 0] = lp[:len(idx)]
        out[idx, 1] = lp[len(idx):]
    return out


def dpo_loss(lp: torch.Tensor, ref: torch.Tensor, n_tok: torch.Tensor, B: int, beta: float, sft_weight: float):
    pc, pr = lp[:B], lp[B:]
    rc, rr = ref[:, 0], ref[:, 1]
    diff = beta * ((pc - rc) - (pr - rr))
    loss = -F.logsigmoid(diff).mean()
    if sft_weight > 0:
        loss = loss + sft_weight * (-(pc / n_tok[:B].clamp(min=1))).mean()
    stats = {"acc": (diff > 0).float().mean().item(), "margin": (diff / beta).mean().item(),
             "chosen_reward": (beta * (pc - rc)).mean().item(), "rejected_reward": (beta * (pr - rr)).mean().item()}
    return loss, stats


@torch.no_grad()
def evaluate(model: GPT, data: DPOData, ref: np.ndarray, pad_id: int, device, batch: int, beta: float, amp) -> dict:
    model.eval()
    tot = {"loss": 0.0, "acc": 0.0, "margin": 0.0}
    n = 0
    for s in range(0, len(data), batch):
        idx = list(range(s, min(len(data), s + batch)))
        x, y = make_batch(data, idx, pad_id, device)
        with amp():
            lp, nt = seq_logps(model, x, y)
        r = torch.from_numpy(ref[idx]).to(device)
        loss, st = dpo_loss(lp.double(), r, nt, len(idx), beta, 0.0)
        tot["loss"] += loss.item() * len(idx)
        tot["acc"] += st["acc"] * len(idx)
        tot["margin"] += st["margin"] * len(idx)
        n += len(idx)
    model.train()
    return {k: v / max(1, n) for k, v in tot.items()}


def print_samples(model: GPT, ct: ChatTokenizer, device, valid_vocab: int, amp) -> list[dict]:
    rows = []
    for cat, system, turns in PROBES:
        if cat not in SAMPLE_CATS:
            continue
        msgs = [{"role": "user" if j % 2 == 0 else "assistant", "content": t} for j, t in enumerate(turns)]
        with amp():
            ans = reply(model, ct, system, msgs, device, valid_vocab=valid_vocab)
        rows.append({"cat": cat, "user": turns[-1], "reply": ans})
        print(f"  [{cat}] 나: {turns[-1]}\n      유우히: " + ans.replace("\n", " / "), flush=True)
    model.train()
    return rows


def lr_at(step: int, total: int, warmup: int, lr: float, min_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * p))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", default=str(ROOT / "runs" / "sft_v2" / "best_model.pt"), help="시작 = 기준 모델 (SFT 결과)")
    ap.add_argument("--data", default=str(ROOT / "data" / "dpo" / "tokens"))
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "dpo"))
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=8, help="micro batch (쌍 개수)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--sft-weight", type=float, default=0.1, help="좋은 답 SFT loss 가중치 (0이면 순수 DPO)")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--sample-every", type=int, default=0, help="0이면 시작·끝에만 샘플")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-samples", action="store_true", help="샘플 출력 생략 (시험용)")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda":
        r = subprocess.run(["pgrep", "-f", "scripts/(pretrain|sft).py"], capture_output=True, text=True)
        if r.stdout.strip():
            print("[중단] 다른 학습이 GPU를 쓰고 있습니다.")
            return 1
        torch.backends.cuda.matmul.allow_tf32 = True
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    def amp():
        if device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return torch.autocast("cpu", enabled=False)

    init = Path(args.init)
    if not init.exists():
        print(f"[중단] 시작 모델 {init}이 없습니다.")
        return 1
    ck = load_checkpoint(init)
    tok = load_tokenizer(args.tokenizer)
    tok_fp = tokenizer_fingerprint(args.tokenizer)
    data_dir = Path(args.data)
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    if ck.get("tokenizer_fp") != tok_fp or meta.get("tokenizer_fp") != tok_fp:
        print("[중단] 모델·DPO 데이터·tokenizer의 지문이 서로 다릅니다.")
        return 1
    ct = ChatTokenizer(tok)
    mcfg = ModelConfig(**dict(ck["model_cfg"], dropout=0.0, grad_checkpoint=False))  # DPO는 dropout 끔(확률 비교가 흔들림)
    model = GPT(mcfg)
    model.load_state_dict(ck["model"])
    model.to(device)
    valid_vocab = tok.get_vocab_size()

    train = DPOData(data_dir / "train.npz")
    val = DPOData(data_dir / "val.npz") if (data_dir / "val.npz").exists() else None
    t0 = time.time()
    ref_train = ref_logps(model, train, ct.pad, device, args.batch * 2, amp)  # 시작 모델 = 기준 모델
    ref_val = ref_logps(model, val, ct.pad, device, args.batch * 2, amp) if val else None
    print(f"[DPO] 기준 모델 log 확률 계산 {time.time() - t0:.0f}초 (학습 {len(train):,}쌍, 검증 {len(val) if val else 0:,}쌍)",
          flush=True)
    model.train()

    steps_per_epoch = math.ceil(len(train) / (args.batch * args.accum))
    total = max(1, int(steps_per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    opt = model.configure_optimizer(args.weight_decay, args.lr, (0.9, 0.95), device.type)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**vars(args), "init_step": ck.get("step"), "total_steps": total,
                                                 "train_pairs": len(train), "val_pairs": len(val) if val else 0,
                                                 "data_meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    log_f = open(out / "log.jsonl", "a", encoding="utf-8")

    def log(rec: dict) -> None:
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

    def save(path: Path, step: int, metrics: dict | None) -> None:
        sd = model.state_dict()
        atomic_torch_save({"model": sd, "model_cfg": mcfg.to_dict(), "tokenizer_fp": tok_fp, "tokenizer_vocab": valid_vocab,
                           "step": step, "tokens_seen": ck.get("tokens_seen", 0), "stage": "dpo", "init": str(init),
                           "beta": args.beta, "val": metrics}, path, state_nbytes(sd))

    print(f"[DPO] 시작 모델 {init} → {out} | step당 {args.batch}×{args.accum}={args.batch * args.accum}쌍, 총 {total} step | "
          f"β {args.beta}, lr {args.lr:g}, SFT 가중치 {args.sft_weight}", flush=True)
    if not args.no_samples:
        print("[샘플] DPO 전", flush=True)
        log({"step": 0, "samples": print_samples(model, ct, device, valid_vocab, amp)})
    best = None
    if val:
        v = evaluate(model, val, ref_val, ct.pad, device, args.batch * 2, args.beta, amp)
        print(f"[평가] step 0 val loss {v['loss']:.4f}, 정확도 {v['acc']:.0%} (시작 = 기준 모델이라 loss≈0.693, 정확도≈0~50%)", flush=True)
        log({"step": 0, "val": v})

    killer = GracefulKiller()
    rng = random.Random(args.seed)
    queue: list[int] = []
    step = 0
    epoch = 0
    exit_code = EXIT_OK
    t0 = time.time()
    while step < total:
        lr = lr_at(step, total, max(1, total // 10), args.lr, args.lr * args.min_lr_frac)
        for g in opt.param_groups:
            g["lr"] = lr
        agg = {"loss": 0.0, "acc": 0.0, "margin": 0.0, "chosen_reward": 0.0, "rejected_reward": 0.0}
        n_pairs = 0
        for _ in range(args.accum):
            if len(queue) < args.batch:
                order = list(range(len(train)))
                rng.shuffle(order)
                queue += order
                epoch += 1
            idx = [queue.pop() for _ in range(args.batch)]
            x, y = make_batch(train, idx, ct.pad, device)
            with amp():
                lp, nt = seq_logps(model, x, y)
            r = torch.from_numpy(ref_train[idx]).to(device)
            loss, st = dpo_loss(lp.double(), r, nt, len(idx), args.beta, args.sft_weight)
            (loss / args.accum).backward()
            agg["loss"] += loss.item() * len(idx)
            for k in st:
                agg[k] += st[k] * len(idx)
            n_pairs += len(idx)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        agg = {k: v / n_pairs for k, v in agg.items()}
        log({"step": step, "epoch": epoch, "lr": lr, "grad_norm": round(gn.item(), 3), **{k: round(v, 4) for k, v in agg.items()}})
        if step % 5 == 0 or step == total:
            el = time.time() - t0
            print(f"step {step:>4}/{total} | loss {agg['loss']:.4f} | 정확도 {agg['acc']:.0%} | 차이 {agg['margin']:+.2f} | "
                  f"좋은 답 {agg['chosen_reward']:+.3f} 나쁜 답 {agg['rejected_reward']:+.3f} | lr {lr:.1e} | "
                  f"남은 시간 {el / step * (total - step) / 60:.1f}분", flush=True)
        if val and (step % args.eval_every == 0 or step == total):
            v = evaluate(model, val, ref_val, ct.pad, device, args.batch * 2, args.beta, amp)
            mark = ""
            if best is None or v["loss"] < best:
                best = v["loss"]
                save(out / "best_model.pt", step, v)
                mark = " ← 최저, best_model.pt 저장"
            print(f"[평가] step {step} val loss {v['loss']:.4f}, 정확도 {v['acc']:.0%}, 차이 {v['margin']:+.2f}{mark}", flush=True)
            log({"step": step, "val": v})
        if args.sample_every and step % args.sample_every == 0 and step != total and not args.no_samples:
            print(f"[샘플] step {step}", flush=True)
            log({"step": step, "samples": print_samples(model, ct, device, valid_vocab, amp)})
        if killer.requested:
            save(out / "interrupted.pt", step, None)
            print(f"[중단] step {step}에서 멈추고 interrupted.pt 저장", flush=True)
            exit_code = EXIT_INTERRUPTED
            break

    if exit_code == EXIT_OK:
        save(out / "final_model.pt", step, None)
        if not val:
            save(out / "best_model.pt", step, None)
        if not args.no_samples:
            print(f"[샘플] 마지막 (step {step})", flush=True)
            log({"step": step, "samples": print_samples(model, ct, device, valid_vocab, amp)})
        print(f"[완료] {(time.time() - t0) / 60:.1f}분 | {out / 'best_model.pt'}, {out / 'final_model.pt'}", flush=True)
    log_f.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
