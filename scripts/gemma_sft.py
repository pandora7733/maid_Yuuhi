# -*- coding: utf-8 -*-
"""비교 실험: 우리 SFT 데이터(8,662개)로 Gemma 3 base 모델을 SFT 합니다.

    python scripts/gemma_sft.py --model unsloth/gemma-3-270m --out runs/gemma270m_sft            # 전체 학습
    python scripts/gemma_sft.py --model unsloth/gemma-3-1b-pt --out runs/gemma1b_sft --lora 16  # LoRA

우리 SFT(scripts/sft.py)와 맞춘 것: 같은 대화 파일, 같은 검증 분할(내용 해시 5%), 캐릭터 말 + 턴 끝 token에만 loss,
batch 8 × 누적 4, warmup 30 step + 코사인(최소 = 최대의 1/10), 3 epoch, 검증 최저일 때 저장, bf16.
모델에 맞춰 다른 것: 학습률(모델 크기·LoRA 여부), 대화 형식(Gemma 턴 token).

tokenizer가 달라 token당 loss는 비교할 수 없으므로, 검증 loss를 **캐릭터 말 1글자당 bit**(bpc)로도 기록합니다.
어휘가 26만 개라 출력 전체를 만들면 메모리가 넘치므로, 정답 위치의 hidden만 골라 출력층을 통과시킵니다.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kogpt.gemma_chat import GemmaChat, gemma_reply  # noqa: E402
from prepare_sft import is_val, read_dialogs  # noqa: E402
from sft import SAMPLE_PROMPTS, lr_at  # noqa: E402


def encode_all(gc: GemmaChat, dialogs: list[dict], max_len: int):
    rows, skipped, truncated = [], 0, 0
    for r in dialogs:
        enc = gc.encode_dialog(r.get("system"), r["messages"], max_len)
        if enc is None:
            skipped += 1
            continue
        ids, mask, dropped = enc
        truncated += dropped > 0
        kept = r["messages"][2 * dropped:]
        chars = sum(len(m["content"]) for m in kept if m["role"] == "assistant")
        rows.append((ids, mask, chars))
    return rows, skipped, truncated


def make_batch(rows, idx, pad, device):
    T = max(len(rows[i][0]) for i in idx) - 1
    x = torch.full((len(idx), T), pad, dtype=torch.long)
    y = torch.full((len(idx), T), -100, dtype=torch.long)
    att = torch.zeros((len(idx), T), dtype=torch.long)
    for r, i in enumerate(idx):
        ids, mask, _ = rows[i]
        n = len(ids) - 1
        x[r, :n] = torch.tensor(ids[:-1])
        att[r, :n] = 1
        tgt = torch.tensor(ids[1:])
        y[r, :n] = torch.where(torch.tensor(mask[1:]) == 1, tgt, torch.full_like(tgt, -100))
    return x.to(device), y.to(device), att.to(device)


def core_of(model):
    """LoRA(peft)든 아니든 Gemma3ForCausalLM 본체를 돌려줌 (LoRA 층은 본체 안에 끼워져 있음)."""
    return model.base_model.model if hasattr(model, "peft_config") else model


def loss_sum(model, x, y, att, chunk: int = 512):
    """정답 위치만 출력층에 통과시켜 (nll 합, 정답 수).
    어휘 26만 칸 × 정답 수천 개의 점수를 한꺼번에 만들면 GPU 메모리가 넘치므로 512개씩 나누고,
    학습 때는 조각마다 checkpoint로 점수를 저장하지 않고 역전파 때 다시 계산합니다."""
    from torch.utils.checkpoint import checkpoint
    core = core_of(model)
    h = core.model(input_ids=x, attention_mask=att).last_hidden_state
    sel = y != -100
    hs, ys = h[sel], y[sel]

    def ce(hc, yc):
        return F.cross_entropy(core.lm_head(hc).float(), yc, reduction="sum")

    nll = 0.0
    for s in range(0, len(ys), chunk):
        hc, yc = hs[s:s + chunk], ys[s:s + chunk]
        nll = nll + (checkpoint(ce, hc, yc, use_reentrant=False) if torch.is_grad_enabled() else ce(hc, yc))
    return nll, int(sel.sum())


@torch.no_grad()
def evaluate(model, rows, pad, device, batch):
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]))
    tot, n, chars = 0.0, 0, 0
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        x, y, att = make_batch(rows, idx, pad, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            l, k = loss_sum(model, x, y, att)
        tot += l.item()
        n += k
        chars += sum(rows[i][2] for i in idx)
    model.train()
    return {"loss": tot / max(1, n), "bpc": tot / math.log(2) / max(1, chars), "tokens": n, "chars": chars}


def epoch_batches(rows, batch, rng, bucket=64):
    order = list(range(len(rows)))
    rng.shuffle(order)
    out = []
    for s in range(0, len(order), batch * bucket):
        part = sorted(order[s:s + batch * bucket], key=lambda i: len(rows[i][0]))
        out += [part[k:k + batch] for k in range(0, len(part), batch)]
    rng.shuffle(out)
    return out


def samples(model, gc, device):
    model.eval()
    out = []
    for system, user in SAMPLE_PROMPTS:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ans = gemma_reply(model, gc, system, [{"role": "user", "content": user}], device)
        out.append({"user": user, "reply": ans})
        print(f"  나: {user}\n" + "\n".join(f"    유우히: {b}" for b in (ans.split("\n") or [""])), flush=True)
    model.train()
    return out


def save(model, tok, path: Path, lora: bool, merge: bool = False):
    path.mkdir(parents=True, exist_ok=True)
    if lora and merge:
        m = model.merge_and_unload()
        m.save_pretrained(path)
    else:
        model.save_pretrained(path)
    tok.save_pretrained(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF 저장소 이름 또는 경로 (base 모델)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--inputs", nargs="+", default=["data/sft/synth", "data/sft/synth2", "data/sft/synth_boost"])
    ap.add_argument("--val-per-mille", type=int, default=50)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank (0이면 전체 학습)")
    ap.add_argument("--lr", type=float, default=None, help="기본: 전체 학습 5e-5, LoRA 2e-4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="층 중간값을 저장하지 않고 역전파 때 다시 계산 (VRAM 크게 절약, 약 30%% 느려짐)")
    ap.add_argument("--max-steps", type=int, default=None, help="시험용")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    lora = args.lora > 0
    lr = args.lr or (2e-4 if lora else 5e-5)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    gc = GemmaChat(tok)
    dialogs = read_dialogs([ROOT / p if not Path(p).is_absolute() else Path(p) for p in args.inputs])
    tr_d = [r for r in dialogs if not is_val(r, args.val_per_mille)]
    va_d = [r for r in dialogs if is_val(r, args.val_per_mille)]
    train, sk1, tr1 = encode_all(gc, tr_d, args.max_len + 1)
    val, sk2, tr2 = encode_all(gc, va_d, args.max_len + 1)
    n_tgt = sum(sum(m[1:]) for _, m, _ in train)
    print(f"[데이터] 학습 {len(train):,}개 (token {sum(len(r[0]) for r in train):,}, 정답 {n_tgt:,}), 검증 {len(val):,}개 "
          f"| 뺀 대화 {sk1 + sk2}, 자른 대화 {tr1 + tr2}", flush=True)

    dtype = torch.bfloat16 if lora else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(device)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
        if lora:
            model.enable_input_require_grads()
    if lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(r=args.lora, lora_alpha=2 * args.lora, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                 "gate_proj", "up_proj", "down_proj"]))
    n_all = sum(p.numel() for p in model.parameters())
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0 if lora else 0.1,
                            fused=device.type == "cuda")
    rng = random.Random(args.seed)
    plan = [epoch_batches(train, args.batch, rng) for _ in range(args.epochs)]
    micro = [b for ep in plan for b in ep]
    total = math.ceil(len(micro) / args.accum)
    if args.max_steps:
        total = min(total, args.max_steps)
    print(f"[학습] {args.model} → {out} | 파라미터 {n_all/1e6:.1f}M 중 학습 {n_tr/1e6:.1f}M "
          f"({'LoRA r=' + str(args.lora) if lora else '전체'}) | lr {lr:g} | {total} step", flush=True)

    log = open(out / "log.jsonl", "w", encoding="utf-8")
    model.train()
    best = float("inf")
    v = evaluate(model, val, gc.pad, device, args.batch * 2)
    print(f"[평가] step 0 검증 loss {v['loss']:.4f} | 글자당 {v['bpc']:.4f} bit", flush=True)
    log.write(json.dumps({"step": 0, "val": v}) + "\n")
    t0 = time.time()
    step, k = 0, 0
    run_loss, run_n = 0.0, 0
    while step < total:
        group = micro[k:k + args.accum]
        k += args.accum
        if not group:
            break
        n_step = 0
        batches = []
        for idx in group:
            batches.append(make_batch(train, idx, gc.pad, device))
            n_step += int((batches[-1][1] != -100).sum())
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, args.warmup, lr, lr / 10)
        for x, y, att in batches:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                l, n = loss_sum(model, x, y, att)
            (l / n_step).backward()
            run_loss += l.item()
            run_n += n
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            el = time.time() - t0
            print(f"step {step:4d}/{total} | loss {run_loss / run_n:.4f} | lr {opt.param_groups[0]['lr']:.1e} "
                  f"| {el / 60:.1f}분, 남은 {el / step * (total - step) / 60:.1f}분", flush=True)
            log.write(json.dumps({"step": step, "loss": run_loss / run_n}) + "\n")
            run_loss, run_n = 0.0, 0
        if step % args.eval_every == 0 or step == total:
            v = evaluate(model, val, gc.pad, device, args.batch * 2)
            mark = ""
            if v["loss"] < best:
                best = v["loss"]
                save(model, tok, out / ("best_adapter" if lora else "best"), lora)
                mark = " ← 최저, 저장"
            print(f"[평가] step {step} 검증 loss {v['loss']:.4f} | 글자당 {v['bpc']:.4f} bit{mark}", flush=True)
            log.write(json.dumps({"step": step, "val": v}) + "\n")
        log.flush()

    if lora:  # 최저 시점 adapter를 base에 합쳐 하나의 모델로 저장 (채팅·점검에서 바로 불러 쓰기 위해)
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
        merged = PeftModel.from_pretrained(base, out / "best_adapter")
        save(merged, tok, out / "best", True, merge=True)
        model = AutoModelForCausalLM.from_pretrained(out / "best", dtype=torch.bfloat16).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(out / "best", dtype=torch.bfloat16).to(device)
    print("[샘플] 최저 시점 모델", flush=True)
    s = samples(model, gc, device)
    log.write(json.dumps({"step": step, "samples": s}, ensure_ascii=False) + "\n")
    log.close()
    print(f"[완료] {(time.time() - t0) / 60:.1f}분 | 검증 최저 loss {best:.4f} | {out / 'best'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
