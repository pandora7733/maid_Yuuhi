# -*- coding: utf-8 -*-
"""사전학습.

넣어 둔 안전장치
  - 이어서 학습: out_dir/latest.pt가 있으면 자동으로 이어 갑니다(모델·optimizer·step·난수 상태).
    데이터 batch는 (seed, step)으로 정해지므로 끊긴 지점부터 같은 데이터를 봅니다.
  - 주기적 저장: N분마다 latest.pt를 원자적으로 덮어쓰고, M step마다 보관용 step_*.pt를 남깁니다.
  - Ctrl+C / SIGTERM: 현재 step을 마치고 저장 후 종료합니다.
  - VRAM: 시작할 때 들어가는 가장 큰 micro batch를 자동으로 찾고,
    학습 중 CUDA OOM이 나면 micro batch를 절반으로 줄이고(accum은 2배) 같은 step을 다시 합니다.
  - 시스템 RAM: 여유 RAM이 min_free_ram_gb 아래로 떨어지면 저장 후 안전 종료합니다.
  - NaN/Inf: 그 step의 업데이트를 건너뛰고, 연속되면 마지막 정상 checkpoint를 보존한 채 중단합니다.
  - 속도 저하 감지: 발열이나 공유 메모리 전환으로 느려지면 경고합니다.
  - 불일치 방지: tokenizer·모델 구조가 checkpoint와 다르면 이어서 학습하지 않습니다.

실행 예
  python scripts/pretrain.py --preset tiny --out runs/tiny          # 몇 분짜리 시험
  python scripts/pretrain.py --preset small120m --out runs/pretrain # 본 학습 (scripts/run_pretrain.sh 권장)
"""
from __future__ import annotations

import os

# 주의: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True는 켜지 않습니다.
# WSL에서 이 설정으로 OOM이 나면 메모리 관리자가 망가져(INTERNAL ASSERT FAILED) 회복이 안 되는 것을 확인함(2026-12-07).

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import nullcontext  # noqa: E402
from dataclasses import asdict  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from kogpt.checkpoint import (atomic_torch_save, load_checkpoint, prune_milestones, rng_state,  # noqa: E402
                              set_rng_state, state_nbytes, unwrap)
from kogpt.config import ModelConfig, get_presets  # noqa: E402
from kogpt.data import MixtureSampler, to_device  # noqa: E402
from kogpt.model import GPT  # noqa: E402
from kogpt.monitor import GracefulKiller, gpu_stats, ram_status, vram_status  # noqa: E402
from kogpt.tokenizer import EOT, load_tokenizer, special_id, tokenizer_fingerprint  # noqa: E402

EXIT_OK, EXIT_ERROR, EXIT_RAM, EXIT_NAN, EXIT_INTERRUPTED = 0, 1, 3, 4, 130


def lr_at(step: int, total: int, cfg) -> float:
    """warmup 후 cosine으로 min_lr까지 감소."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if step >= total:
        return cfg.min_lr
    ratio = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (cfg.lr - cfg.min_lr)


def is_oom(e: BaseException) -> bool:
    """VRAM 부족 에러인지 판별.
    PyTorch는 보통 torch.OutOfMemoryError를 내지만, 드라이버 단계에서 실패하면
    'CUDA driver error: out of memory'라는 일반 RuntimeError를 냅니다(2026-12-07 실측).
    """
    return isinstance(e, torch.OutOfMemoryError) or (
        isinstance(e, RuntimeError) and "out of memory" in str(e).lower())


def fit_micro_batch(micro_bs: int, seqs_per_step: int) -> int:
    """step당 문장 수를 나누어떨어지게 하는 micro_bs 이하의 가장 큰 값 (accum이 정수가 되도록)."""
    mb = max(1, min(micro_bs, seqs_per_step))
    while seqs_per_step % mb:
        mb -= 1
    return mb


def probe_micro_batch(model: GPT, ctx: int, device: torch.device, max_mb: int, vram_fraction: float,
                      optimizer_state_bytes: int, autocast) -> int:
    """forward+backward를 실제로 돌려 VRAM 안에 들어가는 가장 큰 micro batch를 찾습니다."""
    total = torch.cuda.get_device_properties(device).total_memory
    limit = total * vram_fraction
    candidates = [b for b in (32, 24, 16, 12, 8, 6, 4, 3, 2, 1) if b <= max_mb]
    model.train()
    for mb in candidates:
        x = loss = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            x = torch.randint(0, model.cfg.vocab_size, (mb, ctx), device=device)
            with autocast:
                _, loss = model(x, x)
            loss.backward()
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device) + optimizer_state_bytes
            ok = peak < limit
            print(f"[VRAM 탐색] micro batch {mb:>2}: 예상 최대 {peak / 2**30:.2f}GB / 허용 {limit / 2**30:.2f}GB"
                  f" → {'OK' if ok else '초과'}", flush=True)
            if ok:
                return mb
        except RuntimeError as e:  # torch.OutOfMemoryError도 RuntimeError의 하위 클래스
            if not is_oom(e):
                raise
            print(f"[VRAM 탐색] micro batch {mb:>2}: OOM", flush=True)
        finally:
            del x, loss
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
    raise SystemExit("micro batch 1도 VRAM에 들어가지 않습니다. --grad-ckpt를 켜거나 모델을 줄이세요.")


@torch.no_grad()
def evaluate(model, sampler: MixtureSampler, n_batches: int, micro_bs: int, device, autocast) -> dict:
    """소스별 검증 loss. 매번 같은 batch를 써서 값끼리 비교할 수 있게 합니다."""
    model.eval()
    out = {}
    per = max(1, n_batches // len(sampler.names))
    for name in sampler.names:
        losses = []
        for i in range(per):
            x, y = sampler.get_batch(step=0, micro=i, batch_size=micro_bs, source=name)
            x, y = to_device(x, y, device)
            with autocast:
                _, loss = model(x, y)
            losses.append(loss.item())
        out[name] = float(np.mean(losses))
    w = dict(zip(sampler.names, sampler.probs))
    out["mixed"] = float(sum(out[n] * w[n] for n in sampler.names))
    model.train()
    return out


@torch.no_grad()
def sample_text(model: GPT, tok, prompts, device, valid_vocab: int, eot: int) -> list[str]:
    res = []
    for p in prompts:
        ids = torch.tensor([tok.encode(p).ids], device=device)
        out = model.generate(ids, max_new_tokens=60, temperature=0.8, top_k=50, top_p=0.95,
                             repetition_penalty=1.1, stop_ids={eot}, valid_vocab=valid_vocab)
        res.append(tok.decode(out[0].tolist()))
    model.train()
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small120m")
    ap.add_argument("--out", default=str(ROOT / "runs" / "pretrain"))
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--data", default=str(ROOT / "data" / "tokens"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--micro-batch", type=int, default=None, help="직접 지정 (기본: 자동 탐색)")
    ap.add_argument("--compile", action="store_true", help="torch.compile 사용 (1.3배 안팎 빨라질 수 있음)")
    ap.add_argument("--grad-ckpt", action="store_true", help="gradient checkpointing (VRAM 절약)")
    ap.add_argument("--max-steps", type=int, default=None, help="이번 실행에서 이 step까지만 하고 저장 후 종료")
    ap.add_argument("--total-tokens", type=int, default=None, help="총 학습 token 수 덮어쓰기")
    ap.add_argument("--no-resume", action="store_true", help="latest.pt가 있어도 처음부터 (기존 파일은 덮어씀)")
    args = ap.parse_args(argv)

    mcfg, tcfg = get_presets(args.preset)
    if args.total_tokens:
        tcfg.total_tokens = args.total_tokens
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    latest = out_dir / "latest.pt"

    tok = load_tokenizer(args.tokenizer)
    tok_fp = tokenizer_fingerprint(args.tokenizer)
    tok_vocab = tok.get_vocab_size()
    eot = special_id(tok, EOT)
    mcfg.vocab_size = int(math.ceil(tok_vocab / 64) * 64)  # 64 배수: GPU 행렬곱 효율
    mcfg.grad_checkpoint = args.grad_ckpt

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    # ---------------- 이어서 학습할지 결정 ----------------
    ck = None
    if latest.exists() and not args.no_resume:
        print(f"[재개] {latest} 를 불러옵니다.")
        ck = load_checkpoint(latest)
        if ck["tokenizer_fp"] != tok_fp:
            raise SystemExit("checkpoint와 tokenizer가 다릅니다. 같은 tokenizer.json을 쓰거나 --out을 바꾸세요.")
        saved_m = ModelConfig(**ck["model_cfg"])
        if (saved_m.n_layer, saved_m.n_head, saved_m.d_model, saved_m.context_length, saved_m.vocab_size) != \
           (mcfg.n_layer, mcfg.n_head, mcfg.d_model, mcfg.context_length, mcfg.vocab_size):
            raise SystemExit("checkpoint의 모델 구조가 현재 preset과 다릅니다. --preset 또는 --out을 확인하세요.")
        tcfg.tokens_per_step = ck["tokens_per_step"]
        tcfg.total_tokens = args.total_tokens or ck["total_tokens"]
        tcfg.seed = ck["seed"]

    random.seed(tcfg.seed)
    np.random.seed(tcfg.seed)
    torch.manual_seed(tcfg.seed)

    train_s = MixtureSampler(Path(args.data), tcfg.mix, mcfg.context_length, "train", tcfg.seed, tok_fp)
    val_s = MixtureSampler(Path(args.data), tcfg.mix, mcfg.context_length, "val", tcfg.seed, tok_fp)

    model = GPT(mcfg).to(device)
    print(f"[모델] 파라미터 {model.num_params() / 1e6:.1f}M (embedding 제외 {model.num_params(True) / 1e6:.1f}M), "
          f"vocab {mcfg.vocab_size} (tokenizer {tok_vocab}), context {mcfg.context_length}")
    optimizer = unwrap(model).configure_optimizer(tcfg.weight_decay, tcfg.lr, (tcfg.beta1, tcfg.beta2), device.type)

    step = 0
    tokens_seen = 0
    best_val = float("inf")
    elapsed_before = 0.0
    micro_bs = args.micro_batch
    if ck is not None:
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        step, tokens_seen = ck["step"], ck["tokens_seen"]
        best_val = ck.get("best_val", best_val)
        elapsed_before = ck.get("elapsed", 0.0)
        set_rng_state(ck["rng"])
        micro_bs = micro_bs or ck.get("micro_bs")
        del ck  # CPU RAM 반환
        print(f"[재개] step {step:,}부터, 지금까지 {tokens_seen / 1e6:.1f}M tokens")

    # ---------------- micro batch 결정 ----------------
    ctx = mcfg.context_length
    if micro_bs is None:
        if device.type == "cuda":
            opt_bytes = 0 if optimizer.state else 2 * sum(p.numel() * 4 for p in model.parameters())
            micro_bs = probe_micro_batch(model, ctx, device, min(tcfg.max_micro_batch, tcfg.tokens_per_step // ctx),
                                         tcfg.vram_fraction, opt_bytes, autocast)
        else:
            micro_bs = 4
    if tcfg.tokens_per_step % ctx:
        raise SystemExit("tokens_per_step은 context_length의 배수여야 합니다.")
    seqs_per_step = tcfg.tokens_per_step // ctx
    micro_bs = fit_micro_batch(micro_bs, seqs_per_step)
    accum = seqs_per_step // micro_bs
    total_steps = tcfg.total_tokens // tcfg.tokens_per_step
    print(f"[설정] micro batch {micro_bs} x accum {accum} x context {ctx} = {tcfg.tokens_per_step:,} tokens/step, "
          f"총 {total_steps:,} step ({tcfg.total_tokens / 1e9:.2f}B tokens)")
    for name, n in train_s.sizes().items():
        share = train_s.probs[train_s.names.index(name)]
        epochs = tcfg.total_tokens * share / max(1, n)
        if epochs > 4:
            print(f"[주의] {name}: 같은 데이터를 약 {epochs:.1f}번 반복해서 보게 됩니다(과적합 위험). 데이터를 늘리거나 비율을 낮추세요.")

    train_model = torch.compile(model) if args.compile else model
    raw = unwrap(train_model)

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump({"model": mcfg.to_dict(), "train": tcfg.to_dict(), "tokenizer_fp": tok_fp,
                   "tokenizer_vocab": tok_vocab}, f, ensure_ascii=False, indent=2)
    log_f = open(out_dir / "log.jsonl", "a", encoding="utf-8")

    def log(rec: dict):
        log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        log_f.flush()

    def make_ckpt() -> dict:
        return {
            "model": raw.state_dict(), "optimizer": optimizer.state_dict(),
            "model_cfg": mcfg.to_dict(), "train_cfg": tcfg.to_dict(),
            "step": step, "tokens_seen": tokens_seen, "best_val": best_val,
            "tokens_per_step": tcfg.tokens_per_step, "total_tokens": tcfg.total_tokens, "seed": tcfg.seed,
            "micro_bs": micro_bs, "tokenizer_fp": tok_fp, "tokenizer_vocab": tok_vocab,
            "elapsed": elapsed_before + (time.time() - t_start), "rng": rng_state(),
        }

    def save_latest(reason: str) -> None:
        ck_ = make_ckpt()
        ok = atomic_torch_save(ck_, latest, state_nbytes(ck_["model"], ck_["optimizer"]))
        if ok:
            print(f"[저장] latest.pt (step {step:,}, {reason})", flush=True)
            log({"event": "save", "step": step, "reason": reason})

    def save_weights(path: Path) -> None:
        sd = raw.state_dict()
        atomic_torch_save({"model": sd, "model_cfg": mcfg.to_dict(), "tokenizer_fp": tok_fp,
                           "tokenizer_vocab": tok_vocab, "step": step, "tokens_seen": tokens_seen},
                          path, state_nbytes(sd))

    killer = GracefulKiller()
    t_start = time.time()
    last_ckpt = time.time()
    t_log, tok_log = time.time(), 0
    paused = 0.0  # 평가·샘플·저장에 쓴 시간 (속도 계산에서 제외)
    base_tps = None
    nan_streak = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    stop_at = min(total_steps, args.max_steps) if args.max_steps else total_steps
    exit_code = EXIT_OK
    raw.train()

    while step < stop_at:
        lr = lr_at(step, total_steps, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        # ---------- 한 step (OOM이면 micro batch를 줄여 같은 step 재시도) ----------
        try:
            loss_acc = torch.zeros((), device=device)
            for micro in range(accum):
                x, y = train_s.get_batch(step, micro, micro_bs)
                x, y = to_device(x, y, device)
                with autocast:
                    _, loss = train_model(x, y)
                (loss / accum).backward()
                loss_acc += loss.detach() / accum
            loss_val = loss_acc.item()
        except RuntimeError as e:
            if not is_oom(e):
                raise
            optimizer.zero_grad(set_to_none=True)
            x = y = loss = None
            torch.cuda.empty_cache()
            if micro_bs == 1:
                print("[OOM] micro batch 1에서도 VRAM이 부족합니다. 저장 후 종료합니다. --grad-ckpt를 켜 보세요.")
                save_latest("oom")
                exit_code = EXIT_ERROR
                break
            micro_bs = fit_micro_batch(micro_bs // 2, seqs_per_step)
            accum = seqs_per_step // micro_bs
            print(f"[OOM] micro batch를 {micro_bs}로 줄이고(accum {accum}) step {step}을 다시 합니다.", flush=True)
            log({"event": "oom", "step": step, "micro_bs": micro_bs})
            continue

        grad_norm = torch.nn.utils.clip_grad_norm_(raw.parameters(), tcfg.grad_clip)
        if not math.isfinite(loss_val) or not torch.isfinite(grad_norm):
            optimizer.zero_grad(set_to_none=True)
            nan_streak += 1
            print(f"[NaN] step {step}: loss={loss_val}, grad_norm={grad_norm.item()} → 업데이트 건너뜀 "
                  f"({nan_streak}/{tcfg.max_nan_streak})", flush=True)
            log({"event": "nan", "step": step})
            step += 1
            if nan_streak >= tcfg.max_nan_streak:
                print("[NaN] 연속으로 발생해 중단합니다. latest.pt는 마지막 정상 상태입니다. lr을 낮춰 다시 시작하세요.")
                exit_code = EXIT_NAN
                break
            continue
        nan_streak = 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        tokens_seen += tcfg.tokens_per_step
        tok_log += tcfg.tokens_per_step

        # ---------- 로그 ----------
        if step % tcfg.log_interval == 0 or step == stop_at:
            now = time.time()
            tps = tok_log / max(1e-6, now - t_log - paused)
            t_log, tok_log, paused = now, 0, 0.0
            if base_tps is None and step >= 3 * tcfg.log_interval:
                base_tps = tps
            if base_tps and tps > base_tps * 1.1:
                base_tps = tps
            eta_h = (total_steps - step) * tcfg.tokens_per_step / max(tps, 1) / 3600
            rec = {"step": step, "loss": round(loss_val, 4), "lr": lr, "grad_norm": round(grad_norm.item(), 3),
                   "tok_per_s": int(tps), "tokens_seen": tokens_seen, "micro_bs": micro_bs,
                   **ram_status(), **vram_status(device)}
            rec.update(gpu_stats(device))
            temp = rec.get("gpu_temp")
            log(rec)
            print(f"step {step:>7,}/{total_steps:,} | loss {loss_val:.4f} | lr {lr:.2e} | "
                  f"{tps / 1000:.1f}k tok/s | ETA {eta_h:.1f}h | RAM 여유 {rec['ram_avail_gb']}GB | "
                  f"VRAM 최대 {rec.get('vram_peak_gb', 0)}GB" + (f" | {temp}°C {rec.get('gpu_power_w')}W" if temp is not None else ""),
                  flush=True)
            if base_tps and tps < base_tps * tcfg.slowdown_warn_ratio:
                print(f"[주의] 처리 속도가 평소의 {tps / base_tps:.0%}로 떨어졌습니다. "
                      "발열(냉각 확인)이나 VRAM 초과로 인한 공유 메모리 사용을 의심해 보세요.", flush=True)

            # ---------- 시스템 RAM 보호 ----------
            if rec["ram_avail_gb"] < tcfg.min_free_ram_gb:
                print(f"[RAM 부족] 여유 RAM {rec['ram_avail_gb']}GB. 저장 후 안전하게 종료합니다. "
                      "다른 프로그램을 닫거나 .wslconfig의 memory/swap을 늘린 뒤 다시 실행하세요.", flush=True)
                save_latest("low_ram")
                exit_code = EXIT_RAM
                break

        t_aux = time.time()
        # ---------- 평가 ----------
        if step % tcfg.eval_interval == 0 or step == total_steps:
            ev = evaluate(raw, val_s, tcfg.eval_batches, micro_bs, device, autocast)
            log({"event": "eval", "step": step, **ev})
            print("[평가] " + ", ".join(f"{k} {v:.4f}" for k, v in ev.items()), flush=True)
            if ev["mixed"] < best_val:
                best_val = ev["mixed"]
                save_weights(out_dir / "best_model.pt")

        if step % tcfg.sample_interval == 0:
            for s in sample_text(raw, tok, tcfg.sample_prompts, device, tok_vocab, eot):
                print(f"[샘플] {s!r}", flush=True)

        # ---------- checkpoint ----------
        if step % tcfg.milestone_every_steps == 0:
            ck_ = make_ckpt()
            atomic_torch_save(ck_, out_dir / f"step_{step:08d}.pt", state_nbytes(ck_["model"], ck_["optimizer"]))
            del ck_
            prune_milestones(out_dir, tcfg.keep_milestones)
            save_latest("milestone")
            last_ckpt = time.time()
        elif time.time() - last_ckpt >= tcfg.ckpt_every_minutes * 60:
            save_latest("주기 저장")
            last_ckpt = time.time()

        paused += time.time() - t_aux

        if killer.requested:
            save_latest("사용자 중단")
            print("다시 같은 명령을 실행하면 이어서 학습합니다.")
            exit_code = EXIT_INTERRUPTED
            break
    else:
        save_latest("구간 종료" if step < total_steps else "학습 완료")

    if step >= total_steps and exit_code == EXIT_OK:
        save_weights(out_dir / "final_model.pt")
        print(f"[완료] {out_dir / 'final_model.pt'} (SFT 단계에서 사용)")
    log_f.close()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
