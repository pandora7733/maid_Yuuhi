# -*- coding: utf-8 -*-
"""비교 실험 점검: 우리 모델(.pt)과 Gemma(HF 폴더)를 같은 질문·같은 샘플링 설정으로 점검합니다.

    # 1) 답장 만들기 + 글자당 loss + 블라인드 채점 입력 만들기
    python scripts/compare_eval.py gen --models ours=runs/sft_v2/best_model.pt g270=runs/gemma270m_sft/best g1b=runs/gemma1b_sft/best
    # 2) 채점 (DPO 채점 코드 그대로: 모델 이름을 가리고 순서를 섞은 후보로 1~10점)
    python scripts/dpo_judge.py --inp data/compare/judge_in.jsonl --out data/compare/judged.jsonl --model ...   (키는 .env에서 자동 인식)
    # 3) 모아서 표로
    python scripts/compare_eval.py report

점검 질문: kogpt/eval_prompts.py의 FIXED 34개 + HOLDOUT 23개, 질문마다 --n번(기본 3).
샘플링: temperature 0.7, top-p 0.9, 반복 벌점 1.1, 최대 160 token (우리 chat.py와 같음).
글자당 loss(bpc): SFT 검증 대화 454개의 캐릭터 말 전체 nll ÷ ln2 ÷ 글자 수. tokenizer가 달라도 비교 가능.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kogpt.eval_prompts import FIXED, HOLDOUT  # noqa: E402
from kogpt.reply_check import check_reply  # noqa: E402

OUT = ROOT / "data" / "compare"
CLICHE = ["헉 주인님", "헤헤 좋아요", "헤헤 당연하죠", "유우히가 옆에 있을게요"]


def val_dialogs():
    from prepare_sft import is_val, read_dialogs
    ds = read_dialogs([ROOT / "data/sft/synth", ROOT / "data/sft/synth2", ROOT / "data/sft/synth_boost"])
    return [r for r in ds if is_val(r, 50)]


class Ours:
    def __init__(self, ckpt, device):
        from chat import load_model
        self.model, self.ct, self.vv = load_model(ckpt, str(ROOT / "artifacts" / "tokenizer.json"), device)
        self.device = device

    def reply(self, system, msgs):
        from sft import reply
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return reply(self.model, self.ct, system, msgs, self.device, valid_vocab=self.vv)

    @torch.no_grad()
    def bpc(self, dialogs):
        nll, chars, n = 0.0, 0, 0
        for r in dialogs:
            enc = self.ct.encode_dialog(r.get("system"), r["messages"], 1025)
            if enc is None:
                continue
            ids, mask, dropped = enc
            x = torch.tensor([ids[:-1]], device=self.device)
            y = torch.tensor(ids[1:], device=self.device)
            m = torch.tensor(mask[1:], device=self.device).bool()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(x)[0][0]
            nll += F.cross_entropy(logits[m].float(), y[m], reduction="sum").item()
            n += int(m.sum())
            chars += sum(len(mm["content"]) for mm in r["messages"][2 * dropped:] if mm["role"] == "assistant")
        return {"loss": nll / n, "bpc": nll / math.log(2) / chars, "tokens": n, "chars": chars}


class Gemma:
    def __init__(self, path, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from kogpt.gemma_chat import GemmaChat
        tok = AutoTokenizer.from_pretrained(path)
        self.gc = GemmaChat(tok)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(device).eval()
        self.device = device

    def reply(self, system, msgs):
        from kogpt.gemma_chat import gemma_reply
        return gemma_reply(self.model, self.gc, system, msgs, self.device)

    def bpc(self, dialogs):
        from gemma_sft import encode_all, evaluate
        rows, _, _ = encode_all(self.gc, dialogs, 1025)
        return evaluate(self.model, rows, self.gc.pad, self.device, 8)


def flags_of(text):
    f = []
    v = check_reply(text)
    if v:
        f.append(v)
    if any(c in text for c in CLICHE):
        f.append("상투")
    return f


def gen(args):
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    prompts = [("fixed", i, *p) for i, p in enumerate(FIXED)] + [("holdout", i, *p) for i, p in enumerate(HOLDOUT)]
    vd = val_dialogs()
    replies = {}
    metrics = {}
    for spec in args.models:
        name, path = spec.split("=", 1)
        m = Ours(path, device) if path.endswith(".pt") else Gemma(path, device)
        metrics[name] = {"path": path, **m.bpc(vd)}
        print(f"[{name}] 검증 loss {metrics[name]['loss']:.4f}/token | 글자당 {metrics[name]['bpc']:.4f} bit", flush=True)
        torch.manual_seed(args.seed)
        for split, i, cat, system, turns in prompts:
            msgs = [{"role": "user" if j % 2 == 0 else "assistant", "content": t} for j, t in enumerate(turns)]
            for k in range(args.n):
                text = m.reply(system, msgs)
                replies.setdefault((split, i, k), {"split": split, "i": i, "k": k, "cat": cat, "system": system,
                                                   "messages": msgs, "replies": {}})["replies"][name] = text
        del m
        torch.cuda.empty_cache()
    rows = list(replies.values())
    (OUT / "replies.json").write_text(json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    rng = random.Random(args.seed)
    with open(OUT / "judge_in.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            names = list(r["replies"])
            rng.shuffle(names)  # 채점자는 어느 모델 답인지 모르고, 순서도 매번 다름
            cands = [{"text": r["replies"][n], "finished": True, "flag": check_reply(r["replies"][n])} for n in names]
            f.write(json.dumps({"id": f"{r['split']}-{r['i']}-{r['k']}", "category": r["cat"], "system": r["system"],
                                "messages": r["messages"], "candidates": cands, "order": names},
                               ensure_ascii=False) + "\n")
    print(f"[완료] 답장 {len(rows)}묶음 → {OUT / 'replies.json'}, 채점 입력 → {OUT / 'judge_in.jsonl'}")


def report(args):
    data = json.loads((OUT / "replies.json").read_text(encoding="utf-8"))
    rows, metrics = data["rows"], data["metrics"]
    names = list(metrics)
    order = {}
    for line in open(OUT / "judge_in.jsonl", encoding="utf-8"):
        r = json.loads(line)
        order[r["id"]] = r["order"]
    scores = defaultdict(lambda: defaultdict(list))  # name -> split -> [점수]
    by_cat = defaultdict(lambda: defaultdict(list))
    wins = Counter()
    jpath = OUT / "judged.jsonl"
    if jpath.exists():
        cat_of = {f"{r['split']}-{r['i']}-{r['k']}": r["cat"] for r in rows}
        for line in open(jpath, encoding="utf-8"):
            j = json.loads(line)
            if "scores" not in j:
                continue
            od = order[j["id"]]
            split = j["id"].split("-")[0]
            for n, s in zip(od, j["scores"]):
                scores[n][split].append(s)
                scores[n]["all"].append(s)
                by_cat[cat_of[j["id"]].split("-")[0]][n].append(s)
            best = max(j["scores"])
            for n, s in zip(od, j["scores"]):
                if s == best:
                    wins[n] += 1
    out = {"metrics": metrics, "models": {}}
    for n in names:
        texts = [r["replies"][n] for r in rows]
        fl = Counter(x for t in texts for x in flags_of(t))
        bubbles = [len(t.split("\n")) if t else 0 for t in texts]
        avg = lambda xs: round(sum(xs) / len(xs), 2) if xs else None  # noqa: E731
        out["models"][n] = {
            "규칙 위반": sum(1 for t in texts if check_reply(t)), "상투": fl["상투"],
            "평균 말풍선": avg(bubbles), "평균 글자": avg([len(t) for t in texts]),
            "점수 전체": avg(scores[n]["all"]), "점수 고정 질문": avg(scores[n]["fixed"]),
            "점수 보류 질문": avg(scores[n]["holdout"]), "1등 횟수": wins[n], "위반 종류": dict(fl)}
    out["유형별 평균 점수"] = {c: {n: round(sum(v) / len(v), 2) for n, v in d.items()} for c, d in sorted(by_cat.items())}
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--models", nargs="+", required=True, help="이름=경로 (.pt면 우리 모델, 폴더면 Gemma)")
    g.add_argument("--n", type=int, default=3)
    g.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = ap.parse_args(argv)
    gen(args) if args.cmd == "gen" else report(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
