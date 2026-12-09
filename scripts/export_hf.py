# -*- coding: utf-8 -*-
"""학습한 모델을 Hugging Face 업로드용 폴더로 만듭니다 (hf_export/<이름>/).

    python scripts/export_hf.py ours  --ckpt runs/dpo_r2/best_model.pt   --out hf_export/yuuhi-0.11b
    python scripts/export_hf.py gemma --ckpt runs/gemma270m_sft/best      --out hf_export/yuuhi-gemma3-270m
    python scripts/export_hf.py gemma --ckpt runs/gemma1b_sft/best        --out hf_export/yuuhi-gemma3-1b

ours  : 우리 GPT(.pt)를 transformers의 GPT2LMHeadModel 형식으로 바꿉니다. 구조가 GPT-2와 같고
        (learned 위치 embedding, pre-LN, GELU(tanh), 입출력 가중치 공유) bias만 없으므로 bias를 0으로 채웁니다.
        변환 뒤 같은 입력에 대한 logits가 원래 모델과 같은지 확인합니다.
gemma : 학습 결과 폴더를 복사하고, 우리 SFT와 같은 대화 형식의 chat_template과 생성 설정을 넣습니다.

두 경우 모두 tokenizer에 chat_template이 들어가므로 `tok.apply_chat_template(messages, add_generation_prompt=True)`로
학습 때와 같은 프롬프트를 만들 수 있습니다. 모델 설명서(README.md)는 docs/hf/ 의 템플릿에서 만듭니다.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from kogpt.chat_format import ChatTokenizer  # noqa: E402
from kogpt.tokenizer import (ASSISTANT, END, EOT, PAD, SPECIAL_TOKENS, SYSTEM, USER,  # noqa: E402
                             load_tokenizer)

GEN = dict(do_sample=True, temperature=0.7, top_p=0.9, top_k=0, repetition_penalty=1.1, max_new_tokens=160)

# 우리 형식: <|system|>…<|end|><|user|>…<|end|><|assistant|>…<|end|>  (턴 사이 공백·줄바꿈 없음)
OURS_TEMPLATE = (
    "{%- for m in messages -%}"
    "{%- if m['role'] == 'system' -%}" + SYSTEM + "{{ m['content'] }}" + END +
    "{%- elif m['role'] == 'user' -%}" + USER + "{{ m['content'] }}" + END +
    "{%- elif m['role'] == 'assistant' -%}" + ASSISTANT + "{{ m['content'] }}" + END +
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}" + ASSISTANT + "{%- endif -%}"
)

# Gemma 형식 (kogpt/gemma_chat.py와 같음): system 줄은 첫 사용자 말 앞에 빈 줄 하나를 두고 붙임
GEMMA_TEMPLATE = (
    "{{- bos_token -}}"
    "{%- set ns = namespace(sys='') -%}"
    "{%- if messages and messages[0]['role'] == 'system' -%}"
    "{%- set ns.sys = messages[0]['content'] -%}{%- set msgs = messages[1:] -%}"
    "{%- else -%}{%- set msgs = messages -%}{%- endif -%}"
    "{%- for m in msgs -%}"
    "{%- if m['role'] == 'user' -%}"
    "{{- '<start_of_turn>user\\n' -}}"
    "{%- if loop.first and ns.sys -%}{{- ns.sys + '\\n\\n' -}}{%- endif -%}"
    "{{- m['content'] + '<end_of_turn>\\n' -}}"
    "{%- else -%}"
    "{{- '<start_of_turn>model\\n' + m['content'] + '<end_of_turn>\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<start_of_turn>model\\n' -}}{%- endif -%}"
)

SAMPLE = [
    ("오늘: 금요일 저녁.", [{"role": "user", "content": "나 왔어"}]),
    ("오늘: 화요일 새벽.", [{"role": "user", "content": "잠이 안 와"},
                         {"role": "assistant", "content": "헉 주인님 아직 안 주무셨어요?\n따뜻한 우유 데워 드릴까요?"},
                         {"role": "user", "content": "응 부탁해"}]),
]


def as_messages(system: str, msgs: list[dict]) -> list[dict]:
    return [{"role": "system", "content": system}] + msgs


# --------------------------------------------------------------------------
def export_ours(ckpt: Path, tok_path: Path, out: Path) -> None:
    from transformers import GPT2Config, GPT2LMHeadModel, GenerationConfig, PreTrainedTokenizerFast

    from kogpt.config import ModelConfig
    from kogpt.model import GPT

    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    mc = dict(ck["model_cfg"], dropout=0.0)
    sd = ck["model"]
    tok = load_tokenizer(tok_path)
    ids = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}

    cfg = GPT2Config(
        vocab_size=mc["vocab_size"], n_positions=mc["context_length"], n_embd=mc["d_model"],
        n_layer=mc["n_layer"], n_head=mc["n_head"], n_inner=4 * mc["d_model"],
        activation_function="gelu_pytorch_tanh", layer_norm_epsilon=1e-5,
        resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0, tie_word_embeddings=True,
        bos_token_id=ids[EOT], eos_token_id=ids[END], pad_token_id=ids[PAD],
    )
    hf = GPT2LMHeadModel(cfg).eval()
    D = mc["d_model"]
    z = lambda n: torch.zeros(n)  # noqa: E731  (원래 모델에 bias가 없으므로 0)
    new = {"transformer.wte.weight": sd["tok_emb.weight"], "transformer.wpe.weight": sd["pos_emb.weight"],
           "transformer.ln_f.weight": sd["ln_f.weight"], "transformer.ln_f.bias": z(D)}
    for i in range(mc["n_layer"]):
        s, h = f"blocks.{i}.", f"transformer.h.{i}."
        new |= {
            h + "ln_1.weight": sd[s + "ln1.weight"], h + "ln_1.bias": z(D),
            h + "ln_2.weight": sd[s + "ln2.weight"], h + "ln_2.bias": z(D),
            # GPT-2의 Conv1D는 가중치를 (입력, 출력)으로 저장 → nn.Linear(출력, 입력)을 전치
            h + "attn.c_attn.weight": sd[s + "attn.qkv.weight"].t(), h + "attn.c_attn.bias": z(3 * D),
            h + "attn.c_proj.weight": sd[s + "attn.proj.weight"].t(), h + "attn.c_proj.bias": z(D),
            h + "mlp.c_fc.weight": sd[s + "mlp.fc.weight"].t(), h + "mlp.c_fc.bias": z(4 * D),
            h + "mlp.c_proj.weight": sd[s + "mlp.proj.weight"].t(), h + "mlp.c_proj.bias": z(D),
        }
    missing, unexpected = hf.load_state_dict({k: v.contiguous() for k, v in new.items()}, strict=False)
    missing = [k for k in missing if k != "lm_head.weight" and not k.endswith(".attn.bias")]
    assert not missing and not unexpected, (missing, unexpected)
    hf.tie_weights()

    # 검증: 원래 모델과 logits 비교
    ours = GPT(ModelConfig(**mc)).eval()
    ours.load_state_dict(sd)
    ct = ChatTokenizer(tok)
    x = torch.tensor([ct.build_prompt(*SAMPLE[1], max_len=900)])
    with torch.no_grad():
        a = ours(x)[0]
        b = hf(x).logits
    diff = (a - b).abs().max().item()
    print(f"[검증] 원래 모델과 logits 최대 차이 {diff:.2e}")
    assert diff < 1e-3, "변환한 모델의 출력이 원래 모델과 다릅니다."

    out.mkdir(parents=True, exist_ok=True)
    hf.save_pretrained(out, safe_serialization=True)
    GenerationConfig(**GEN, bos_token_id=ids[EOT], eos_token_id=[ids[END], ids[EOT]],
                     pad_token_id=ids[PAD]).save_pretrained(out)
    ftok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path), bos_token=EOT, eos_token=END, pad_token=PAD, unk_token=None,
        additional_special_tokens=[t for t in SPECIAL_TOKENS if t not in (EOT, END, PAD)],
        model_max_length=mc["context_length"], clean_up_tokenization_spaces=False)
    ftok.chat_template = OURS_TEMPLATE
    ftok.save_pretrained(out)

    # 검증: chat_template로 만든 프롬프트가 학습 때(ChatTokenizer)와 같은 token인지
    from transformers import AutoTokenizer
    t2 = AutoTokenizer.from_pretrained(out)
    for system, msgs in SAMPLE:
        got = t2.apply_chat_template(as_messages(system, msgs), add_generation_prompt=True, tokenize=True)
        got = got["input_ids"] if isinstance(got, dict) or hasattr(got, "keys") else got
        want = ct.build_prompt(system, msgs, max_len=900)
        assert list(got) == want, f"chat_template 결과가 학습 형식과 다릅니다:\n{got}\n{want}"
    print("[검증] chat_template = 학습 때 대화 형식 (token 단위로 같음)")


def export_gemma(src: Path, out: Path) -> None:
    from transformers import AutoTokenizer, GenerationConfig

    from kogpt.gemma_chat import GemmaChat

    from transformers import AutoModelForCausalLM

    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != "model.safetensors":
            shutil.copy2(f, out / f.name)
    # 270M은 fp32로 학습·저장했으므로 bf16으로 저장해 용량을 반으로 (Gemma 3 원본도 bf16)
    AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16).save_pretrained(out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(src)
    tok.chat_template = GEMMA_TEMPLATE
    tok.save_pretrained(out)
    gc = GemmaChat(tok)
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    g = GenerationConfig.from_pretrained(src)
    for k, v in GEN.items():
        setattr(g, k, v)
    g.eos_token_id = [eot, tok.eos_token_id]
    g.max_length = None
    g.save_pretrained(out)

    t2 = AutoTokenizer.from_pretrained(out)
    for system, msgs in SAMPLE:
        got = t2.apply_chat_template(as_messages(system, msgs), add_generation_prompt=True, tokenize=True)
        got = got["input_ids"] if hasattr(got, "keys") else got
        want = gc.build_prompt(system, msgs, max_len=900)
        assert list(got) == want, f"chat_template 결과가 학습 형식과 다릅니다:\n{got}\n{want}"
    print("[검증] chat_template = 학습 때 대화 형식 (token 단위로 같음)")


def build_card(card: Path, name: str) -> str:
    """설명서 템플릿의 `{{include 파일}}` 줄을 같은 폴더의 파일 내용으로 바꾸고, {{REPO}}를 채웁니다.
    {{HF_USER}}는 업로드할 때(scripts/upload_hf.py) 실제 계정 이름으로 바뀝니다."""
    lines = []
    for line in card.read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"\{\{include (\S+)\}\}", line.strip())
        lines.append((card.parent / m.group(1)).read_text(encoding="utf-8").rstrip() if m else line)
    return "\n".join(lines).replace("{{REPO}}", "{{HF_USER}}/" + name) + "\n"


def smoke_test(out: Path) -> None:
    """내보낸 폴더를 transformers만으로 불러 답장 하나 생성."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(out)
    model = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    torch.manual_seed(0)
    for system, msgs in SAMPLE:
        x = tok.apply_chat_template(as_messages(system, msgs), add_generation_prompt=True, return_tensors="pt",
                                    return_dict=True)
        y = model.generate(**x)
        text = tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  나: {msgs[-1]['content']}\n  유우히: " + text.strip().replace("\n", " / "))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["ours", "gemma"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "artifacts" / "tokenizer.json"))
    ap.add_argument("--card", default=None, help="모델 설명서 템플릿 (기본: docs/hf/<out 폴더 이름>.md)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    if args.kind == "ours":
        export_ours(Path(args.ckpt), Path(args.tokenizer), out)
    else:
        export_gemma(Path(args.ckpt), out)
    card = Path(args.card) if args.card else ROOT / "docs" / "hf" / f"{out.name}.md"
    if card.is_file():
        (out / "README.md").write_text(build_card(card, out.name), encoding="utf-8")
        print(f"[설명서] {card} → {out / 'README.md'}")
    else:
        print(f"[주의] 모델 설명서 {card}가 없습니다. 업로드 전에 README.md를 넣으세요.")
    print("[시험 생성] transformers만으로 불러 답장 만들기")
    smoke_test(out)
    size = sum(f.stat().st_size for f in out.iterdir() if f.is_file()) / 1e6
    print(f"[완료] {out} ({size:,.0f}MB): " + ", ".join(sorted(f.name for f in out.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
