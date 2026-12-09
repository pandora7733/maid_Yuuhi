---
language:
- ko
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
tags:
- korean
- roleplay
- chat
- gpt2
- dpo
datasets:
- HuggingFaceFW/fineweb-2
- wikimedia/wikipedia
---

# yuuhi-0.11b: 한국어 전속 메이드 챗봇 (처음부터 학습한 1.1억 GPT)

**tokenizer부터 사전학습, SFT, DPO까지 전부 직접 학습한** 1.1억 파라미터 한국어 GPT입니다.
노트북 GPU 한 장(RTX 5070 Ti Laptop, VRAM 12GB)으로 사전학습에 12시간 7분이 걸렸습니다.

{{include _persona.md}}

## 모델

| 항목 | 값 |
| --- | --- |
| 구조 | GPT-2 형식 decoder (pre-LN, learned 위치 embedding, GELU(tanh), 입출력 가중치 공유). 원래 bias가 없는 모델이라 bias는 0 |
| 크기 | 12층, d_model 768, head 12, context 1,024 token, **약 1.1억 파라미터** |
| tokenizer | 직접 학습한 byte-level BPE 32,000개 (한국어 평균 2.29자/token) |
| 대화 형식 | `<\|system\|>…<\|end\|><\|user\|>…<\|end\|><\|assistant\|>…<\|end\|>` (`apply_chat_template`가 자동으로 만듦) |

## 학습 과정

| 단계 | 데이터 | 설정 | 결과 |
| --- | --- | --- | --- |
| 사전학습 | FineWeb-2 한국어 + 한국어 위키백과, 약 25억 token | lr 6e-4 → 6e-5, 9,536 step, 12시간 7분 | val loss 3.465 |
| SFT | 교사 모델(Mistral)이 캐릭터 설정서대로 만든 합성 대화 8,662개 | 캐릭터 말에만 loss, lr 1e-4, 3 epoch | val loss 1.528 |
| DPO 2회 | 이 모델이 만든 답장 후보 4개를 Mistral이 채점해 고른 (좋은 답, 나쁜 답) 1,765쌍 | β 0.1, lr 2e-6, 매 회 새 후보로 (on-policy) | 길이·형식 위반 0, 채점 5.70 → 6.60 |

{{include _usage.md}}

{{include _eval.md}}

{{include _limits.md}}

## 라이선스와 출처

- 모델 가중치: Apache-2.0
- 사전학습 데이터 출처 표기:
  - [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0, Common Crawl 기반)
  - [한국어 위키백과](https://huggingface.co/datasets/wikimedia/wikipedia) 2023-11-01 덤프 (CC BY-SA 4.0)
- 코드·데이터 생성 과정: GitHub [`pandora7733/maid_Yuuhi`](https://github.com/pandora7733/maid_Yuuhi)
