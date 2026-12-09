---
language:
- ko
license: gemma
library_name: transformers
pipeline_tag: text-generation
base_model: google/gemma-3-1b-pt
tags:
- korean
- roleplay
- chat
- gemma3
---

# yuuhi-gemma3-1b: 한국어 전속 메이드 챗봇 (Gemma 3 1B 미세조정)

Google **Gemma 3 1B base 모델**(10억 파라미터)을, 직접 만든 1.1억 모델([yuuhi-0.11b](https://huggingface.co/{{HF_USER}}/yuuhi-0.11b))과
**같은 SFT 데이터**로 미세조정한 비교 실험 모델입니다. DPO는 하지 않았습니다.

{{include _persona.md}}

## 학습

| 항목 | 값 |
| --- | --- |
| 출발 모델 | `google/gemma-3-1b-pt` (대화 미세조정이 안 된 base 모델, 공개 사본 `unsloth/gemma-3-1b-pt`에서 받음) |
| 데이터 | 교사 모델(Mistral)이 캐릭터 설정서대로 만든 합성 대화 8,662개 (학습 8,208 / 검증 454) |
| 방식 | LoRA r=16 / alpha 32 (모든 선형층, 1,300만 개 학습) 후 원래 가중치에 합침, lr 2e-4 |
| 설정 | 캐릭터 말에만 loss, 3 epoch, 32대화/step, 770 step, RTX 5070 Ti Laptop GPU(12GB)에서 30분 |
| 결과 | 검증 loss 1.094 |
| 대화 형식 | Gemma 공식 턴 형식. system 줄은 첫 사용자 말 앞에 빈 줄을 두고 붙임 (`apply_chat_template`가 자동으로 만듦) |

{{include _usage.md}}

{{include _eval.md}}

{{include _limits.md}}

## 라이선스

Gemma is provided under and subject to the Gemma Terms of Use found at [ai.google.dev/gemma/terms](https://ai.google.dev/gemma/terms).
이 모델은 Gemma의 파생 모델이므로 같은 이용 약관과 [금지 용도 정책](https://ai.google.dev/gemma/prohibited_use_policy)을 따라야 합니다.

코드·데이터 생성 과정: GitHub [`pandora7733/maid_Yuuhi`](https://github.com/pandora7733/maid_Yuuhi)
