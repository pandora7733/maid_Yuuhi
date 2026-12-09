## 평가 (같은 SFT 데이터로 학습한 4개 모델 비교)

질문 57개(고정 34 + DPO에 쓰지 않은 보류 23) × 3번 답장을 Mistral Large 4가 **모델 이름을 가리고** 1–10점으로 채점했습니다.

| 모델 | 크기 | 글자당 bit ↓ | 점수 전체 | 고정 질문 | 보류 질문 |
| --- | --- | ---: | ---: | ---: | ---: |
| 우리 모델 SFT | 0.11B | 1.187 | 5.70 | 6.19 | 4.99 |
| [yuuhi-0.11b](https://huggingface.co/{{HF_USER}}/yuuhi-0.11b) (SFT + DPO) | 0.11B | 1.299 | 6.60 | **7.23** | 5.68 |
| [yuuhi-gemma3-270m](https://huggingface.co/{{HF_USER}}/yuuhi-gemma3-270m) | 0.27B | 1.107 | 6.10 | 6.51 | 5.49 |
| [yuuhi-gemma3-1b](https://huggingface.co/{{HF_USER}}/yuuhi-gemma3-1b) | 1.0B | **1.023** | **7.03** | 7.21 | **6.77** |

- 글자당 bit: 검증 대화 454개에서 캐릭터 말을 얼마나 잘 예측하는지 (tokenizer가 달라도 비교 가능).
- 자세한 과정과 유형별 결과는 GitHub 저장소의 `docs/training/README.md` 10장에 있습니다.
