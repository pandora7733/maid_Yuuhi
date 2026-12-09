# 유우히 (maid_Yuuhi): 처음부터 만든 한국어 메이드 챗봇 GPT

약 1.1억 파라미터 한국어 GPT를 **tokenizer부터 사전학습, SFT, DPO까지 직접 학습**해,
"주인님"을 모시는 전속 메이드 **아마미야 유우히**와 메신저처럼 대화하는 챗봇을 만든 프로젝트입니다.
같은 데이터로 Google Gemma 3(270M, 1B)도 미세조정해 비교했습니다.

```
사전학습 (한국어 능력) → SFT (캐릭터 말투·대화 형식) → DPO (더 캐릭터답고 규칙을 지키게)
```

```
나: 나 왔어
유우히: 다녀오셨어요 주인님♡
유우히: 오늘도 고생 많으셨어요 ㅠㅠ
유우히: 피곤하시면 바로 쉬셔야죠!
```

학습 하드웨어: RTX 5070 Ti Laptop (VRAM 12GB), WSL2 (RAM 16GB).

## 공개 모델 (Hugging Face)

| 모델 | 크기 | 출발점 | 학습 | 블라인드 채점 |
| --- | --- | --- | --- | ---: |
| [yuuhi-0.11b](https://huggingface.co/{{HF_USER}}/yuuhi-0.11b) | 0.11B | 직접 사전학습 | SFT + DPO 2회 | 6.60 |
| [yuuhi-gemma3-270m](https://huggingface.co/{{HF_USER}}/yuuhi-gemma3-270m) | 0.27B | Gemma 3 270M base | SFT (전체) | 6.10 |
| [yuuhi-gemma3-1b](https://huggingface.co/{{HF_USER}}/yuuhi-gemma3-1b) | 1.0B | Gemma 3 1B base | SFT (LoRA) | 7.03 |

채점: 질문 57개 × 3번 답장을 Mistral Large 4가 모델 이름을 가리고 1–10점으로 매긴 평균. 자세한 비교는 [학습 기록 10장](docs/training/README.md#10-비교-실험-gemma-3).

### 바로 대화해 보기

transformers만 있으면 됩니다 (이 저장소 코드 불필요).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{{HF_USER}}/yuuhi-0.11b"          # 또는 yuuhi-gemma3-270m, yuuhi-gemma3-1b
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)
messages = [{"role": "system", "content": "오늘: 금요일 저녁."}, {"role": "user", "content": "나 왔어"}]
x = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
y = model.generate(**x)
print(tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
```

이 저장소의 터미널 채팅 프로그램으로도 대화할 수 있습니다 (여러 턴, 요일·시간 자동 입력).

```bash
python scripts/chat.py --ckpt runs/dpo_r2/best_model.pt        # 직접 학습한 checkpoint
python scripts/chat.py --ckpt hf_export/yuuhi-gemma3-1b         # Hugging Face 형식 폴더
```

## 진행 상황

단계별 상세 기록(데이터, 설정, 결과)은 **[학습 과정 기록](docs/training/README.md)** 에 남깁니다.

| 단계 | 상태 |
| --- | --- |
| 환경 점검, tokenizer, 데이터 전처리, 사전학습 | 완료 (2.5B token, 12시간 7분, val loss 3.465) |
| 캐릭터 설정서 (`docs/character_sheet.md`) | 완료 (아마미야 유우히, 예시 대화 25개) |
| SFT 데이터 합성 + SFT | 완료: 총 8,662개 합성, SFT 2차 `runs/sft_v2` (val 1.528) |
| DPO 코드 + 선호 데이터 | 완료: 2회 반복 DPO, 최종 모델 `runs/dpo_r2/best_model.pt` |
| Gemma 3 비교 실험 | 완료: 같은 SFT 데이터로 Gemma 3 270M·1B 학습 후 블라인드 채점 (학습 기록 10장) |
| 채팅 인터페이스 | 터미널 채팅 (`scripts/chat.py`) |
| 배포 | Hugging Face 모델 3개 (`scripts/export_hf.py`, `scripts/upload_hf.py`) |

## 설치

```bash
conda activate ko-gpt-maid        # torch 2.11 + CUDA 12.8 (RTX 50 시리즈는 CUDA 12.8 이상 필요)
pip install -r requirements.txt
python scripts/check_env.py       # GPU·RAM·swap·디스크·WSL 설정 점검 + 학습 시간 추정
```

## API 키 설정 (`.env`)

SFT 대화 합성(`synth_sft.py`)과 DPO 채점(`dpo_judge.py`)은 교사 모델 API를 씁니다.
기본은 [NVIDIA NIM](https://build.nvidia.com)의 무료 API(OpenAI 호환)입니다. 키는 **`.env` 파일에서만** 읽습니다.

1. 키 발급: https://build.nvidia.com 로그인 → 아무 모델 페이지 → **Get API Key** (`nvapi-`로 시작)
2. `.env` 만들기

   ```bash
   cp .env.example .env
   chmod 600 .env          # 나만 읽을 수 있게 (선택)
   ```

3. `.env`에 키 넣기. **키는 몇 개든 넣은 만큼 자동으로 인식**합니다.

   ```dotenv
   NVIDIA_API_KEY=nvapi-첫번째키
   NVIDIA_API_KEY_2=nvapi-두번째키
   NVIDIA_API_KEY_3=nvapi-세번째키
   # 더 있으면 NVIDIA_API_KEY_4, _5, ... 계속. 번호가 비어도 됨. 한 줄로: NVIDIA_API_KEYS=nvapi-a,nvapi-b
   ```

4. 확인: 실행하면 맨 처음에 인식한 키 개수가 나옵니다 (키는 가려서 표시).

   ```bash
   python scripts/synth_sft.py --list-models
   # [키] 3개 인식: nvapi-…AbCd, nvapi-…EfGh, nvapi-…IjKl
   ```

- 키마다 동시 요청 수(`--workers`)와 분당 요청 수(`--rpm`, 무료 한도 40보다 낮은 35)를 **따로** 적용합니다.
  그래서 키가 2개면 약 2배, 4개면 약 4배 빠르게 만듭니다. 한 키가 한도에 걸리면 그 키만 쉬고 나머지는 계속합니다.
- `.env`는 `.gitignore`에 들어 있어 git에 올라가지 않습니다. 키를 코드, 명령줄, 채팅에 붙여 넣지 마세요.
- 터미널에서 `export NVIDIA_API_KEY=...`로 넣은 값이 있으면 `.env`보다 우선합니다.
- 다른 OpenAI 호환 API를 쓰려면 `.env`에 `SYNTH_BASE_URL=...`을 넣습니다.

## 데이터 만들기와 학습 순서

이 저장소에는 결과 데이터가 들어 있어(`data/sft/synth*/dialogs.jsonl`, `data/dpo/*.jsonl`) 합성 단계를 건너뛰고 바로 학습할 수도 있습니다.

```bash
# 1) SFT 대화 합성 (API 키 필요). 중간에 끊겨도 같은 명령으로 이어 감
python scripts/synth_sft.py --model mistralai/mistral-large-4-1t-a52b --n 20 --out data/sft/trial    # 시험
python scripts/synth_sft.py --model mistralai/mistral-large-4-1t-a52b --n 6000 --out data/sft/synth
python scripts/synth_status.py data/sft/synth --watch 10                                            # 진행 현황

# 2) SFT (GPU)
python scripts/prepare_sft.py --inputs data/sft/synth data/sft/synth2 data/sft/synth_boost --out data/sft/tokens
python scripts/sft.py --out runs/sft

# 3) DPO: 후보 생성(GPU) → 교사 채점(API 키) → 쌍 만들기 → 학습(GPU)
python scripts/dpo_sample.py --ckpt runs/sft/best_model.pt
python scripts/dpo_judge.py --model mistralai/mistral-large-4-1t-a52b --extra-body '{"reasoning_effort":"low"}'
python scripts/prepare_dpo.py
python scripts/dpo.py --init runs/sft/best_model.pt --out runs/dpo

# 4) (비교 실험) Gemma 3를 같은 데이터로 SFT
python scripts/gemma_sft.py --model unsloth/gemma-3-270m --out runs/gemma270m_sft
python scripts/gemma_sft.py --model unsloth/gemma-3-1b-pt --out runs/gemma1b_sft --lora 16 --grad-ckpt
```

각 단계의 설정, 이유, 결과는 [학습 과정 기록](docs/training/README.md) 6–10장에 있습니다.

## Hugging Face에 올리기

```bash
# 1) 업로드용 폴더 만들기 (변환 + 검증 + 설명서 + 시험 생성)
python scripts/export_hf.py ours  --ckpt runs/dpo_r2/best_model.pt --out hf_export/yuuhi-0.11b
python scripts/export_hf.py gemma --ckpt runs/gemma270m_sft/best    --out hf_export/yuuhi-gemma3-270m
python scripts/export_hf.py gemma --ckpt runs/gemma1b_sft/best      --out hf_export/yuuhi-gemma3-1b

# 2) 올리기: .env에 HF_TOKEN=hf_... (Write 권한) 를 넣거나 `hf auth login` 후
python scripts/upload_hf.py              # 기본은 비공개 저장소. 공개는 --public
```

- 직접 만든 모델은 구조가 GPT-2와 같아 `GPT2LMHeadModel`로 변환합니다(없던 bias는 0). 변환 뒤 원래 모델과 logits가 같은지 확인합니다.
- 세 모델 모두 tokenizer에 `chat_template`을 넣어, `apply_chat_template`가 학습 때와 token 단위로 같은 프롬프트를 만듭니다.
- 모델 설명서 원본: `docs/hf/`

## 사전학습 순서

```bash
# 0) 시험 실행: 몇 분 안에 전체 흐름이 도는지 확인 (아래 "시험 실행" 참고)

# 1) tokenizer 학습 (vocab 32,000, 약 1억 자 샘플, 30분~1시간)
python scripts/train_tokenizer.py

# 2) 데이터 token화 → data/tokens/<소스>/{train,val}.bin (수 시간, 중간에 끊겨도 이어 감)
python scripts/prepare_data.py

# 3) 사전학습 (끊겨도 이어 감)
#    실측: --compile 사용 시 약 70k tok/s (vocab 4,000 시험 기준). vocab 32,000이면 조금 느려져 약 12~15시간 예상
bash scripts/run_pretrain.sh --preset small120m --out runs/pretrain --compile

# 4) 결과 확인
python scripts/generate.py --ckpt runs/pretrain/latest.pt --prompt "오늘 하루는"
```

중단하려면 Ctrl+C를 **한 번** 누르세요. 현재 step을 마치고 저장한 뒤 종료합니다.
같은 명령을 다시 실행하면 이어서 학습합니다.

### 시험 실행 (본 학습 전에 꼭)

```bash
python scripts/train_tokenizer.py --sources wiki_ko --vocab-size 4000 --sample-chars 5000000 --out artifacts/tok_test.json
python scripts/prepare_data.py --sources wiki_ko --tokenizer artifacts/tok_test.json --out data/tokens_test --limit-tokens 3000000
python scripts/pretrain.py --preset tiny --tokenizer artifacts/tok_test.json --data data/tokens_test --out runs/tiny
```

## 데이터

| 소스 | 내용 | 라이선스 | 받는 법 |
| --- | --- | --- | --- |
| `fineweb2_ko` | 웹 한국어 (FineWeb-2 `kor_Hang`) | ODC-By 1.0 | 자동 다운로드 |
| `wiki_ko` | 한국어 위키백과 (2023-11) | CC BY-SA 4.0 | 자동 다운로드 |
| `dialog_local` | 메신저·일상 대화 말뭉치 | 각 기관 약관 | 직접 신청 후 `data/raw/dialog/`에 넣기 ([안내](data/raw/dialog/README.md)) |

비율은 `kogpt/config.py`의 `TrainConfig.mix`에서 바꿉니다. 없는 소스는 자동으로 빠집니다.

## 넣어 둔 안전장치

| 문제 | 대비 |
| --- | --- |
| 시스템 RAM 부족 | token을 uint16 파일로 저장하고 memmap으로 필요한 부분만 읽음. 전처리는 파일 단위 스트리밍. tokenizer 학습은 여유 RAM 감시. 학습 중 여유 RAM이 1GB 아래면 저장 후 안전 종료 |
| VRAM 부족 | 시작할 때 맞는 micro batch를 자동 탐색(VRAM 85%까지). 학습 중 OOM이 나면 micro batch를 반으로 줄이고 같은 step 재시도. `--grad-ckpt` 옵션 |
| 학습 중 꺼짐 (오류, 재부팅, 정전) | 20분마다 원자적 저장(latest.pt), 1000 step마다 보관본. 같은 명령으로 정확히 이어서 학습. `run_pretrain.sh`가 예기치 않은 종료 시 자동 재시작 |
| 전처리 중 꺼짐 | 파일 단위 커밋. 다시 실행하면 커밋되지 않은 부분을 잘라 내고 이어 감 |
| 네트워크 오류 | 다운로드를 지수 백오프로 재시도 |
| 디스크 부족 | 처리한 원본은 바로 삭제. 저장 전 여유 공간 확인 |
| NaN / 발산 | 해당 step 건너뜀. 연속 5번이면 정상 checkpoint를 보존한 채 중단 |
| Windows 절전 | `run_pretrain.sh`가 학습 중 절전을 막음 (덮개 닫기는 전원 설정에서 따로) |
| 발열·속도 저하 | 처리 속도가 절반 아래로 떨어지면 경고. GPU 온도 로그 |
| tokenizer·모델 불일치 | 데이터와 checkpoint에 tokenizer 지문을 기록해, 다르면 실행을 거부 |

## 코드로 막을 수 없는 것 (직접 설정)

- `.wslconfig`의 memory·swap 늘리기 (`check_env.py`가 권장값을 알려 줌)
- 전원 연결, 전원 모드 '최고 성능', 덮개를 닫을 때 '아무것도 안 함'
- 학습 기간 동안 Windows Update 일시 중지
- NVIDIA 제어판의 'CUDA - 시스템 메모리 폴백 정책'을 '사용 안 함'으로 (VRAM이 넘칠 때 조용히 느려지지 않고 OOM이 나서 자동 조정이 동작함)

## 폴더 구조

```
kogpt/        모델·대화 형식·데이터·checkpoint·API 키(.env) 모듈
scripts/      사전학습(train_tokenizer, prepare_data, pretrain) / SFT(synth_sft, prepare_sft, sft)
              DPO(dpo_sample, dpo_judge, prepare_dpo, dpo) / Gemma 비교(gemma_sft, compare_eval)
              사용·배포(chat, export_hf, upload_hf)
docs/         캐릭터 설정서, 대화 형식, 학습 과정 기록, Hugging Face 모델 설명서(hf/)
tests/        pytest
data/sft/     합성 SFT 대화 (synth*/dialogs.jsonl)
data/dpo/     DPO 후보 답장과 교사 채점 (*.jsonl)
artifacts/    tokenizer.json
.env.example  API 키 예시 (실제 키는 .env, git 제외)
data/raw, data/tokens*, runs/, hf_export/   ← git 제외 (용량이 크거나 다시 만들 수 있음)
```

## 라이선스와 출처

- 사전학습 데이터: [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (ODC-By 1.0), [한국어 위키백과](https://huggingface.co/datasets/wikimedia/wikipedia) (CC BY-SA 4.0)
- 합성 대화·채점 데이터: NVIDIA NIM을 통해 Mistral 모델로 생성
- Gemma 파생 모델: [Gemma Terms of Use](https://ai.google.dev/gemma/terms)
