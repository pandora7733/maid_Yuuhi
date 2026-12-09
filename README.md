# ko-gpt-maid

약 1.1억 파라미터 한국어 GPT를 처음부터 학습해, 메이드 카페 메이드이자 여자친구인 캐릭터와
인스타 DM처럼 대화하는 챗봇을 만드는 프로젝트입니다.

```
사전학습 (한국어 능력) → SFT (캐릭터 말투·대화 형식) → 강화학습/DPO (더 캐릭터답고 자연스럽게)
```

목표 하드웨어: RTX 5070 Ti Laptop (VRAM 12GB), WSL2 (RAM 16GB).

## 진행 상황

단계별 상세 기록(데이터, 설정, 결과)은 **[학습 과정 기록](docs/training/README.md)** 에 남깁니다.

| 단계 | 상태 |
| --- | --- |
| 환경 점검, tokenizer, 데이터 전처리, 사전학습 | 완료 (2.5B token, 12시간 7분, val loss 3.465) |
| 캐릭터 설정서 (`docs/character_sheet.md`) | 완료 (아마미야 유우히, 예시 대화 25개) |
| SFT 데이터 합성 + SFT | 완료: 총 8,662개 합성, SFT 2차 `runs/sft_v2` (val 1.528) |
| DPO 코드 + 선호 데이터 | 완료: 2회 반복 DPO, 최종 모델 `runs/dpo_r2/best_model.pt` |
| Gemma 3 비교 실험 | 완료: 같은 SFT 데이터로 Gemma 3 270M·1B 학습 후 블라인드 채점 (학습 기록 10장) |
| 채팅 인터페이스 | 터미널 채팅 완료 (`python scripts/chat.py --ckpt runs/dpo_r2/best_model.pt`, Gemma는 `--ckpt runs/gemma1b_sft/best`) |

## 설치

```bash
conda activate ko-gpt-maid        # torch 2.11 + CUDA 12.8 (RTX 50 시리즈는 CUDA 12.8 이상 필요)
pip install -r requirements.txt
python scripts/check_env.py       # GPU·RAM·swap·디스크·WSL 설정 점검 + 학습 시간 추정
```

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
kogpt/        모델·데이터·checkpoint·모니터링 모듈
scripts/      check_env, train_tokenizer, prepare_data, pretrain, run_pretrain.sh, generate
docs/         캐릭터 설정서, 대화 형식
tests/        pytest
data/         raw(원본), cache(임시 다운로드), tokens(token 파일)   ← git 제외
artifacts/    tokenizer.json                                        ← git 제외
runs/         checkpoint, 로그                                      ← git 제외
```
