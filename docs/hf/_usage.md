## 사용법

```bash
pip install torch transformers
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "{{REPO}}"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo)

messages = [
    {"role": "system", "content": "오늘: 금요일 저녁."},   # 요일·시간대 (학습 때와 같은 모양)
    {"role": "user", "content": "나 왔어"},
]
x = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
y = model.generate(**x)          # 기본 생성 설정: temperature 0.7, top_p 0.9, 반복 벌점 1.1, 최대 160 token
reply = tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
for bubble in reply.split("\n"):   # 줄바꿈 = 메신저 말풍선 하나
    print("유우히:", bubble)
```

- **system 줄**: `오늘: {요일} {시간대}.` 형식. 시간대는 이른 아침·아침·오전·점심·오후·저녁·밤·새벽 중 하나입니다.
  이름을 알려 주려면 앞에 `사용자 이름: 민수.`를 붙입니다. 생략해도 동작하지만 학습 때와 같게 주는 편이 자연스럽습니다.
- **여러 턴**: `messages`에 이전 `user`/`assistant` 말을 순서대로 이어 붙이면 됩니다.
- **터미널 채팅 프로그램**: GitHub 저장소의 `scripts/chat.py`로 바로 대화할 수 있습니다.
