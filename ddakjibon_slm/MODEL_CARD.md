---
language: [ko]
base_model: kakaocorp/kanana-1.5-8b-instruct-2505
library_name: transformers
tags: [korean, historical-korean, old-hangul, digital-humanities, lora]
---

# 딱지본 SLM (연구용 판)

1910~30년대 딱지본 소설에 적응시킨 한국어 언어모델입니다. 이 폴더에는 바탕 모델 위에 얹는 **학습된 부분만** 들어 있습니다. 바탕 모델은 Hugging Face에서 따로 받습니다.

*English summary: a LoRA (r=16) adaptation of Kanana 1.5 8B Instruct to early-20th-century Korean popular novels (ddakjibon), with 929 added tokens for old-Hangul (Hanyang PUA) characters and split syllables. Research use; evaluated with automatic metrics only.*

## 구성

| 파일 | 내용 |
|---|---|
| `adapter.safetensors` | 모든 `*_proj`의 LoRA(r=16)와 새 토큰 929개의 입력·출력 행 |
| `card.json` | 설정, 새 글자 목록(순서가 토큰 번호), 바탕 모델 스냅숏, 시험 값 |

- **바탕 모델:** `kakaocorp/kanana-1.5-8b-instruct-2505`, 스냅숏 `c963a5f4f6496c749f94064a20b33028b0db9f19` (Apache-2.0)
- **새 토큰:** 한양 PUA 옛 한글 626자와, 바탕 토크나이저가 바이트 조각으로 쪼개던 현대 음절 303자
- **학습:** 딱지본 215권(약 925만 자), 512토큰 구간, LoRA r=16, 학습률 2e-4, 가장 좋은 걸음 1530/4083에서 조기 종료

## 쓰는 법

```bash
pip install -e .            # 저장소 루트에서
python -m ddakjibon_slm.web --model <이 폴더>
```

```python
from ddakjibon_slm import load, to_jamo
slm = load("<이 폴더>")
print(to_jamo(slm.continue_text("화셜 대명 셩화 년간에 …", 200)))
```

GPU 메모리 약 17 GB(bf16)가 필요합니다. CPU에서도 돌지만 느립니다.

## 시험 결과 (시험 책 63권, 학습에 쓰지 않음)

| 시험 | 이 모델 | 학습 전 바탕 모델 |
|---|---|---|
| 글자당 비트(BPC, 낮을수록 좋음) | 3.390 | 5.157 |
| 옛 표기 고르기 정답률 | 0.893 | 0.46 |
| 혼동 짝 오류 고르기 | 0.965 | 0.90 |
| 이야기 잇기(5지선다) | 0.63 | |
| 학습 글 20자 이상 그대로 베끼기 | 0건 | |

## 한계

- 연구용입니다. 모든 판정은 기계 지표이고, 오류 시험의 오류는 인공으로 만들었습니다.
- 오류 찾기는 글자 3-gram보다 조금 나을 뿐입니다(AUC 0.943 대 0.932).
- 생성 글은 실제 글과 표면 통계로 구별됩니다. 원문이나 사료 대용으로 쓰면 안 됩니다.
- 인물·관계 추출(열린 판독)은 쓸 만한 수준에 이르지 못했습니다. 그래서 이 판에는 넣지 않았습니다.
- 학습 말뭉치는 배포하지 않습니다.

자세한 실험과 판정은 저장소의 `EXPERIMENT_SLM.md`와 `RESULTS_SLM.md`를 보세요.
