# 딱지본 연구 · 딱지본 SLM

1910~30년대 한국 대중소설 **딱지본** 303권을 컴퓨터로 읽는 디지털 인문학 연구입니다. 딱지본 문체에 적응시킨 한국어 언어모델(SLM)과, 그것을 브라우저에서 쓰는 웹 화면도 함께 공개합니다.

*Digital-humanities studies of 303 Korean popular novels (ddakjibon, 1910s–30s), and a Korean language model adapted to them, with a small web UI. Documentation is in Korean.*

- **소개 사이트:** https://oj-o.github.io/ddakjibon-research/ (옛 한글 변환기는 설치 없이 바로 쓸 수 있습니다)
- **결과 요약:** [RESULTS_SLM.md](RESULTS_SLM.md) · 설계와 판정 전체: [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md) · 평가 기준의 근거: [docs/EVAL_CRITERIA.md](docs/EVAL_CRITERIA.md)

## 무엇을 할 수 있나

| 기능 | 하는 일 | 필요한 것 |
|---|---|---|
| 이야기 잇기 | 딱지본 문체로 대목의 뒤를 이어 씁니다 | 모델, GPU 권장 |
| 낯선 글자 찾기 | 글자마다 모델이 놀란 정도(비트)를 색으로 칠합니다. 전사 오류나 드문 표기의 후보를 보여 줍니다 | 모델 |
| 옛 한글 변환 | 한양 PUA 옛 한글(글꼴이 없으면 □로 보임)과 표준 옛한글 자모를 서로 바꿉니다 | 없음 (소개 사이트에서 바로) |

## 주요 결과

시험 책 63권은 학습에 쓰지 않았습니다.

| 시험 | 적응 전 | 딱지본 SLM |
|---|---|---|
| 글자당 비트(BPC, 낮을수록 좋음) | 5.157 | **3.390** |
| 옛 표기 고르기 | 0.46 | **0.89** |
| 혼동 짝 오류 고르기 | 0.90 | **0.965** |
| 오류 찾기 AUC (글자 3-gram 0.932) | 0.890 | **0.943** |
| 학습 글 20자 이상 그대로 베끼기 | | 0건 |

- **자료가 가장 큰 변수입니다.** 학습 책을 두 배로 늘리면 0.13~0.20비트가 줄었고, 이는 모델을 2.1B에서 8B로 키운 효과와 비슷합니다. 더 오래 학습하거나 같은 시대의 잡지·신문을 섞는 것으로는 거의 나아지지 않았습니다.
- **표기 처리가 중요합니다.** 옛 한글을 새 토큰으로 넣으면 기본 토크나이저보다 0.10비트 낫습니다. 이득은 옛 한글이 많은 책일수록 큽니다.
- **판독을 대신하지는 못합니다.** 전사·검수를 돕는 도구입니다. 오류 찾기는 값싼 3-gram과 비슷하고, 인물·관계 추출은 쓸 만한 수준에 이르지 못했습니다.

## 쓰는 법

### 1. 설치

Python 3.10 이상이 필요합니다.

```bash
git clone https://github.com/oj-o/ddakjibon-research.git
cd ddakjibon-research
python -m venv .venv && source .venv/bin/activate
pip install torch            # GPU라면 https://pytorch.org/get-started/locally/ 의 명령을 따르세요
pip install -e .
```

### 2. 모델 받기

모델은 두 부분으로 되어 있습니다.

- **바탕 모델:** [kakaocorp/kanana-1.5-8b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505) (Apache-2.0, 약 16 GB). 처음 실행할 때 자동으로 받습니다.
- **학습된 부분:** `adapter.safetensors`(190 MB)와 `card.json`. 한 폴더(예: `model/`)에 둡니다.
  - *공개 준비 중입니다. 올리면 이 자리에 받는 곳을 적습니다.*
  - 자세한 내용은 모델 카드 [ddakjibon_slm/MODEL_CARD.md](ddakjibon_slm/MODEL_CARD.md)에 있습니다.

### 3. 웹 화면

```bash
python -m ddakjibon_slm.web --model model            # 브라우저에서 http://127.0.0.1:7860
python -m ddakjibon_slm.web --no-model               # 모델 없이 옛 한글 변환만
python -m ddakjibon_slm.web --model model --host 0.0.0.0 --port 7860   # 같은 망의 다른 사람도 접속
```

- **GPU:** 메모리 약 17 GB(bf16)가 필요합니다. 처음 불러오는 데 1~3분 걸립니다.
- **CPU:** 메모리 약 40 GB(fp32)가 필요합니다. 글자 점수는 몇 초 걸리지만, 이야기 잇기는 몇 분 걸립니다.
- **공유 주의:** 이 화면에는 로그인 기능이 없습니다. 다른 사람과 함께 쓸 때는 믿을 수 있는 망에서만 여세요.

### 4. 파이썬에서 쓰기

```python
from ddakjibon_slm import load, to_jamo, to_pua

slm = load("model")                       # device="cpu"로 CPU 강제
text = "화셜 대명 셩화 년간에 한 재상이 잇스니"
print(to_jamo(slm.continue_text(text, 200)))             # 기본: 탐욕 생성 + repetition_penalty 1.15
print(to_jamo(slm.continue_text(text, 200, sample=True)))
for ch, bits in slm.surprisal(text): print(ch, round(bits, 1))   # 높을수록 낯선 글자
print(slm.bpc(text))
```

- 옛 한글은 표준 옛한글 자모(예: `ᄒᆞ`)로 넣어도 됩니다. 모델이 배운 PUA 표기로 자동으로 바뀝니다.
- 모델이 내놓는 글은 PUA 표기입니다. `to_jamo`로 바꾸면 보통 글꼴로 볼 수 있습니다.

## 연구 기록

| 연구 | 결과 문서 |
|---|---|
| 딱지본 SLM 제작 | [RESULTS_SLM.md](RESULTS_SLM.md), [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md) |
| 유형과 관계 | [RESULTS_DH.md](RESULTS_DH.md) |
| 인물로 본 서사와 사회 | [RESULTS_CHARACTERS.md](RESULTS_CHARACTERS.md) |
| 고대소설과 신소설의 경계, 본문 재사용 | [RESULTS_BOUNDARY_REUSE.md](RESULTS_BOUNDARY_REUSE.md) |
| 서사 분석과 언어모델 | [RESULTS_NARRATIVE.md](RESULTS_NARRATIVE.md) |
| 추리 딱지본 장르 적응 | [RESULTS_GENRE_TRANSFER.md](RESULTS_GENRE_TRANSFER.md) |
| 평가와 모니터링 방법 | [RESULTS_EVAL_MONITOR.md](RESULTS_EVAL_MONITOR.md) |
| 진행 기록 | [TIMELINE.md](TIMELINE.md), [PROGRESS_LOG.md](PROGRESS_LOG.md) |

- **판정 방식:** 모든 비교는 결과를 보기 전에 판정 규칙을 정해 두고 냈습니다. 평가 단위와 기준은 선행연구에 비추어 다시 검토했습니다([docs/EVAL_CRITERIA.md](docs/EVAL_CRITERIA.md), [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md) §31).
- **실험 재현:** 처음부터 다시 하려면 [REPRODUCE.md](REPRODUCE.md)를 보세요. 원자료 준비, 전처리, 학습 순서가 있습니다.

## 한계와 이용 조건

- **연구용입니다.** 모든 판정은 기계 지표이고, 오류 시험의 오류는 인공으로 만들었습니다.
- **생성 글은 원문이 아닙니다.** 표면 통계만으로도 실제 글과 구별되므로, 사료나 원문 대용으로 쓰면 안 됩니다.
- **말뭉치는 배포하지 않습니다.** 이 저장소에 학습 말뭉치는 들어 있지 않습니다.
- **바탕 모델 조건:** 바탕 모델은 Apache-2.0 조건을 따릅니다.
