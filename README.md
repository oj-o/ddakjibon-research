# 딱지본 연구 · 딱지본 SLM

1910~30년대 한국 대중소설 **딱지본** 303권을 컴퓨터로 읽는 디지털 인문학 연구입니다. 딱지본 문체에 적응시킨 한국어 언어모델(SLM)도 만들었습니다. 모델 파일은 공개하지 않고, 웹 화면에서 쓸 수 있게 했습니다.

*Digital-humanities studies of 303 Korean popular novels (ddakjibon, 1910s–30s), and a Korean language model adapted to them, usable through a web page (the model files are not distributed). Documentation is in Korean.*

- **웹에서 바로 쓰기:** <!--demo-->https://blogs-peers-cruz-zen.trycloudflare.com<!--/demo--> (연구 서버에서 돕니다. 서버를 다시 켜면 주소가 바뀌며, 바뀌면 여기와 소개 사이트에 새 주소를 적습니다)
- **소개 사이트:** https://oj-o.github.io/ddakjibon-research/ (옛 한글 변환기는 설치 없이 바로 쓸 수 있습니다)
- **연구의 틀(목적·의의·실패 이유·한계·향후 연구, 판정마다 고침):** [FRAME_SLM.md](FRAME_SLM.md)
- **결과 요약:** [RESULTS_SLM.md](RESULTS_SLM.md) · 설계와 판정 전체: [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md) · 평가 기준의 근거: [docs/EVAL_CRITERIA.md](docs/EVAL_CRITERIA.md) · 해외 선행연구(서브컬처+ML)와 연구 목적·시사점: [docs/LITERATURE_SUBCULTURE_ML.md](docs/LITERATURE_SUBCULTURE_ML.md) · 국내 서브컬처 ML 연구방법론과 모델 측면 요건: [docs/LITERATURE_KR_SUBCULTURE_ML.md](docs/LITERATURE_KR_SUBCULTURE_ML.md)

## 무엇을 할 수 있나

| 기능 | 하는 일 |
|---|---|
| 이야기 잇기 | 딱지본 문체로 대목의 뒤를 이어 씁니다 |
| 낯선 글자 찾기 | 글자마다 모델이 놀란 정도(비트)를 색으로 칠합니다. 전사 오류나 드문 표기의 후보를 보여 줍니다 |
| 빈칸 | 본문 한 곳을 `[]`로 비우고 후보를 넣으면, 가장 딱지본답게 읽히는 순서로 매깁니다. 표기, 판독이 갈리는 글자, 이본의 어구 고르기에 씁니다 |
| 비교 | 여러 대목(최대 6개)의 글자당 비트를 견줍니다. 낮을수록 딱지본에 흔한 글입니다 |
| 옛 한글 변환 | 한양 PUA 옛 한글(글꼴이 없으면 □로 보임)과 표준 옛한글 자모를 서로 바꿉니다. 소개 사이트에서는 서버 없이 브라우저 안에서 돕니다 |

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

### 1. 웹 화면 (설치 필요 없음)

<!--demo-->https://blogs-peers-cruz-zen.trycloudflare.com<!--/demo-->에 들어가 탭을 고릅니다.

- **이야기 잇기:** 딱지본 문체의 대목을 넣고 길이를 정한 뒤 '이어 쓰기'를 누릅니다.
  - 기본은 nucleus 표본 생성(top-p 0.95)이라 매번 다른 글이 나옵니다(§39에서 글자당 비트와 반복 비율이 실제 글에 가장 가까운 방식). '고정 생성'을 켜면 같은 입력에 늘 같은 글(탐욕 생성 + 반복 억제)이 나옵니다.
  - 공개 화면은 CPU에서 돌기 때문에 최대 150자이고 40초 안팎 걸립니다. 모델을 합쳐 OpenVINO 8비트로 돌립니다(품질 차 없음, [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md) §41).
- **낯선 글자 찾기:** 대목(최대 4,000자)을 붙여 넣고 '점수 매기기'를 누릅니다.
  - 진하게 칠해진 글자일수록 모델이 낯설어한 글자입니다. 상위 10자리를 앞뒤 글과 함께 보여 줍니다.
  - 후보를 좁히는 보조 도구이니, 판단은 원본 대조로 하세요.
- **빈칸:** 본문에 `[]`를 하나 넣고, 후보를 쉼표로 적은 뒤 '비교'를 누릅니다. 빈칸 앞뒤 150자로 후보마다 전체 비트를 잽니다. 1비트 차이는 두 배 그럴듯하다는 뜻입니다.
- **비교:** 대목을 한 줄에 하나씩 넣고 '비교'를 누릅니다. 길이가 비슷한 대목끼리 견주세요.
- **API와 CSV:** 화면 위쪽 'API' 단추에 `curl`과 Python 예시가 있습니다. 낯선 글자, 빈칸, 비교 결과는 CSV로 받을 수 있습니다.
- **옛 한글 변환:** PUA 글자와 표준 자모를 서로 바꿉니다.
- **입력:** 옛 한글은 표준 옛한글 자모(예: `ᄒᆞ`)로 넣어도 됩니다.
- **이용 제한:** 한 사람이 10분에 모델 요청을 20번까지 보낼 수 있습니다. 넣은 글은 저장하지 않습니다.
- **주의:** 연구 서버에서 도는 화면이라, 서버를 손볼 때는 잠시 멈추거나 주소가 바뀔 수 있습니다.

### 2. 옛 한글 변환기만 내 컴퓨터에서

모델 없이 변환기만 쓸 수 있습니다.

```bash
git clone https://github.com/oj-o/ddakjibon-research.git
cd ddakjibon-research && pip install -e .
python -m ddakjibon_slm.web --no-model        # http://127.0.0.1:7860
python -c "from ddakjibon_slm import to_jamo; print(to_jamo(open('본문.txt', encoding='utf-8').read()))"
```

### 모델 파일에 대해

학습된 모델 파일은 공개하지 않습니다. 웹 화면에서만 쓸 수 있습니다.

- **모델 구성:** 바탕 모델 [kakaocorp/kanana-1.5-8b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505)(Apache-2.0)에 LoRA r=16과 새 토큰 929개를 얹었습니다.
- **더 자세히:** 모델 카드는 [ddakjibon_slm/MODEL_CARD.md](ddakjibon_slm/MODEL_CARD.md)에 있습니다.
- **코드:** 웹 화면과 불러오기 코드(`ddakjibon_slm/`)는 공개합니다.

## 연구 기록

| 연구 | 결과 문서 |
|---|---|
| 딱지본 SLM 제작 | [FRAME_SLM.md](FRAME_SLM.md), [RESULTS_SLM.md](RESULTS_SLM.md), [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md), [FEASIBILITY_MULTIMODAL.md](FEASIBILITY_MULTIMODAL.md) |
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
- **라이선스:** 코드는 [Apache-2.0](LICENSE), 문서와 분석 결과는 CC BY 4.0입니다. 모델 파일과 학습 말뭉치는 배포하지 않습니다. 자세한 것은 [TERMS.md](TERMS.md).
- **비용:** 웹 화면은 연구 서버의 CPU에서 모델을 직접 돌리고 외부 유료 API를 쓰지 않습니다. 쓰는 사람에게 요금이나 크레딧이 들지 않습니다.
- **쉬운 설명:** [docs/easy.html](https://oj-o.github.io/ddakjibon-research/easy.html)
