# 딱지본 추리소설 분석 및 모델 학습 세션 보고서

작성 기준: 2026-12-15  
주요 주제: 딱지본 자료의 연구 목적, 국립중앙도서관 추리탐정소설 분류 대조, 추리소설 전용 코퍼스 구축, 문자 언어모델 학습·평가, 모델 활용 및 한계

## 1. 보고서 범위와 핵심 결론

이 문서는 본 세션에서 확인하고 실행한 분석·처리·학습·평가 과정을 정리한다. 기존 프로젝트의 연구 설계에 추리소설 장르 분석을 더하고, 국립중앙도서관의 「추리탐정소설」 목록과 로컬 코퍼스를 대조해 장르 전용 자료를 만들었다. 전용 문자 Transformer를 처음부터 10,000 step까지 학습했으며, validation 성능이 가장 좋았던 2,500 step checkpoint와 최종 checkpoint를 각각 평가했다.

핵심 결과:

- 국립중앙도서관 목록에는 13편이 있었고, 로컬 코퍼스에서는 그중 9개 제목에 해당하는 10개 문서를 찾았다. 「구의산」 판본이 2개이기 때문이다.
- 분류 코퍼스는 원문 기준 542,104자, 9개 작품군으로 구성되었다.
- 작품군 단위 분할은 train 8문서, validation 1문서, test 1문서였다.
- 추리소설 전용 모델은 10,000 step까지 학습했지만, validation 손실은 2,500 step 이후 대체로 악화되어 과적합 양상을 보였다.
- 시험 작품 「名金」의 BPC는 best checkpoint 8.1782, 최종 checkpoint 16.7055였다. 같은 시험 작품의 문자 bigram 기준선은 8.3505였다.
- 시험 작품이 하나뿐이므로 장르 전반에 대한 성능 우위나 통계적 일반화를 주장할 수 없다. 결과는 소규모 탐색 실험으로 해석해야 한다.

## 2. 출발점: 기존 연구 목적과 자료

기존 프로젝트는 다음 질문을 다룬다.

> 근대 딱지본만 학습한 소형 언어모델이 미학습 작품에서 시대 언어의 통계적 패턴을 얼마나 학습하는가?

프로젝트의 원 코퍼스는 TXT 문서 306건, 총 16,686,138자다. 기존 전처리 산출물에서는 작품 단위로 train 245건, validation 30건, test 31건을 배정했다. 전체 코퍼스에는 페이지 표식, OCR 오차, PUA 문자가 남아 있으며, 기존 문서의 기본 연구 방침은 원문에 가까운 표기를 보존하는 것이다. 자세한 전체 연구 설계는 [RESEARCH_METHOD.md](RESEARCH_METHOD.md), 전체 파이프라인 안내는 [README.md](README.md)에 있다.

원 코퍼스 전체 모델은 문자 단위 causal Transformer로 학습했다. 주요 설정은 context 256, width 384, layer 6, head 6, dropout 0.1, 학습 10,000 step이다. 기존 전체 모델 시험 BPC는 5.7545였고, validation에서 선택한 문자 bigram의 시험 BPC는 7.2300이었다. 작품군 단위 paired bootstrap의 개선 추정치는 1.4755 BPC(95% CI 1.3528–1.5762)였다. 이는 원 코퍼스 전체 결과이며 추리소설 전용 실험과 구분해야 한다.

## 3. 추리소설 분류 기준과 목록 대조

### 출처

사용자가 제공한 국립중앙도서관 디지털컬렉션의 「한글판 딱지본소설」 중 「추리탐정소설」 분류 목록을 사용했다.

- [국립중앙도서관 추리탐정소설 목록](https://www.nl.go.kr/NL/contents/N20103000000.do?schM=contList&page=1&schOpt1=CA0000000022&schOpt2=CA0000000024&schOpt3=04&schOpt5=&schFld=0&schStrSub=&viewCount=48&ordBy=asc#cont_banner)

목록 페이지에서 제목 13편을 확인했다. 첫 탐색에서는 몇 개의 제목·키워드를 중심으로 6편만 후보로 찾았으나, 이후 공식 목록 전체와 정규화·OCR 표기 차이를 포함해 다시 대조했다. 그러므로 초기 6편 목록은 전체 분류 결과가 아니며, 최종 코퍼스 구축에는 전체 목록 대조 결과를 적용했다.

### 공식 목록 13편 및 코퍼스 매칭

| 국립중앙도서관 분류 제목 | 로컬 코퍼스 매칭 | 문서 ID / 비고 |
|---|---|---|
| 명금 | 있음 | `CNTS-00047818588`, 표제 `(探偵冒險小說)名金` |
| 血淚의 美人(혈누의 미인) | 없음 | 현재 처리된 코퍼스에서 일치 문서를 찾지 못함 |
| 雙玉笛(쌍옥적) | 있음 | `CNTS-00047818606`, 표제 `쌍옥뎍` |
| 지킬과 하이드 | 있음 | `CNTS-00047818935`, 표제 `(小說)지킬과 하이드` |
| 暗夜의 총소리(암야의 총소리) | 없음 | 현재 처리된 코퍼스에서 일치 문서를 찾지 못함 |
| (偵探小說) 黑衣盜(흑의도) | 없음 | 현재 처리된 코퍼스에서 일치 문서를 찾지 못함 |
| 斷髮令(단발령) | 있음 | `CNTS-00047818636`, 표제 `(신소셜)단발녕` |
| 指環黨(지환당) | 있음 | `CNTS-00047818753`, 표제 `지환당` |
| 신랑의 보쌈 | 있음 | `CNTS-00047818506`, 표제 `신랑의보쌈` |
| 三快亭(삼쾌졍) | 없음 | 현재 처리된 코퍼스에서 일치 문서를 찾지 못함 |
| 西海風波(셔해풍파) | 있음 | `CNTS-00047818697`, 표제 `셔해풍파` |
| 우중행인 | 있음 | `CNTS-00047818599`, 코퍼스 표기는 `우즁행인` |
| 구의산 | 있음, 2문서 | `CNTS-00047818672`(1920), `CNTS-00047818817`(1922) |

최종적으로 공식 목록의 9개 제목에 해당하는 문서 10건, 정규화된 작품군 9개를 찾았다. 목록 중 4개 제목은 현재 처리된 자료에서 찾지 못했다. “찾지 못함”은 제공된 로컬 자료 안에서의 결과이지, 원본 자료 전체에 작품이 존재하지 않는다는 뜻은 아니다.

분류 결과와 로컬 레코드 ID는 [classification.json](data/mystery/classification.json)에 저장했다. 이 파일은 공식 목록 제목과 실제 매칭 레코드 ID를 기록한다.

### 매칭된 문서 상세

| 표제(코퍼스 표기) | 저자 메타데이터 | 발행년 | 원문 문자 수 | 원 분할 |
|---|---|---:|---:|---|
| 신랑의보쌈 | 박건회 | 1917 | 44,766 | train |
| (探偵冒險小說)名金 | 윤병조 | 1920 | 31,839 | test |
| 우즁행인 | 이해조 | 1913 | 112,291 | train |
| 쌍옥뎍 | 김용준 | 1917 | 54,686 | train |
| (신소셜)단발녕 | 지송욱 | 1913 | 60,048 | train |
| (新小說)구의산 | 이해조 | 1920 | 43,794 | train |
| 셔해풍파 | 이상춘 | 1914 | 43,259 | train |
| 지환당 | 민준호 | 1912 | 59,268 | train |
| (新小說)구의산 | 이해조 | 1922 | 44,993 | train |
| (小說)지킬과 하이드 | Stevenson, Robert Louis, 원두우부인 | 1921 | 47,160 | train |

표제·저자·연도는 로컬 JSON 메타데이터를 그대로 요약한 것이다. 특히 재간행, 번역·번안, 동일 작품 판본 관계는 메타데이터만으로 완전히 확정하지 않았다. 「구의산」 두 권본은 같은 작품으로 묶어 동일 split에 배정했다.

## 4. 전용 코퍼스 생성 과정

공식 목록과 로컬 레코드 대조를 바탕으로 전용 생성 스크립트 [prepare_mystery_corpus.py](scripts/prepare_mystery_corpus.py)를 추가했다. 스크립트는 매칭한 CNTS 레코드 ID를 이용해 원본 처리 자료에서 문서를 선별하고, 장르 레이블을 부여한 뒤 작품군 단위로 다시 분할한다.

재현 명령:

```bash
python scripts/prepare_mystery_corpus.py
```

기본 입력·출력은 다음과 같다.

- 입력: `data/processed/documents.jsonl`
- 출력: `data/mystery/`
- seed: 1729
- 작품군 배정: `seed:work_key`의 SHA-256 순서와 문서 수 누적 비율을 이용해 train/valid/test를 대략 80/10/10으로 분할

결과:

| 분할 | 문서 수 | 작품군 수 | 문자 수(분할 TXT의 구분 줄 포함) | 작품군 |
|---|---:|---:|---:|---|
| train | 8 | 7 | 451,013 | 지킬과 하이드, 구의산, 셔해풍파, 신랑의 보쌈, 단발령, 쌍옥뎍, 우즁행인 |
| validation | 1 | 1 | 59,270 | 지환당 |
| test | 1 | 1 | 31,841 | 名金 |

원문 텍스트 길이의 합은 542,104자다. 각 문서 뒤에 구분용 줄바꿈을 붙인 분할 TXT의 통계 합은 542,124자다. 원문 표기를 별도로 정제하거나 PUA를 제거하지 않았다.

생성 파일:

- [data/mystery/documents.jsonl](data/mystery/documents.jsonl): 전용 자료 전체
- [data/mystery/train.jsonl](data/mystery/train.jsonl), [data/mystery/valid.jsonl](data/mystery/valid.jsonl), [data/mystery/test.jsonl](data/mystery/test.jsonl): 작품군 분할
- [data/mystery/train.txt](data/mystery/train.txt), [data/mystery/valid.txt](data/mystery/valid.txt), [data/mystery/test.txt](data/mystery/test.txt): 분할별 연결 텍스트
- [data/mystery/stats.json](data/mystery/stats.json): 문서·작품군·문자 수 통계
- [data/mystery/classification.json](data/mystery/classification.json): 공식 분류 제목과 로컬 매칭 ID

## 5. 추리소설 전용 모델 학습

### 설정

전체 코퍼스 실험과 구조를 맞춘 문자 단위 causal Transformer를 추리소설 train split에서 처음부터 학습했다. 이 작업은 전체 코퍼스 모델의 fine-tuning이 아니다.

| 항목 | 설정 |
|---|---:|
| 학습 step | 10,000 |
| 평가 간격 | 500 step |
| batch size | 32 |
| gradient accumulation | 2 |
| context length | 256자 |
| width | 384 |
| Transformer layer | 6 |
| attention head | 6 |
| dropout | 0.1 |
| learning rate | 0.0003 |
| seed | 1729 |

GPU 점검은 `scripts/check_gpu.py`로 수행했고 CUDA가 사용 가능했다. 보고된 장치는 NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition, VRAM 95.0 GiB였다. 학습 실행 명령:

```bash
source .venv/bin/activate
python scripts/train_char_lm.py \
  --data data/mystery \
  --out runs/mystery \
  --steps 10000 \
  --eval-every 500 \
  --batch-size 32 \
  --grad-accum 2 \
  --context 256 \
  --width 384 \
  --layers 6 \
  --heads 6 \
  --dropout 0.1 \
  --learning-rate 0.0003 \
  --seed 1729
```

### 학습 곡선

| Step | Train loss | Validation loss | Validation BPC |
|---:|---:|---:|---:|
| 500 | 4.2694 | 4.4992 | 6.4910 |
| 1,000 | 3.9437 | 4.3353 | 6.2545 |
| 1,500 | 3.7109 | 4.2272 | 6.0985 |
| 2,000 | 3.5355 | 4.0932 | 5.9052 |
| 2,500 | 3.3035 | **3.9739** | **5.7331** |
| 3,000 | 3.0082 | 4.0279 | 5.8110 |
| 4,000 | 2.3517 | 4.1039 | 5.9207 |
| 5,000 | 1.5441 | 4.6991 | 6.7794 |
| 7,500 | 0.5323 | 6.2838 | 9.0656 |
| 10,000 | 0.2462 | 7.2960 | 10.5259 |

Best validation loss는 2,500 step에서 3.9739였고, 이후 train loss는 계속 낮아지는 반면 validation loss는 상승했다. 이는 전용 train 문서에 대한 과적합이 강해진 패턴이다. 학습은 요청대로 10,000 step까지 완료했으나, 최종 step checkpoint가 가장 좋은 모델이라는 뜻은 아니다.

## 6. 평가 방법과 결과

평가 지표는 다음 글자 예측의 bits per character(BPC)다. 낮을수록 다음 글자 예측이 좋다. 이 점수는 의미 이해, 추리 능력, 역사적 지식이나 생성문 품질을 직접 측정하지 않는다.

### 추리소설 전용 SLM

| 체크포인트 | 선택 근거 | 「名金」 test BPC | 평가 글자 수 | OOV |
|---|---|---:|---:|---:|
| `best.pt` | validation 최저, step 2,500 | 8.1782 | 31,838 | 199 |
| `last.pt` | 최종 step 10,000 | 16.7055 | 31,838 | 199 |

평가 산출물:

- [runs/mystery/test_metrics.json](runs/mystery/test_metrics.json): best checkpoint
- [runs/mystery/test_metrics_last.json](runs/mystery/test_metrics_last.json): 최종 checkpoint
- [runs/mystery/config.json](runs/mystery/config.json): 학습 설정
- [runs/mystery/best.pt](runs/mystery/best.pt): validation 최적 모델
- [runs/mystery/last.pt](runs/mystery/last.pt): 마지막 학습 모델

### 문자 bigram 기준선

Add-alpha 문자 bigram의 alpha를 validation에서 0.01, 0.1, 0.5, 1.0으로 비교했다. Validation BPC는 각각 5.8192, 5.8726, 6.2723, 6.5730이어서 alpha=0.01을 선택했다. Test에 적용한 결과는 다음과 같다.

| 평가 | BPC |
|---|---:|
| 추리소설 전용 best SLM | 8.1782 |
| 추리소설 전용 last SLM | 16.7055 |
| 추리소설 전용 bigram, alpha=0.01 | 8.3505 |

Best SLM은 이 한 시험 작품에서 bigram보다 0.1724 BPC 낮았다. 표본이 한 작품뿐이므로 이 차이에 대한 장르 수준 신뢰구간이나 통계적 유의성은 주장하지 않았다.

### 전체 코퍼스 모델과의 참고 비교

기존 전체 코퍼스 SLM은 같은 「名金」 test 문서에서 5.9295 BPC, 기존 전체 코퍼스 bigram은 7.0466 BPC였다. 이 수치는 추리소설 전용 모델보다 전체 자료 모델이 해당 작품에서 낮은 BPC를 얻은 참고 결과다. 두 실험의 학습 자료 규모가 크게 다르므로 이를 장르 학습의 인과적 비교로 해석할 수는 없다.

## 7. ML적 의의와 활용

### 의의

1. **희소 장르의 모델 구축 가능성 탐색**  
   제한된 장르 자료에서도 문자 언어모델의 end-to-end 학습·validation 기반 checkpoint 선택·시험 평가가 가능함을 확인했다.

2. **과적합과 checkpoint 선택의 실증 사례**  
   train loss만 보면 10,000 step이 개선되지만 validation 성능은 2,500 step을 지나 악화되었다. 최종 step을 무조건 최종 성능으로 보고하지 않고 validation best와 last를 구분하는 것이 중요함을 보인다.

3. **장르 자료 부족이 주는 실험 설계 제약의 확인**  
   9개 작품군만으로는 안정적인 train/validation/test 추정이 불가능하다. 현재 수치는 모델 비교의 결론이라기보다 다음 실험의 기준선이다.

### 활용 가능한 작업

- 시작 문구를 주고 딱지본 어휘·표기 스타일의 후속 글자를 생성하는 탐색 실험
- temperature/top-k 등 생성 설정에 따른 출력의 다양성·반복 양상 비교
- 한글·한자 혼용, 옛 표기, 종결형, OCR/PUA가 생성과 예측에 미치는 영향 탐색
- 더 많은 작품을 확보한 뒤 전체 코퍼스 모델과 장르 전용 학습을 비교

모델은 대화형 질의응답 시스템이 아니며, 생성 결과는 역사적 사실이나 완성도 있는 추리 서사로 간주해서는 안 된다. 모델 사용 시에는 validation 최적 모델인 `best.pt`를 우선해야 한다. 세션 중 안내한 간단한 Python 생성 예제는 채팅 응답에만 제시했으며, 별도의 생성 스크립트 파일로 저장하지 않았다.

## 8. 한계와 해석상 주의

1. **작품 수와 시험 표본 부족**  
   train 8문서/7작품군, validation 1작품군, test 1작품군이다. 한 편의 시험작 결과로 추리소설 장르 전반의 성능을 일반화할 수 없다. 작품 단위 bootstrap도 시험군에 독립 작품이 하나뿐이므로 유효한 추정이 되지 않는다.

2. **분류 범위의 한계**  
   국립중앙도서관 목록 13편 중 로컬 자료에 매칭된 10문서만 사용했다. 나머지 4개 제목은 제공된 처리 자료에서 발견되지 않았다. 외부 목록이 장르를 정의하는 단 하나의 학술적 정답 체계라는 뜻도 아니다.

3. **학습량 대비 모델 크기**  
   384 width, 6 layer 모델은 약 45만 train 문자에 비해 크다. 과적합은 이 작은 자료와 모델 용량의 불균형에 영향을 받았을 가능성이 높다.

4. **저자·판본·번안 관계**  
   메타데이터의 저자 표기와 발행연도만으로 작품의 판본·번역·번안·재간행 관계를 완전히 정리하지 못했다. 「구의산」 판본 두 권은 같은 작품군으로 묶었지만, 다른 작품 간 내용 중복은 별도 대조가 필요하다.

5. **텍스트 품질**  
   원문에 가까운 자료를 사용했으며 OCR 오류, PUA, 페이지 표식이 성능에 영향을 줄 수 있다. 이번 전용 실험은 이 요인들의 제거/보존 ablation이 아니다.

6. **시험 자료 사용 주의**  
   test BPC는 평가 목적으로 사용했다. 이후 모델/전처리 선택에 「名金」 시험 결과를 반복적으로 맞추면 test 누수로 이어진다.

7. **BPC 해석 범위**  
   BPC는 다음 문자 예측 가능성을 나타낸다. 의미 이해, 사건 추론, 문체의 역사적 타당성, 사실성, 문학적 품질을 평가하지 않는다.

## 9. 세션에서 수행한 단계와 재현 명령

1. 기존 [README.md](README.md), [RESEARCH_METHOD.md](RESEARCH_METHOD.md), 데이터 통계와 기존 모델 결과를 확인했다.
2. 사용자가 제공한 국립중앙도서관 URL에서 「추리탐정소설」 분류 및 페이지 제목 목록을 확인했다.
3. 로컬 `documents.jsonl`의 메타데이터와 표제에서 처음 후보를 찾은 뒤, 공식 목록 전체와 한자·옛한글·OCR 표기 변형을 포함해 재검색했다.
4. 13개 공식 목록 제목과 코퍼스 레코드 10건을 대조해 목록·매칭표를 만들었다.
5. [scripts/prepare_mystery_corpus.py](scripts/prepare_mystery_corpus.py)를 추가하고 전용 JSONL/TXT 및 통계를 생성했다.
6. GPU를 점검하고 기존과 같은 크기의 문자 Transformer를 추리소설 자료로 처음부터 학습했다.
7. validation 곡선에서 2,500 step checkpoint가 최적임을 확인했다.
8. best/last checkpoint를 각각 test 평가하고, validation에서 alpha를 선택한 bigram 기준선을 test에 적용했다.
9. 모델 활용 안내에서 생성 용도와 과적합·표본 제약을 설명했다.

핵심 재현 명령:

```bash
# 전용 코퍼스 생성
python scripts/prepare_mystery_corpus.py

# 전용 모델 학습
source .venv/bin/activate
python scripts/train_char_lm.py \
  --data data/mystery \
  --out runs/mystery \
  --steps 10000 \
  --eval-every 500 \
  --batch-size 32 \
  --grad-accum 2 \
  --context 256 \
  --width 384 \
  --layers 6 \
  --heads 6 \
  --dropout 0.1 \
  --learning-rate 0.0003 \
  --seed 1729

# 최적 checkpoint 시험 평가
python scripts/evaluate_bpc.py \
  --data data/mystery \
  --checkpoint runs/mystery/best.pt \
  --output runs/mystery/test_metrics.json

# 최종 checkpoint 시험 평가
python scripts/evaluate_bpc.py \
  --data data/mystery \
  --checkpoint runs/mystery/last.pt \
  --output runs/mystery/test_metrics_last.json

# validation에서 alpha 후보 비교 후, 선택한 alpha로 test 평가
python scripts/evaluate_bigram.py \
  --data data/mystery --split valid --alpha 0.01
python scripts/evaluate_bigram.py \
  --data data/mystery --split test --alpha 0.01 \
  --output runs/mystery/test_bigram.json
```

## 10. 파일 산출물 인덱스

### 코드·분류·데이터

- [scripts/prepare_mystery_corpus.py](scripts/prepare_mystery_corpus.py): 분류 레코드 필터링 및 작품군 분할 생성 스크립트
- [data/mystery/classification.json](data/mystery/classification.json): 공식 목록과 매칭 CNTS ID
- [data/mystery/stats.json](data/mystery/stats.json): 분할·문자 수 통계
- [data/mystery/documents.jsonl](data/mystery/documents.jsonl): 매칭 전체 문서
- [data/mystery/train.jsonl](data/mystery/train.jsonl), [data/mystery/valid.jsonl](data/mystery/valid.jsonl), [data/mystery/test.jsonl](data/mystery/test.jsonl): 분할 자료

### 추리소설 전용 실험

- [runs/mystery/config.json](runs/mystery/config.json): 학습 설정
- [runs/mystery/best.pt](runs/mystery/best.pt): validation 최적 checkpoint(2,500 step)
- [runs/mystery/last.pt](runs/mystery/last.pt): 10,000 step checkpoint
- [runs/mystery/test_metrics.json](runs/mystery/test_metrics.json): best 모델 시험 평가
- [runs/mystery/test_metrics_last.json](runs/mystery/test_metrics_last.json): last 모델 시험 평가
- [runs/mystery/test_bigram.json](runs/mystery/test_bigram.json): 시험 bigram 기준선
- `runs/mystery/valid_bigram_*.json`: validation alpha 후보별 결과

### 기존 실험 폴더 확인

기존 실험 폴더는 본 세션에서 덮어쓰지 않았다.

- `runs/main/`: 전체 코퍼스 학습 결과, 시험 평가, bigram 비교, 민감도 분석
- `runs/pilot/`: 파일럿 학습 checkpoint와 설정
- `runs/mystery/`: 이 세션에서 생성한 추리소설 전용 실험 파일

원본 ZIP 자료는 보고서에 복사하거나 변경하지 않았다. 입력 데이터와 모델 파일의 권리·재배포 조건은 별도로 확인해야 한다.
