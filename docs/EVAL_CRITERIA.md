# 평가 단위·판정 기준: 선행연구 검토 (연구 ⑪, 2026-12-30)

작성: 2026-12-30. 범위: 딱지본 LoRA 적응 연구의 (1) 평가 단위, (2) 유의성·실질 임계값, (3) BPC 효과 크기, (4) 인물명 추출 평가, (5) 생성문 판별·암기 측정.

표기 규칙
- [V]: 웹에서 서지(저자·연도·학회·DOI/URL)를 확인했고, 인용한 주장은 초록이나 공개 전문에서 직접 확인함.
- [V-서지]: 서지는 확인했지만, 이 문서에 쓴 세부 주장은 전문에서 직접 확인하지 못함(초록·2차 요약 수준).
- [계산]: 선행연구가 아니라 이 문서에서 직접 계산한 값.
- 확인하지 못한 것은 "미확인"이라고 적었다. 수치를 지어내지 않았다.

---

## 1. 평가 단위: 문자/토큰이 아니라 책(문서)

### 근거 문헌
- **Gorman & Bedrick (2019)**, "We Need to Talk about Standard Splits", ACL 2019, pp. 2786–2791. DOI 10.18653/v1/P19-1267. https://aclanthology.org/P19-1267/ [V]
  - 고정된 표준 분할 하나로 시스템을 비교하면 순위가 재현되지 않는다(품사 태거 9개). 여러 무작위 분할로 평가할 것을 권고했다.
- **Søgaard, Ebert, Bastings & Filippova (2021)**, "We Need To Talk About Random Splits", EACL 2021, pp. 1823–1832. DOI 10.18653/v1/2021.eacl-main.156. https://aclanthology.org/2021.eacl-main.156 [V]
  - "random splits consistently over-estimate performance at test time." 권고는 여러 개의 독립 테스트 세트, 그것이 어려우면 편향(적대적) 분할이다. 이 논문이 다루는 무작위 분할은 문장 단위이며, 문서·저자 단위 누출은 직접 다루지 않는다.
- **Bamman, Popat & Shen (2019)**, "An annotated dataset of literary entities" (LitBank), NAACL 2019, pp. 2138–2144. DOI 10.18653/v1/N19-1220. https://aclanthology.org/N19-1220/ [V, 전문 확인]
  - 소설 100편을 **책 단위**로 학습 80 / 개발 10 / 테스트 10으로 나눴다. ACE도 "stratified by document"로 분할했다. 모든 지표에 "95% bootstrap confidence intervals"를 붙였다. 다만 부트스트랩을 문서 단위로 재표집했는지는 본문에서 확인하지 못했다.
- **Field & Welsh (2007)**, "Bootstrapping clustered data", *JRSS-B* 69(3):369–390. DOI 10.1111/j.1467-9868.2007.00593.x [V-서지]
  - 군집 자료에서는 군집(cluster) 단위로 재표집하는 cluster bootstrap이 무작위효과 모형에서도 일관된 분산 추정을 준다(초록). 문자는 책 안에 중첩되어 있으므로 책이 군집이다.
- **Manjavacas & Fonteyn (2022)**, "Adapting vs. Pre-training Language Models for Historical Languages", *Journal of Data Mining and Digital Humanities* (NLP4DH). DOI 10.46298/jdmdh.9152. https://jdmdh.episciences.org/9690 [V-서지]
  - 2021년 NLP4DH 논문인 MacBERTh(https://aclanthology.org/2021.nlp4dh-1.4/)의 확장판이다. 역사 영어에서는 처음부터 사전학습한 모델이 현대어 모델을 적응시킨 모델보다 낫다고 보고한다. 이 논문들이 어떤 평가 단위나 유의성 절차를 썼는지는 확인하지 못했다(미확인). 역사어 LM의 BPC 판정 임계값을 제시한 문헌은 찾지 못했다.

### 시사점
- 문자 단위로 부트스트랩하면 같은 책 안 문자들의 강한 상관(문체, 인물명, 어휘)을 무시하게 된다. 그러면 유효 표본 수가 부풀려지고 CI가 지나치게 좁아진다(Field & Welsh의 군집 재표집 논리).
- 현재 설계(책 단위 분할, 테스트 63권)는 LitBank 관행과 맞는다. **재표집·검정 단위도 책이어야 한다.** 책별 BPC는 책 문자 수로 가중한 값과 책당 동일 가중 값을 둘 다 보고할 것을 권한다. 전자는 코퍼스 수준, 후자는 "책 일반화" 질문에 해당한다.
- Gorman & Bedrick와 Søgaard 등은 분할 하나가 순위를 뒤집을 수 있음을 보였다. 이미 확보한 5-fold(책 단위)는 분할 변동을 보는 자원이다. fold 간 절대 BPC 차이(약 0.2)는 비교의 잡음이 아니다. 같은 fold 안에서 두 방법을 **짝지어** 비교하면 이 성분은 상쇄된다. 따라서 판정은 "fold 내 짝차이"로 하고, fold 간에 그 짝차이의 부호가 일관되는지를 확인하는 방식이 적절하다.

---

## 2. 유의성과 임계값

### 근거 문헌
- **Koehn (2004)**, "Statistical Significance Tests for Machine Translation Evaluation", EMNLP 2004, pp. 388–395. https://aclanthology.org/W04-3250/ [V-서지]
  - MT 평가의 (짝) 부트스트랩 재표집 방법의 표준 출처다.
- **Berg-Kirkpatrick, Burkett & Klein (2012)**, "An Empirical Investigation of Statistical Significance in NLP", EMNLP-CoNLL 2012, pp. 995–1005. https://aclanthology.org/D12-1091/ [V]
  - 짝 부트스트랩의 유의수준은 같은 도메인 안에서는 잘 보정되지만, 새 데이터가 테스트 세트와 달라질수록 예측력이 크게 떨어진다. 이 연구에 적용하면, 63권에서 얻은 유의성은 "이 책 모집단" 안에서만 일반화된다.
- **Dror, Baumer, Shlomov & Reichart (2018)**, "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing", ACL 2018, pp. 1383–1392. DOI 10.18653/v1/P18-1128. https://aclanthology.org/P18-1128/ (부록 arXiv:1809.01448) [V]
  - 검정 선택 프로토콜을 제시한다. 분포 가정이 성립하지 않으면 비모수 검정이나 부트스트랩·순열 검정을 쓴다. 2017년 ACL/TACL 논문에서 유의성 검정이 자주 빠지거나 오용되었다고 보고한다.
- **Card, Henderson, Khandelwal, Jia, Mahowald & Jurafsky (2020)**, "With Little Power Comes Great Responsibility", EMNLP 2020, pp. 9263–9274. https://aclanthology.org/2020.emnlp-main.745 (코드: github.com/dallascard/NLP-power-analysis) [V]
  - "Power analyses should be done prior to evaluation when comparing against a baseline." 최소 검출 효과(MDE)가 클 수 있다. 2,000문장 MT 테스트셋은 1 BLEU 차이를 약 75% 검정력으로 검출한다. 검정력이 낮은 실험에서 나온 유의한 결과는 효과를 과장하거나 방향을 뒤집기 쉽다. seed 수에 대한 권고는 없다.
- **Reimers & Gurevych (2017)**, "Reporting Score Distributions Makes a Difference: Performance Study of LSTM-networks for Sequence Tagging", EMNLP 2017, pp. 338–348. DOI 10.18653/v1/D17-1035 [V]
  - seed만 바꿔도 통계적으로 유의한 차이가 생긴다(NER에서 약 1%p). 단일 점수가 아니라 여러 실행의 점수 분포를 비교할 것을 권고한다. 권장 실행 횟수를 명시하지는 않는다.
- **Dodge, Ilharco, Schwartz, Farhadi, Hajishirzi & Smith (2020)**, "Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping", arXiv:2002.06305. https://arxiv.org/abs/2002.06305 [V]
  - seed에서 비롯되는 변동은 가중치 초기화와 데이터 순서 두 가지이며, 기여는 비슷하다. 미세조정 성능의 seed 변동이 크다.
- **Dodge, Gururangan, Card, Schwartz & Smith (2019)**, "Show Your Work: Improved Reporting of Experimental Results", EMNLP-IJCNLP 2019, pp. 2185–2194. DOI 10.18653/v1/D19-1224 [V]
  - 테스트 점수만으로는 부족하며, 계산 예산에 따른 기대 검증 성능을 보고하자고 제안한다. "tie → 더 싼 옵션" 규칙에 비용을 함께 보고할 근거가 된다.
- **Bouthillier et al. (2021)**, "Accounting for Variance in Machine Learning Benchmarks", MLSys 2021. arXiv:2103.03098 [V, ar5iv 전문 확인]
  - 평균만 비교하지 말고 분산을 고려할 것, 가능한 한 많은 변동원(데이터 표집, 초기화, 하이퍼파라미터)을 무작위화할 것을 권한다.
  - 판정 기준은 P(A>B) ≥ γ, 즉 한 번 실행했을 때 A가 B를 이길 확률이며 γ = 0.75를 사용한다. "A가 B보다 낫다"는 결론은 결과가 **통계적으로 유의하면서 동시에 의미 있을 때(significant and meaningful)**에만 내린다. γ = 0.75, α = β = 0.05일 때 검정력 분석으로 얻은 최소 학습 횟수는 **29회**다.
- **Dror, Shlomov & Reichart (2019)**, "Deep Dominance – How to Properly Compare Deep Neural Models", ACL 2019, pp. 2773–2785. DOI 10.18653/v1/P19-1266 [V]
  - 단일 점수가 아니라 seed별 점수 분포를 비교하는 Almost Stochastic Order(ASO) 검정을 제안한다.
- **Ulmer, Hardmeier & Frellsen (2022)**, "deep-significance: Easy and Meaningful Statistical Significance Testing in the Age of Neural Networks", ICLR 2022 ML Evaluation Standards Workshop. arXiv:2204.06815 (PyPI `deepsig`) [V, ar5iv 전문 확인]
  - ASO 판정 임계값 τ는 "0.5 or lower"를 제시한다. 실험에서는 τ = 0.2가 1종·2종 오류의 균형이 적당했다. 다중 비교에는 Bonferroni 보정이 기본값이다. p값이 필요하면 부트스트랩이나 순열 검정을 쓰며, 부트스트랩의 검정력이 더 높다. 권장 seed 수는 고정하지 않았고, 예시로 "10 or 15 samples"를 들었다.

### 현행 "BPC 0.02 고정 임계값"에 대한 평가 [계산]
가정: 같은 fold에서 seed SD σ = 0.013 BPC, 두 방법의 seed 잡음이 독립. 방법당 seed n개의 평균을 비교하면 차이의 SD는 σ·√(2/n)이다.

| 방법당 seed n | 차이 SD | 효과가 없을 때 차이 > 0.02가 나올 확률(단측) | 80% 검정력 MDE (α = .05, 양측) |
|---|---|---|---|
| 1 | 0.0184 | 0.138 | 0.052 |
| 2 | 0.0130 | 0.062 | 0.036 |
| 3 | 0.0106 | 0.030 | 0.030 |
| 5 | 0.0082 | 0.007 | 0.023 |
| 10 | 0.0058 | ≈0 | 0.016 |

- 이 표는 seed 잡음만 다룬다. 테스트 책 표집 변동은 따로 책 단위 부트스트랩으로 반영해야 한다.
- 해석
  - seed 1개 비교에서 0.02 규칙은 효과가 전혀 없어도 약 14%의 확률로 "승리"를 선언한다. 양측으로 보면 어느 쪽이든 판정이 나올 확률이 약 28%다.
  - 반대로 실제 차이가 0.02~0.05일 때는 검정력이 낮다. Card 등(2020)이 말하는 저검정력 상황이다.
  - 0.02는 대략 1.5σ(단일 실행 기준)다. 고정 임계값 자체는 Bouthillier 등이 말하는 "meaningful"(실질 효과) 조건으로는 쓸 수 있다. 하지만 유의성 조건을 대신하지는 못한다.
- 결론: "0.02 고정 임계값"만으로는 방어하기 어렵다. **실질 임계값(meaningful)과 통계적 확실성(significant)을 분리한 이중 조건**이 문헌(Bouthillier 등 2021, Ulmer 등 2022)과 맞는다.

---

## 3. BPC/퍼플렉서티 효과 크기와 지표 선택

### 근거 문헌
- **Mielke, Cotterell, Gorman, Roark & Eisner (2019)**, "What Kind of Language Is Hard to Language-Model?", ACL 2019, pp. 4975–4989. DOI 10.18653/v1/P19-1491 [V-서지]
  - 분절(토크나이저)이 다른 모델을 비교하려면 문자 같은 공통 단위로 정규화해야 한다. 이후 문헌은 이 논문을 퍼플렉서티를 문자 단위로 재척도화하는 근거로 인용한다. Mielke의 블로그 "Can you compare perplexity across different segmentations?"는 원문을 찾지 못했다(미확인).
- **Gao et al. (2020)**, "The Pile: An 800GB Dataset of Diverse Text for Language Modeling", arXiv:2101.00027 [V-서지]
  - 토크나이저와 무관한 지표로 UTF-8 bits per byte(BPB)를 주 지표로 쓴다.
  - 한글은 UTF-8에서 음절당 3바이트다. 그래서 같은 한국어 텍스트의 BPB는 대략 BPC/3이며, 비교 단위를 명시해야 한다(이 비율은 [계산]이고, 한자·공백·문장부호가 섞이면 달라진다).
- **Petrov, La Malfa, Torr & Bibi (2023)**, "Language Model Tokenizers Introduce Unfairness Between Languages", NeurIPS 2023. arXiv:2305.15425 [V]
  - 같은 텍스트라도 언어에 따라 토큰 길이가 최대 15배 차이 난다. 토큰당 지표는 언어·토크나이저 사이에서 비교할 수 없다는 근거다.
- **Rust, Pfeiffer, Vulić, Ruder & Gurevych (2021)**, "How Good is Your Tokenizer? On the Monolingual Performance of Multilingual Language Models", ACL-IJCNLP 2021, pp. 3118–3135. DOI 10.18653/v1/2021.acl-long.243 [V-서지]
  - 전용 단일어 토크나이저가 다운스트림 성능에서 사전학습 데이터 규모와 비슷한 비중을 차지한다.
- **Gururangan et al. (2020)**, "Don't Stop Pretraining: Adapt Language Models to Domains and Tasks", ACL 2020, pp. 8342–8360. DOI 10.18653/v1/2020.acl-main.740 [V, 전문 확인]
  - Table 1은 도메인 보류 문서 5만 건에서 잰 masked LM loss를 DAPT 전후로 보여준다.
    - 감소: BioMed 1.32→0.99, CS 1.63→1.34, Reviews 2.10→1.93
    - 증가: News 1.08→1.16
  - 이 값은 masked LM 손실(토큰당)이므로 인과 LM의 BPC와 직접 비교할 수 없다.
  - 다운스트림 결과는 **5 seeds 평균±SD**로 보고했고, "within standard deviation"이면 차이가 없다고 해석했다. 연구의 "tie" 판정과 같은 관행이다.
- **Dai et al. (2019)**, "Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context", ACL 2019. https://aclanthology.org/P19-1285/ [V]
  - 기존 SOTA를 enwik8에서 1.06→0.99 BPC, text8에서 1.13→1.08 BPC로 개선했다. 문자 수준 벤치마크에서는 0.05~0.07 BPC가 "SOTA급 개선"으로 받아들여진 사례다.

### 시사점
- "BPC 몇 이상이면 의미 있다"는 보편 기준을 제시한 문헌은 찾지 못했다. 효과 크기의 의미는 과제의 잡음 수준(seed SD, 책 간 분산)에 상대적으로 정해야 한다.
- 문자 수준 벤치마크에서 0.05 BPC 안팎이 큰 개선으로 받아들여졌다(Transformer-XL). 그 기준으로 보면 0.02는 작지만 무시할 수 없는 크기다.
- 지표 운영
  - 토크나이저 확장이나 교체 실험이 있다면 토큰당 PPL은 금지하고 BPC(또는 BPB)만 비교한다(Mielke 등 2019, Petrov 등 2023, Gao 등 2020).
  - 분모(문자 수)는 원문 문자열 기준으로 고정한다. 정규화(공백, 한자 처리)도 모든 조건에서 같게 해야 한다.

---

## 4. 인물명 추출 평가

### 근거 문헌
- **Vala, Jurgens, Piper & Ruths (2015)**, "Mr. Bennet, his coachman, and the Archbishop walk into a bar but only one of them gets recognized: On The Difficulty of Detecting Characters in Literary Texts", EMNLP 2015, pp. 769–774. https://aclanthology.org/D15-1088/ [V, 전문 확인]
  - 시스템 출력은 인물별 이름 집합의 목록이고, 정답은 인물별 모든 이름 변이(별칭)다.
  - 둘 사이에서 **최대 이분 매칭**을 구한다.
    - 정밀도: 추출 집합 Ei의 순도, 즉 |Ei∩Gj|/|Ei|
    - 재현율: Ei∩Gj ≠ ∅ 이면 1인 느슨한 매칭으로, 그 인물을 찾았는지만 본다
  - 별칭(부분 이름)을 다루는 집합 평가의 표준 사례다.
- **Dekker, Kuhn & van Erp (2019)**, "Evaluating named entity recognition tools for extracting social networks from novels", *PeerJ Computer Science* 5:e189. DOI 10.7717/peerj-cs.189 [V-서지]
  - 고전 소설 20편과 현대 SF·판타지 20편에서 NER 도구 4종(BookNLP 포함)을 평가했다. 전문 접근이 403으로 막혀 매칭 기준과 책별 분산은 확인하지 못했다(미확인).
- **Bamman, Underwood & Smith (2014)**, "A Bayesian Mixed Effects Model of Literary Character", ACL 2014, pp. 370–379. https://aclanthology.org/P14-1035/ [V-서지]
  - BookNLP 계열 인물 클러스터링의 출처다.
- **Bamman et al. (2019)** LitBank (위 1절) [V, 전문 확인]
  - 다섯 편을 이중 주석해 잰 주석자 간 일치도는 **86.0 F**다. 범주 선택뿐 아니라 span까지 비교하므로 κ 대신 F를 썼다. 문학 데이터로 학습한 모델의 테스트 성능은 **68.3 F**다.
  - [계산] 68.3/86.0 ≈ 0.79. 우연이지만 "주석자 일치의 약 80%" 수준이다. LitBank는 이 비율을 기준으로 제시하지 않았다.
- **Hripcsak & Rothschild (2005)**, "Agreement, the F-measure, and reliability in information retrieval", *JAMIA* 12(3):296–298. DOI 10.1197/jamia.M1733 [V]
  - 음성 사례 수가 정의되지 않는 과제(추출)에서는 κ 대신 positive specific agreement를 쓰고, 이는 평가자 쌍의 F1과 같다. 모델 출력 집합 대 교사 출력 집합의 일치도를 F1(Dice)로 보고하는 근거다.
  - Jaccard와 Dice의 관계는 F1 = 2J/(1+J)다(정의상).
- **Gale, Church & Yarowsky (1992)**, "Estimating Upper and Lower Bounds on the Performance of Word-Sense Disambiguation Programs", ACL 1992, pp. 249–256. https://aclanthology.org/P92-1032/ [V-서지]
  - 사람 사이 일치도를 성능 상한으로, 단순 기준선을 하한으로 삼는 관행의 고전적 출처다.

### 시사점
- 상한
  - 교사 간 일치를 상한으로 쓰는 것은 Gale 등(1992)과 LitBank의 IAA 보고 관행에 부합한다.
  - 다만 두 교사 LLM의 오류는 서로 상관될 수 있다. 그러면 교사 간 일치가 진짜 상한(사람 일치)을 과대 추정하거나, 정답이 아닌 공통 편향을 반영한다. 소규모 사람 주석 금표준(예: 10~15권, LitBank가 5편을 이중 주석한 방식 참조)으로 교사의 정확도를 한 번 검증해야 한다.
- 80% 막대
  - "교사-교사 일치의 80%"라는 기준을 명시적으로 제시한 문헌은 찾지 못했다(미확인).
  - LitBank의 모델/IAA 비율(약 0.79)이 비슷하다는 점은 참고 수준의 정당화일 뿐이다. 문서에는 "관행적 상한 대비 비율이며, 선행연구의 고정 기준은 아님"이라고 쓰는 것이 정확하다.
- 지표
  - Jaccard 0.05 임계값도 문헌 근거가 없다. 책 단위 짝 부트스트랩으로 차이의 CI를 내는 방식이 낫다.
  - 인물명은 별칭 문제가 핵심이다. 엄격 매칭(정규화된 정확 일치)과 Vala식 완화 매칭(부분 이름·별칭 군집) 결과를 함께 보고할 것을 권한다.

---

## 5. 생성문 판별과 암기

### 근거 문헌
- **Lopez-Paz & Oquab (2017)**, "Revisiting Classifier Two-Sample Tests", ICLR 2017. arXiv:1610.06545 [V]
  - 분류기 두 표본 검정(C2ST)에서는 두 분포가 같다는 귀무가설 아래 보류 데이터 정확도가 우연 수준(0.5) 근처에 있다. 판별기 기반 평가의 통계적 틀이다.
  - 귀무 기준은 0.5다. "0.75"라는 고정값에는 근거가 없다.
- **Ippolito, Duckworth, Callison-Burch & Eck (2020)**, "Automatic Detection of Generated Text is Easiest when Humans are Fooled", ACL 2020, pp. 1808–1822. DOI 10.18653/v1/2020.acl-main.164 [V]
  - 디코딩 방식(top-k, nucleus, 무제한 샘플링)에 따라 사람과 자동 판별기의 난이도가 반대로 움직인다. 판별기 AUC는 디코딩 설정과 판별기 종류에 의존한다. 사람 평가와 자동 판별을 병행할 것을 권한다.
- **Pillutla et al. (2021)**, "MAUVE: Measuring the Gap Between Neural Text and Human Text using Divergence Frontiers", NeurIPS 2021. arXiv:2102.01454 [V-서지]
  - 분포 수준 비교 지표로, 판별기 AUC의 보완책이 될 수 있다.
- **Carlini et al. (2021)**, "Extracting Training Data from Large Language Models", USENIX Security 2021, pp. 2633–2650. arXiv:2012.07805 [V]
- **Carlini, Ippolito, Jagielski, Lee, Tramèr & Zhang (2023)**, "Quantifying Memorization Across Neural Language Models", ICLR 2023. arXiv:2202.07646 [V, ar5iv 확인]
  - 학습 데이터에 있는 접두(k 토큰)를 주었을 때 탐욕 디코딩으로 다음 **50 토큰 접미를 정확히** 생성하면 "extractable"로 본다. 접두 길이는 50~500 토큰으로 바꿔 가며 실험했다.
  - 학습 데이터를 보지 않은 모델(GPT-2)을 **기준선**으로 썼다. GPT-2는 약 6%, GPT-Neo 1.3B는 40%를 맞췄다. 이 비교로 "암기 없이도 예측 가능한 부분"을 뺀다.
  - 모델 크기, 중복 횟수, 문맥 길이가 커질수록 암기가 늘어난다.
- **Lee, Ippolito et al. (2022)**, "Deduplicating Training Data Makes Language Models Better", ACL 2022, pp. 8424–8445. https://aclanthology.org/2022.acl-long.577 [V-서지]
  - 근접 중복과 학습-테스트 중첩을 제거하면 암기 출력이 줄어든다. 딱지본은 이본과 재간본이 많으므로 책 단위 분할 전에 중복 점검이 필요하다는 근거다.
- **McCoy, Smolensky, Linzen, Gao & Celikyilmaz (2023)**, "How Much Do Language Models Copy From Their Training Data? Evaluating Linguistic Novelty in Text Generation Using RAVEN", TACL 11:652–670. DOI 10.1162/tacl_a_00567 [V]
  - 생성문의 n-gram 신규성을 **사람이 쓴 텍스트 기준선**과 비교한다. 5-gram보다 긴 단위에서 모델은 기준선보다 신규성이 높지만, 가끔 길게 복사한다.

### 시사점
- 암기
  - "2자 접두 일치 차이"는 Carlini 등의 정의(긴 접두 + 50 토큰 정확 일치)와 비교하면 매우 짧다. 2자 일치는 언어 일반 통계로도 쉽게 발생하므로 암기 신호와 구분하기 어렵다.
  - 문헌과 맞추려면 두 가지 대조가 필요하다.
    - 학습 책 접두와 보류 책 접두를 비교한다(Carlini 2023의 기준선 논리).
    - 적응 모델과 기반 모델을 비교한다(학습 데이터 미노출 모델 기준선).
  - 접미 길이는 수십 자 수준으로 늘린다. 한국어 문자 기준 길이는 문헌에 없으므로 "50 토큰 ≈ ? 자"를 Kanana 토크나이저로 환산해 명시한다.
- 판별기
  - AUC 0.75 고정 막대 대신 C2ST처럼 0.5에 대한 검정을 하고, 책 단위로 CI를 낸다.
  - 조건 간 비교(예: 방법 A의 생성문 AUC < 방법 B)로 쓴다.
  - Ippolito 등(2020)에 따르면 판별 난이도는 디코딩 설정에 따라 달라지므로 디코딩 설정을 고정하고 보고한다.

---

## 권고안

공통 원칙
- (a) 재표집·검정 단위는 **책**이다(Field & Welsh 2007, LitBank 2019).
- (b) 판정은 "유의(significant) AND 의미(meaningful)"의 이중 조건으로 한다(Bouthillier 등 2021).
- (c) 비교는 같은 fold·같은 테스트 책끼리의 **짝차이**로 한다(Koehn 2004, Berg-Kirkpatrick 등 2012).
- (d) 판정 규칙, seed 수, 임계값은 실험 전에 고정한다(Card 등 2020의 사전 검정력 분석 권고).
- (e) 여러 비교를 동시에 판정하면 Holm 또는 Bonferroni로 보정한다(Ulmer 등 2022의 기본값).

### R1. LM 적응 주지표 (테스트 BPC)
- 단위: 테스트 63권, 책별 BPC(문자 가중 집계를 주로, 책 동일 가중을 보조로).
- 판정: 방법 A가 B보다 낫다고 하려면 다음 세 조건을 모두 만족해야 한다.
  1. **meaningful**: 평균 BPC 차이 Δ ≥ max(0.02, 2·σ_seed·√(2/n)). σ_seed = 0.013이고 n = 3이면 2·0.0106 ≈ 0.021이다.
  2. **significant**: 책 단위 짝 부트스트랩(10,000회, seed 평균 점수 사용) 95% CI가 0을 포함하지 않는다.
  3. seed가 3개 이상이면 seed별 짝차이의 부호가 모두 같거나, ASO ε_min < 0.2다(Dror 등 2019, Ulmer 등 2022).
- 이 중 하나라도 불충족이면 "tie → 더 싼 옵션"으로 판정하고, 비용을 함께 보고한다(Dodge 등 2019).
- seed 수
  - 최종 결론에 쓰는 비교: **방법당 최소 3 seeds**. [계산] 3 seeds면 0.02 막대의 우연 승리율(단측)이 약 3%, MDE가 약 0.03이다.
  - 0.02~0.03 사이의 미세 차이를 주장하려면 5 seeds가 필요하다(MDE 약 0.023).
  - 1-seed 비교는 "탐색(screening)"으로만 표기하고, 결론 후보가 되면 3 seeds로 재실행한다.
  - Bouthillier 등의 29회는 P(A>B) ≥ 0.75 기준의 요구치라 이 규모에서 비현실적이다. 대신 책 단위 부트스트랩으로 테스트 표집 변동을 반영한다는 점을 한계로 명시한다.
- fold: 핵심 결론 1~2개는 5-fold(책 단위) 각각에서 짝차이를 내고, 5개 fold 중 부호가 일관되는지 보고한다(Gorman & Bedrick 2019, Søgaard 등 2021).
- 지표: 토크나이저가 다른 비교에서는 BPC만 쓴다(Mielke 등 2019, Petrov 등 2023). BPB를 병기할 경우 바이트 기준임을 명시한다(Gao 등 2020).

### R2. 인물명 추출 (JSON 이름 집합)
- 단위: 책. 책별 이름 집합을 정규화한다(공백·표기 변이 통일 규칙을 사전 고정).
- 지표
  - 주지표는 집합 F1(Dice)이고 Jaccard는 병기한다(Hripcsak & Rothschild 2005).
  - 별칭을 반영한 완화 매칭(Vala 등 2015의 이분 매칭 정밀도·재현율)을 보조로 쓴다.
- 비교 판정
  - 책 단위 짝 부트스트랩 95% CI가 0을 포함하지 않고, 평균 개선 ≥ 0.05(F1 또는 Jaccard)이어야 한다.
  - 0.05는 문헌 근거 없는 실질 임계값이므로 "사전 지정한 실질 기준"으로 표기한다.
- "사용 가능" 막대
  - 교사-교사 일치를 상한으로 두고(Gale 등 1992, LitBank IAA 86.0 F), 학생 대 교사 일치가 상한의 80% 이상일 것을 요구한다.
  - 문서에는 이 80%가 "관행적 상한 대비 비율이며 선행연구의 고정 기준은 아님"이라고 쓰고, LitBank의 모델/IAA ≈ 0.79는 참고 사례로만 든다.
  - 판정은 점추정이 아니라 비율의 책 단위 부트스트랩 CI 하한으로 한다.
  - 사람 주석 금표준을 소규모(10~15권)로 만들어 교사 정확도를 한 번 검증한다(교사 간 상관 오류 점검).

### R3. 오류 탐지 AUC (문자 3-gram 기준선 대비)
- 단위: 책. 같은 항목에서 두 점수기의 AUC 차이를 비교한다.
- 판정: 책 단위 짝 부트스트랩으로 AUC 차이의 95% CI가 0을 넘어야 한다. 항목이 독립이라는 가정이 타당한 보조 분석이라면 DeLong 검정(DeLong, DeLong & Clarke-Pearson 1988, *Biometrics* 44(3):837–845 [V-서지])을 병기한다.
- 실질 임계값은 문헌 근거가 없으므로 사전 지정하고 명시한다(예: ΔAUC ≥ 0.02; 이 값은 권고자 제안이지 문헌 값이 아니다).

### R4. 생성문 대 실제문 판별기 AUC
- 단위: 책(실제문은 보류 책, 생성문은 같은 보류 책 접두로 생성). 판별기 학습과 평가는 서로 다른 책으로 나눈다.
- 판정
  - "구분 불가"의 귀무 기준은 AUC 0.5다(Lopez-Paz & Oquab 2017). AUC 0.75 고정 막대는 폐기하거나, 쓰더라도 문헌 근거 없는 실무 기준으로 표기한다.
  - 방법 비교는 AUC 차이의 책 단위 부트스트랩 CI로 한다.
- 디코딩 설정을 고정·보고하고(Ippolito 등 2020), 가능하면 MAUVE를 보조 지표로 쓴다(Pillutla 등 2021).

### R5. 암기
- 정의
  - Carlini 등(2023)식 extractable 비율을 쓴다. 학습 책에서 접두 k자를 주고 탐욕 디코딩한 결과가 접미 L자와 정확히 일치하면 암기로 센다.
  - L은 Carlini의 50 토큰을 Kanana 토크나이저로 환산한 문자 수로 정하고 명시한다. k는 여러 값으로 곡선을 보고한다.
- 대조
  - 학습 책 접두와 보류 책 접두를 비교한다(차이 = 암기).
  - 적응 모델과 기반 모델을 비교한다(학습 미노출 기준선, Carlini 2023).
- 판정
  - 학습-보류 차이의 책 단위 부트스트랩 95% CI가 0을 넘으면 "암기 있음"으로 판정한다.
  - 2자 접두 일치 차이는 보조 지표로만 쓴다.
  - n-gram 신규성은 보류 실제문 기준선과 비교해 보고한다(McCoy 등 2023).
- 분할 전 이본·재간본 근접 중복을 점검한다(Lee 등 2022).

### 미확인 및 한계
- 다음 문헌은 서지만 확인했다: Koehn 2004의 구체 절차, Dekker 등 2019의 매칭 기준, MacBERTh 논문들의 평가 단위, Mielke 블로그 원문.
- "교사 일치 80%", "Jaccard 0.05", "판별기 AUC 0.75", "BPC 0.02"는 모두 선행연구의 고정 기준을 찾지 못했다. 권고안에서는 사전 지정 실질 기준으로 표기하거나 데이터 기반(seed SD 배수)으로 대체했다.
- 위 [계산] 표는 seed 잡음이 정규분포를 따르고 서로 독립이라는 가정에 기반한다. 실제로는 같은 seed가 두 방법에 같은 데이터 순서를 주면 상관이 생겨 차이 SD가 더 작아질 수 있다. 실측 짝 seed 차이의 SD로 갱신할 것을 권한다.
