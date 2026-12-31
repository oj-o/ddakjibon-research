# 해외 선행연구 검토: 서브컬처·대중서사 + ML, 역사언어 LM, 연구목적·시사점 도출 방법론 (연구 ⑪, 2026-12-31)

작성일: 2026-12-31
범위: 본 연구(딱지본 303권, 소형 LM 적응 가능성 검토)의 목적 설정과 시사점 (a)–(d)를 해외 선행연구와 대조한다. 사용자 요청에 따라 **서브컬처(대중·장르·팬 서사)+ML** 연구를 중심에 두고, 역사언어·도메인 LM은 짧게 다룬다.

표기 규칙
- [V] 웹 검색·원문(초록 또는 공개 PDF)으로 서지와 해당 주장을 확인함
- [V-서지] 서지 정보(저자·연도·발표처)만 확인했고, 내용 주장은 초록 수준이거나 확인하지 않음
- 확인하지 못한 항목은 §7에 따로 적었다. 본문 숫자는 모두 원문이나 초록에서 가져왔고, 추정한 수치는 없다.
- 다른 문서에서 이미 다룬 문헌(EEVE, WECHSEL, LoRA, Carlini, GLTR, LitBank, Dror, Card 2020 등)은 여기서 다시 검토하지 않았다.

---

## 1. 서브컬처·대중서사 + ML 선행연구 (본론)

딱지본은 1910–30년대의 값싼 대량 인쇄 대중소설이다. 해외 연구에서 이에 가장 가까운 대상은 다음 세 갈래다. (1) 오늘날의 대중·팬 서사(팬픽션, 웹소설, 라이트노벨·만화), (2) 과거의 저가 대중 인쇄물(다임노블, 챕북, 펄프), (3) 정전(canon)과 대중작의 비교(LLM의 기억, 예측 가능성). 아래에서는 각 연구가 목적을 어떻게 세우고, 어떤 자료와 방법을 쓰고, 무엇으로 평가하고, 어떤 시사점을 끌어냈는지를 정리한다.

### 1.1 팬픽션

**Milli & Bamman (2016), "Beyond Canonical Texts: A Computational Analysis of Fanfiction", EMNLP 2016, pp. 2048–2053, doi:10.18653/v1/D16-1218** [V]
- 목적: 계산 소설 연구가 정전에 치우쳐 있다는 문제를 지적하고, 팬픽션을 "생산과 소비가 한 생태계에 함께 있는" 자료로 제시한다. 구체적 가설을 검증하기보다는 이 자료가 NLP·계산사회과학·DH에 어떤 **활용 가능성(affordances)**을 주는지 보여 주는 데 목적을 둔다. 스스로 "팬픽션에 계산 방법을 적용한 첫 연구"라고 밝힌다.
- 자료: fanfiction.net, 2016년 3–4월 수집. 정전(canon) 9,246개, 이야기 5,983,038편, 토큰 약 552억, 리뷰 약 1.6억 건, 사용자 약 209만 명, 44개 언어(영어 88%). 이용약관 때문에 데이터는 공개하지 않고 수집 도구만 공개했다.
- 방법: Project Gutenberg에 원작이 있는 10개 정전을 골라 BookNLP로 인물을 추출하고, 원작과 팬픽션의 인물 언급 비율을 비교했다. 리뷰를 이용해 독자 반응을 모델링했다.
- 결과: 팬픽션은 원작에 비해 주인공 비중이 낮고, 여성 인물에 배분하는 주의에 통계적으로 유의한 차이가 있다. 독자 반응 모델링의 틀을 제시했다.
- 시사점의 형식: "이 자료로 무엇을 할 수 있는가"라는 **가능성 제시형** 목적이다. 본 연구의 "가능성 검토" 틀과 같은 계열로, DH 분야에서 받아들여지는 목적 설정이라는 선례가 된다.

**Pianzola, Rebora & Lauer (2020), "Wattpad as a resource for literary studies…", PLOS ONE 15(1): e0226708, doi:10.1371/journal.pone.0226708** [V]
- 목적: 디지털 소셜 리딩 플랫폼을 문학 연구 자원으로 제시한다. 13개 언어에 걸쳐 독자가 선호하는 주제와 장르의 역할을 살핀다.
- 방법: 계량 분석과 질적 분석을 함께 쓴 혼합 방법. 결과: 틴픽션을 읽을 때는 정서적 사회 상호작용이, 고전을 읽을 때는 사회·인지적 상호작용(집단 지성)이 우세했다.
- 시사점: 장르에 따라 독서 행동이 다르다. 대중 장르를 고전과 따로 분석하는 것이 정당하다는 근거가 된다.

**Johnson, Bertsch, Deal & Strubell (2025), "FicSim: A Dataset for Multi-Faceted Semantic Similarity in Long-Form Fiction", Findings of EMNLP 2025 (arXiv:2510.20926)** [V]
- 목적: 최근 작성된 장편 소설(AO3 기반)로 12개 축의 유사도 데이터셋을 만든다. 공공영역 문학을 쓰면 데이터 오염 문제가 생긴다는 점을 동기로 명시한다. 축은 작가가 단 메타데이터로 정하고 DH 연구자가 검증했으며, 작가의 지속적 동의를 우선했다.
- 결과: 임베딩 모델들은 문학 연구에 쓸모 있는 의미 범주보다 표면 특징에 치우치는 경향을 보였다.
- 시사점: 대중 서사 자료를 쓸 때는 **오염 회피와 작가 동의**가 평가 설계의 일부가 된다.

### 1.2 웹소설·온라인 문학 (중국·일본·한국)

**Wang et al. (2023), "Findings of the WMT 2023 Shared Task on Discourse-Level Literary Translation: A Fresh Orb in the Cosmos of LLMs", WMT 2023, pp. 55–67, doi:10.18653/v1/2023.wmt-1.3** [V]
- 자료: GuoFeng Webnovel Corpus. 중국어 웹소설 179편, 연속 22,567장, 14개 장르(판타지·SF·로맨스 등), 약 200만 문장. 전문 번역가의 영어 번역이 붙어 있다. 저작권 있는 자료를 플랫폼(China Literature)과 협력해 공개했다.
- 평가: 자동 지표와 함께 문학 번역용 **인간 평가 기준**을 따로 공개했다.
- 시사점: 대중 장르 텍스트를 쓸 때 **권리자와의 협력**과 **인간 평가 기준 공개**가 공유 과제의 표준이 될 수 있음을 보여 준다.

**Lin, Zheng & Wang (2026), "WebNovelBench: Placing LLM Novelists on the Web Novel Distribution", Findings of EACL 2026 (arXiv:2505.14818)** [V]
- 자료와 방법: 중국 웹소설 4,000편 이상. 시놉시스를 주고 이야기를 생성하게 한 뒤, LLM 심판이 8개 서사 차원으로 점수를 매긴다. 점수는 PCA로 합쳐 인간 작품 분포 안의 백분위로 바꾼다. LLM 24개를 비교했다.
- 결과: 인간 걸작, 인기 웹소설, LLM 생성물이 구별된다고 보고한다.
- 한계(검토자 판단): 평가가 LLM 심판에 의존한다. Chakrabarty et al. (2024)(§1.6)는 LLM 심판이 전문가 판단과 상관하지 않는다고 보고했으므로 이 설계는 논쟁 여지가 있다.

**Zhang et al. (2025), "DITING: A Multi-Agent Evaluation Framework for Benchmarking Web Novel Translation", arXiv:2510.09116** [V] (프리프린트)
- 전문가가 주석한 중영 문장쌍 1.8만 개 이상, 6개 차원(관용구, 어휘 중의성, 용어 현지화, 시제 일관성, 영대명사, 문화적 안전성). 300쌍짜리 메타평가셋 MetricAlign을 함께 만들었다.
- 결과: 다중 에이전트 평가기(AgentEval)가 자동 지표 7종 가운데 인간 판단과 가장 높게 상관했다. 중국어 중심으로 학습한 LLM이 더 큰 외국 모델보다 나았다.
- 시사점: 장르 고유의 언어 현상을 평가 차원으로 명시하라는 설계 원칙. 본 연구의 옛 표기 선택이나 혼동 모음 과제처럼 현상별로 쪼갠 평가와 같은 방향이다.

**Ma et al. (2026), "Creative Convergence or Imitation? Genre-Specific Homogeneity in LLM-Generated Chinese Literature", arXiv:2603.14430** [V] (프리프린트)
- 프로프(Propp)의 서사 기능을 현대 웹서사에 맞게 34개로 확장했다. 이 틀로 LLM이 생성한 웹소설 서사를 전문가가 주석했다(약 1.0k건).
- 결과: LLM은 구조적으로 획일화된 이야기, 반복되는 사건 배열, 상투적인 결말을 만든다. 저자들은 그 원인을 LLM이 서사 기능의 의미를 이해하지 못하는 데서 찾는다.
- 시사점: "정형적 장르"를 생성할 때 **장르 충실성과 모델 고유의 획일화를 구별해야 한다**.

**Yu & Pianzola (2024), "Across the Pages: A Comparative Study of Reader Response to Web Novels in Chinese and English on Qidian and WebNovel", CHR 2024 (CEUR Vol. 3834, paper63)** [V]
- 같은 작품에 대한 중국어 댓글(Qidian)과 영어 댓글(WebNovel)을 토픽 모델링으로 비교했다. 두 공동체 모두 인물 형상화와 이야기 전개를 중시하지만, 문화 특유의 표현과 플랫폼의 성격이 상호작용을 바꾼다.
- 시사점: 대중 서사 연구에서 **독자 반응**은 텍스트 모델링과 나란히 놓이는 평가 축이다. 딱지본에는 남은 독자 반응 자료가 거의 없어서, 이 축을 쓸 수 없다는 한계를 명시해야 한다.

**COLING 2025 웹소설 개체명 코퍼스 (aclanthology 2025.coling-main.259)** [V-서지] 중국 웹소설 400장, 1,214,283토큰, XuanHuan(동양 판타지)과 역사 두 장르. 저자명과 정확한 제목은 확인하지 못했다(§7).

일본: 「小説家になろう」 기반 데이터셋 Syosetu711K(약 71.17만 편, 2023년 3월 수집)는 **논문이 아니라 Hugging Face 데이터셋 카드**다. 무단 수집 논란이 보도되었으므로[V-서지: Anime News Network 2024-05-13] 학술 인용 대상으로 쓰기 어렵다. 한국 웹소설을 학습한 LM에 관한 동료심사 논문은 이번 검색에서 찾지 못했다(§7). 이것 자체가 공백이며, 한국 대중서사와 LM을 잇는 본 연구의 위치를 설명하는 근거가 된다.

### 1.3 과거의 저가 대중 인쇄물: 다임노블·챕북·펄프

**Short (2019), "Text Mining and Subject Analysis for Fiction; or, Using Machine Learning and Information Extraction to Assign Subject Headings to Dime Novels", Cataloging & Classification Quarterly 57(5): 315–336, doi:10.1080/01639374.2019.1653413** [V]
- 대상: 미국 다임노블(1860–1915년경의 값싼 대중소설). 딱지본에 가장 가까운 해외 대응물이다. Northern Illinois University는 다임노블 5.5만 권 이상을 소장하며 디지털화하고 있고, 이 연구는 디지털화된 약 7,000권을 다룬다.
- 목적과 방법: 분류, 키워드 추출, 개체명 인식, 군집화, 토픽 모델링으로 주제명(subject heading)을 붙여 **목록 작성과 디지털화 작업의 생산성을 높이는 것**.
- 시사점의 형식: 해석보다 **도서관·아카이브 업무 보조**에 목적을 둔다. 본 연구의 시사점 (c) "판독·점검 보조"와 같은 계열의 실무형 목적이다.

**National Library of Scotland, "Chapbooks printed in Scotland" 데이터셋, doi:10.34812/vb2s-9g58** [V-서지]
- 약 1700–1899년에 인쇄된 챕북 3,000점 이상의 이미지·텍스트·목록을 대규모 계산 분석용으로 공개했다. OCR은 정제하지 않은 원본이다. 이를 쓴 연구로 삽화를 검색하는 컴퓨터 비전 작업(Dutta, Bergel, Zisserman)과 Late Modern Scots 통계 분석 장(Laitinen 2025, Cambridge)이 있다[V-서지].
- 시사점: 저가 대중 인쇄물은 **기관 단위의 공개 데이터셋**으로 먼저 정비된 다음 연구에 쓰인다. 본 연구의 시사점 (a)(더 디지털화하라)와 같은 경로다.

**Columbia University Narrative Intelligence Lab, "Fast Fiction Papers" 프로젝트** [V-서지] (결과 없음, 연구설계 단계)
- 연구 1: 펄프의 대량 생산 체제가 소설을 내적으로 더 예측 가능하게 만들었는지 검증한다. 다른 펄프 작가의 글로 미리 빼 둔 펄프 작가의 글을 예측해 대조 코퍼스와 비교하며, 베이지안 틀, 같은 장르 설계, 펄프 이전의 역사적 기준선, 동시대 비펄프 대조군을 쓴다. CHR 2027 단편 트랙에 연구설계로 제출되었다(2026년 8월).
- 연구 2: Internet Archive 펄프 잡지 컬렉션에서 축자적 재사용과 바꿔쓴 재사용을 탐지한다(경북대 디지털인문학 공학센터와 협업).
- 시사점: "정형적 대중 장르는 LM에게 더 예측 가능한가"라는 질문을 **사전 설계된 대조군 비교**로 검증하려는 시도가 이제 막 시작되었다. 결과는 아직 없으므로 근거로 쓸 수는 없고, 설계를 참고할 대상이다.

페니 드레드풀(penny dreadful)이나 펄프를 LM으로 직접 분석한 동료심사 논문은 이번 검색에서 찾지 못했다(§7).

### 1.4 만화

**Aizawa et al. (2020), "Building a Manga Dataset 'Manga109' With Annotations for Multimedia Applications", IEEE MultiMedia 27(2): 8–18** [V-서지]
**Li, Aizawa & Matsui (2024), "Manga109Dialog: A Large-scale Dialogue Dataset for Comics Speaker Detection", IEEE ICME 2024 (arXiv:2306.17469)** [V-서지]
- 화자와 대사를 잇는 주석 13만 쌍 이상. 만화 연구는 주로 **멀티모달 검출·화자 추정 데이터셋** 구축이 목적이고, 텍스트 LM 적응 연구는 드물다. 본 연구와는 "대중 매체의 인물·대사 추출" 과제라는 점에서만 닿는다.

### 1.5 LLM은 대중작과 정전 가운데 무엇을 더 아는가 (기억·오염)

**Chang, Cramer, Soni & Bamman (2023), "Speak, Memory: An Archaeology of Books Known to ChatGPT/GPT-4", EMNLP 2023, pp. 7312–7327, doi:10.18653/v1/2023.emnlp-main.453** [V]
- 목적: 닫힌 모델이 어떤 책을 아는지 추적하는 "데이터 고고학". 문화분석(cultural analytics)에서 측정 타당성이 위협받는지 묻는다.
- 자료와 방법: 1749–2020년 소설 571편. 인물명 빈칸 채우기(name cloze)로 멤버십을 추론한다.
- 결과: 기억 정도는 **해당 책의 구절이 웹에 등장하는 빈도와 연동**된다. 가장 강하게 기억된 책은 SF·판타지, 1928년 이전의 공공영역 인기작, 베스트셀러였다. 출간 연도 예측 같은 하위 과제의 성능은 기억된 책에서 훨씬 높았다.
- 저자들의 시사점: "인기 텍스트는 모델 성능의 좋은 척도가 아니다." 학습 데이터가 공개된 열린 모델을 써야 한다.
- 본 연구와의 관계: 딱지본은 웹에 거의 없으므로 기억이 약할 것이라고 예측할 수 있고, 본 연구의 기억 흔적 없음(단순 접두 검사) 결과와 맞는다. 다만 **고소설 재간본(유명 작품)은 웹에 원문과 현대역이 많을 수 있어** 기저 모델이 이미 알고 있을 가능성이 있다. 이 점은 §4.5에서 다룬다.

**D'Souza & Mimno (2023), "The Chatbot and the Canon: Poetry Memorization in LLMs", CHR 2023, CEUR Vol. 3558, paper5712** [V] (세부 수치는 Cornell 대학 보도자료로 확인)
- 미국 시인 60명의 시 240편 가운데 ChatGPT는 72편, PaLM은 10편을 재현했고, Pythia와 GPT-2는 한 편도 온전히 재현하지 못했다. 기억 여부를 가장 잘 예측한 변수는 1983년판 Norton Anthology 수록 여부, 즉 **정전에 들었는지**였다.
- 시사점: 기억은 장르나 대중성 그 자체보다 **유통량과 정전화 정도**에 따른다. 딱지본처럼 정전 밖에 있고 웹 유통도 적은 자료는 기억 위험이 낮다고 볼 근거가 된다.

### 1.6 대중작은 LM에게 더 "예측 가능한가" (정전 대비 perplexity)

**Wu, Bizzoni, Moreira & Nielbo (2024), "Perplexing Canon: A study on GPT-based perplexity of canonical and non-canonical literary works", LaTeCH-CLfL 2024, pp. 172–184, doi:10.18653/v1/2024.latechclfl-1.16** [V]
- 자료: 1880–2000년 미국 소설 9,089편(도서관 소장 수 기준, 미스터리·SF 같은 장르 소설 포함). 모델: GPT-2 계열 모델과 저자들이 직접 학습한 모델.
- 결과: 정전 텍스트가 더 높은 perplexity를 보인다. 저자들은 그 주된 원인을 더 명사적인 문체와 더 다양한 어휘로 본다.

**Bizzoni, Feldkamp, Lassen, Jacobsen, Thomsen & Nielbo (2024), "Good Books are Complex Matters: Gauging Complexity Profiles Across Diverse Categories of Perceived Literary Quality", arXiv:2404.04022** [V] (프리프린트)
- GPT-2로 perplexity를 쟀다. **베스트셀러와 GoodReads 고평점 군은 평균보다 perplexity가 낮고**(더 예측 가능하고 단순한 언어), 정전과 노벨상 텍스트가 가장 높다. 저자들은 이를 대중적 성공을 설명하는 "접근 가능하고 예측 가능한 언어"로 해석한다.

**Johnson (2025), "Computing the Formal and Institutional Boundaries of Contemporary Genre and Literary Fiction", arXiv:2511.10546 (CHR 2025 발표 예정으로 표기)** [V-서지]
- Piper의 CONLIT 자료로 문학 소설과 장르 소설(로맨스·미스터리·SF)의 형식 표지를 비교했다. 범주마다 통계적으로 유의한 형식 표지가 있다고 보고한다.

정리: 현대 영어 소설에서는 **대중·베스트셀러 텍스트가 LM에게 더 예측 가능하다**는 증거가 두 편 있다[V]. 다만 (i) GPT-2 규모 모델과 현대 영어에 한정되고, (ii) "장르 소설 대 문학 소설"을 깨끗하게 분리한 비교는 아니며, (iii) 역사적 대중 인쇄물에 대한 검증(Columbia 펄프 연구)은 아직 결과가 없다.

### 1.7 이야기 생성과 문체 모방

**Fan, Lewis & Dauphin (2018), "Hierarchical Neural Story Generation", ACL 2018, pp. 889–898, doi:10.18653/v1/P18-1082** [V]
- Reddit WritingPrompts에서 모은 인간 작성 이야기 약 30만 편. 전제(premise)를 먼저 만들고 본문을 생성하는 계층 모델이다. 인간 평가에서 비계층 기준선보다 약 2:1로 선호되었다. 온라인 아마추어 창작 공동체를 생성 연구의 자료로 쓴 초기 표준 사례다.

**Lucy & Bamman (2021), "Gender and Representation Bias in GPT-3 Generated Stories", Workshop on Narrative Understanding 2021, pp. 48–55, doi:10.18653/v1/2021.nuse-1.5** [V]
- GPT-3 생성 이야기(1.61억 토큰 이상)와 같은 첫 문장으로 시작하는 책 발췌(3,200만 토큰 이상)를 비교했다. 생성 이야기는 젠더 고정관념을 재생산한다. **실제 문학을 통제군으로 둔 비교 설계**를 쓴 사례다.

**Chakrabarty, Laban, Agarwal, Muresan & Wu (2024), "Art or Artifice? Large Language Models and the False Promise of Creativity", CHI 2024 (arXiv:2309.14556)** [V]
- Torrance 창의성 검사를 바탕으로 14개 이진 검사로 된 TTCW를 만들고, 전문가가 48편을 평가했다. LLM이 쓴 이야기는 전문 작가의 이야기보다 TTCW 검사를 3–10배 적게 통과했다. **LLM 평가기는 전문가 평가와 양의 상관을 보이지 않았다.**
- 시사점: 생성물 평가에서 전문가 평가를 자동 판별기나 LLM 심판으로 바꿀 수 없다는 근거.

**Underwood, Nelson & Wilkens (2025), "Can Language Models Represent the Past without Anachronism?", arXiv:2505.00030** [V] (프리프린트, 데이터·코드: GPT-1914 저장소)
- 목적 설정: 스스로 "**난이도에 대한 초기 평가(initial assessment of difficulty)**"라고 규정하고, 기준을 낮게 잡았다고 밝힌다. 모든 해법을 시험하거나 모범 사례를 정하려는 것이 아니라 몇 가지 단순한 전략이 예상보다 잘 되는지 본다는 것이다. 본 연구의 "가능성 검토"와 가장 가까운 목적 설정이다.
- 결과: 프롬프트(맥락 내 학습)는 대체로 효과가 없었다. 수백 개 예시로 미세조정하면 시대 문체를 꽤 그럴듯하게 흉내 낸다. 자동 심판(COHA 1810–2009로 미세조정한 출간 연도 예측기)은 속일 수 있었지만 **인간 독자는 둘을 맞대어 비교할 때 여전히 진짜 텍스트와 구별했다**. 전문가 3명이 각 120개의 생성물을 판정한 첫 프로토콜에서 일치율은 79.4%, Cohen's κ는 0.554였다. 저자들은 21세기 독자에게는 그런 판정이 어렵다고 보고했다.
- 시사점: 미세조정만으로는 시대착오 위험을 없애기 어렵다. 시대 문헌으로 사전학습을 해야 할 수 있다. 인간 판정도 어려우므로 **자동 벤치마크를 구성하는 일 자체가 과제**다.

**Han et al. (2025), "Pastiche Novel Generation Creating: Fan Fiction You Love in Your Favorite Author's Style", arXiv:2502.15616** [V-서지] Harry Potter와 홍루몽을 대상으로 계층형 LoRA(WriterLoRA)로 문체·인물·플롯을 모방한다. 평가 방식은 초록에서 확인하지 못했다.

**Migal et al. (2024), "Overview of Long Story Generation Challenge (LSGC) at INLG 2024", INLG 2024 Generation Challenges (aclanthology 2024.inlg-genchal.4)** [V] 과제는 Harry Potter 팬픽션처럼 긴 이야기를 생성하는 것이고, 통계 지표와 인간 평가 프로토콜을 함께 썼다.

### 1.8 이 분야의 평가 방법 정리

| 평가 유형 | 사용 연구 | 본 연구의 대응 |
|---|---|---|
| 기술 통계·대조 분석(인물 비중, 젠더) | Milli & Bamman 2016; Lucy & Bamman 2021 | 없음 |
| 실제 문학 통제군 대비 비교 | Lucy & Bamman 2021; Wu et al. 2024 | 기저 모델 대비 BPC, 실제 텍스트 대비 판별기 |
| Perplexity를 텍스트 속성 측정치로 사용 | Wu et al. 2024; Bizzoni et al. 2024 | 권별 BPC(모델 측정치로 사용) |
| 기억·오염 검사(name cloze) | Chang et al. 2023; D'Souza & Mimno 2023 | 단순 접두 검사만 함 |
| 전문가 인간 평가(일치도 보고) | Underwood et al. 2025(κ); Chakrabarty et al. 2024; Fan et al. 2018; WMT23 | **없음** |
| LLM 심판 | WebNovelBench; DITING(인간 상관으로 검증) | 교사 LLM 두 개의 출력을 정답 대용으로 사용 |
| 업무 생산성(목록·주제명) | Short 2019 | 판독 점검(인공 오류) |
| 독자 반응 자료 | Milli & Bamman 2016; Pianzola et al. 2020; Yu & Pianzola 2024 | 자료 없음 |

요점: 서브컬처+ML 연구의 다수는 **새 자료를 소개하고 그 활용 가능성을 보이는** 것을 목적으로 삼는다. 생성 연구는 갈수록 **전문가 인간 평가와 평가자 간 일치도**를 요구한다. LLM 심판은 인간 판단과의 상관으로 검증한 경우에만 받아들여진다.

---

## 2. 역사언어·도메인 LM (요약)

| 연구 | 자료 규모 | 방법 | 평가 | 주요 결과·시사점 |
|---|---|---|---|---|
| Manjavacas & Fonteyn 2021 MacBERTh (NLP4DH 2021, pp. 23–36); 2022 "Adapting vs. Pre-training Language Models for Historical Languages" (JDMDH, doi:10.46298/jdmdh.9152) [V] | 영어 1450–1950 | 처음부터 사전학습 vs 현대 모델 추가 사전학습 | 품사·NER·WSD·문장 시기 판별(하위 과제) | 역사 영어에서는 **처음부터 사전학습한 모델이 적응 모델보다 강했다** |
| Schweter, März, Schmid & Çano 2022 hmBERT (CLEF 2022 Working Notes, CEUR pp. 1109–1129; arXiv:2205.15575) [V] | 독·영·불·스웨덴·핀란드 역사 신문 OCR | 역사 다국어 BERT | NER F1(HIPE-2022) | 언어별로 따로 미세조정한 쪽이 단일 다국어 모델보다 나았다 |
| Bamman & Burns 2020 Latin BERT (arXiv:2009.10053) [V] | 약 6.427억 토큰 | BERT를 처음부터 학습 | 품사(UD 3종), 의미 검색 | 정적 임베딩보다 낫고 품사 태깅에서 새 최고 성능 |
| Gururangan et al. 2020 "Don't Stop Pretraining" (ACL 2020, pp. 8342–8360) [V] | 4개 도메인, 8개 과제 | 도메인·과제 적응 추가 사전학습 | 분류 성능 | 도메인 안의 2단계 사전학습이 효과적 |
| Röttger & Pierrehumbert 2021 (Findings EMNLP 2021, pp. 2400–2412, doi:10.18653/v1/2021.findings-emnlp.206) [V] | Reddit 3년 | 시간 적응 | MLM과 하위 분류 | 시간 적응은 MLM과 하위 과제를 개선하지만, **시간+도메인 적응이 도메인 적응만 한 것보다 낫지 않았다**. 시간 적응은 사건에 따른 변화를 잡을 뿐 과제에 중요한 변화는 잡지 못했다 |
| Muennighoff et al. 2023 "Scaling Data-Constrained Language Models" (NeurIPS 2023; arXiv:2305.16264) [V] | 1천만–90억 파라미터, 400개 이상 모델 | 반복 데이터 스케일링 | 테스트 손실, 하위 과제 | 고정 계산량에서 **4에폭까지 반복하면 새 데이터와 거의 차이가 없고**, 그 이상은 효용이 0에 수렴 |
| Warstadt et al. 2023 BabyLM Findings (CoNLL BabyLM, pp. 1–34, doi:10.18653/v1/2023.conll-babylm.1) [V] | 1천만/1억 단어 트랙 | 소규모 데이터 사전학습 경진 | BLiMP 등 | 아키텍처(LTG-BERT) 선택이 중요했고, 커리큘럼 학습은 대체로 효과가 없었다 |

본 연구와의 관계. 본 연구는 처음부터 사전학습하지 않고 **기존 8B 모델에 LoRA와 어휘 확장**을 했다. MacBERTh의 결론(처음부터 학습한 모델이 더 낫다)과 Underwood et al. 2025의 추측(시대 문헌 사전학습이 필요할 수 있다)은 이 선택이 차선일 수 있음을 시사한다. 다만 딱지본 1,670만 자는 처음부터 사전학습하기에는 작은 규모다. BabyLM의 최소 트랙이 1천만 단어이므로 문자 수와 단어 수를 맞춰 보면 비교할 만한 규모다. 이 점은 §5에서 다룬다.

---

## 3. 연구목적 설정과 시사점 도출의 방법론

### 3.1 계산 문학 연구 비판과 그 응답

- **Da (2019), "The Computational Case against Computational Literary Studies", Critical Inquiry 45(3): 601–639, doi:10.1086/702594** [V-서지; 논지는 2차 보도로 확인] 통계적 문학 해석은 진부한 결과를 내거나, 흥미로운 결과라도 재현성과 강건성이 없다고 비판한다. Piper의 *Enumerations*와 Underwood의 *Distant Horizons*를 대상으로 삼았다. Underwood는 Chronicle of Higher Education에 반론을 썼다[V-서지]. Critical Inquiry 온라인 포럼의 참여자 목록은 확인하지 못했다(§7).
- **Underwood (2019), *Distant Horizons: Digital Evidence and Literary Change*, University of Chicago Press** [V-서지] 계산 방법은 전통 비평을 대체하지 않으며, 장르 분화나 젠더 역할 같은 대규모 변화를 다루는 데 쓴다고 본다. 장르 수명 장("The Life Spans of Genres")은 Underwood 2016 "The Life Cycles of Genres"(Journal of Cultural Analytics)에 바탕을 둔다[V-서지]. 이 글은 장르를 생산·수용 전통이 구성하는 사회 제도로 보고 예측 모델로 검증한다.
- **Bode (2020), "Why You Can't Model Away Bias", Modern Language Quarterly 81(1): 95–124, doi:10.1215/00267929-7933102** [V-서지] 데이터셋 구성을 검토하고 맥락화하지 않은 채 통계 분석만으로 비평적·역사적 이해에 이른다는 주장을 비판한다.
- **Piper (2020), *Can We Be Wrong? The Problem of Textual Evidence in a Time of Data*, Cambridge Elements, doi:10.1017/9781108922036** [V] 핵심 문제는 개별 관찰에서 일반적 믿음으로 신뢰성 있게 넘어가는 **일반화**다. 혼합 방법이 증거 기반 논증을 뒷받침한다고 본다.
- **Moretti (2000), "The Slaughterhouse of Literature", MLQ 61(1): 207–227** [V-서지]; **Algee-Hewitt et al. (2016), "Canon/Archive: Large-scale Dynamics in the Literary Field", Stanford Literary Lab Pamphlet 11** [V-서지] 정전 밖의 "아카이브"(읽히지 않은 대다수)를 연구 대상으로 삼는 틀이며, 인기(popularity)와 위신(prestige)을 정전 진입의 두 경로로 구분한다.

### 3.2 LLM 시대 문화분석의 목적 설정

- **Bamman, Chang, Lucy & Zhou (2024), "On Classification with Large Language Models in Cultural Analytics", CHR 2024, pp. 494–527 (arXiv:2410.12029)** [V] 프롬프트 기반 LLM은 이미 확립된 영어 과제에서는 지도학습 모델과 경쟁할 만하지만 **새로 만든 과제에서는 뒤진다**. LLM은 이론 검증에 들어가는 입력, 즉 의미를 파악하는 도구로 쓸 수 있다.
- **Chang et al. 2023** [V] 오염이 측정 타당성을 위협하므로 학습 데이터가 알려진 모델을 써야 한다.
- **Underwood et al. 2025** [V] "초기 난이도 평가"로 목적을 좁히고 결론을 "가설과 일치한다" 수준으로 표현한다.

### 3.3 받아들여지는 목적·시사점 표현

선행연구를 종합하면 다음 표현은 방어할 수 있다.
1. **자료·활용 가능성 제시형** ("이 자료로 무엇을 할 수 있는가", Milli & Bamman 2016, Short 2019): 새 코퍼스에 첫 계산 분석을 할 때 표준적인 표현이다.
2. **난이도·가능성 초기 평가형** (Underwood et al. 2025): 기준을 낮게 명시하고, 단순한 전략 몇 가지만 시험했다고 밝히고, 결론을 "혼재(mixed)"나 "가설과 일치"로 표현한다.
3. **업무 보조형** (Short 2019, WMT23의 번역): 해석 주장 대신 목록 작성, 번역, 점검의 생산성을 말한다.

반대로 다음 표현은 비판받기 쉽다(Da 2019, Bode 2020, Piper 2020).
- 모델 지표(BPC 등)만으로 문학사적 주장("어느 시기 언어가 더 ~하다")을 하는 것
- 데이터셋 구성(무엇이 디지털화되어 살아남았는가)을 검토하지 않고 코퍼스를 시대나 장르의 대표로 다루는 것
- 한 번의 분할이나 한 모델의 수치를 일반화하는 것

---

## 4. 본 연구 시사점 (a)–(d) 대조

판정 기호: 일치 / 확장 / 상충 / 다루지 않음

### 4.1 (a) 핵심 지렛대는 계산이나 기법이 아니라 데이터다 → 같은 장르 텍스트를 더 디지털화하라

| 근거 | 판정 | 설명 |
|---|---|---|
| Muennighoff et al. 2023 [V] | 일치(부분) | 반복 학습의 효용은 줄어든다. 본 연구에서 6회 학습이 4회보다 나아지지 않고 1.5–2.5회 이후 과적합된 것은, 이 논문의 "4에폭까지는 거의 무해" 결과보다 **더 이른 포화**다. 사전학습이 아니라 LoRA 미세조정이고 데이터가 작다는 차이 때문일 수 있다. 같은 현상이라고 단정하지 말아야 한다. |
| Gururangan et al. 2020 [V] | 일치 | 도메인 안의 데이터 추가가 효과적이다. |
| Röttger & Pierrehumbert 2021 [V] | 일치·확장 | 시간 적응을 더해도 도메인 적응을 넘지 못했다. 본 연구에서 같은 시기(1945년 이전)의 잡지·신문을 섞은 효과가 딱지본을 두 배로 늘린 효과의 5–8%에 그친 것과 같은 방향이다. 본 연구는 이를 **"시대보다 장르(대중소설) 도메인이 중요하다"**는 역사 자료 사례로 확장한다. |
| Short 2019; NLS 챕북 [V/V-서지] | 일치 | 저가 대중 인쇄물 연구는 기관이 디지털화하고 데이터셋을 공개한 뒤에야 가능했다. "더 디지털화하라"는 시사점은 이 분야의 경로와 맞는다. |
| Milli & Bamman 2016 [V] | 확장 | 현대 팬픽션은 552억 토큰 규모이고, 역사 대중소설은 그보다 몇 자릿수 작다. 이 규모 차이 때문에 역사 서브컬처 자료에서는 데이터 확보가 제약 조건이 된다. |

**증거가 약한 부분**: 데이터 효과는 BPC로만 측정했다. 하위 과제(오류 탐지, 추출)에서도 데이터가 지렛대인지는 보이지 않았다. Gururangan과 MacBERTh는 하위 과제로 판정했다. "데이터가 지렛대"라는 말은 "**언어모델링 지표에서**"로 한정해야 한다.

### 4.2 (b) 역사 문자의 표기 처리(토크나이저 확장)가 중요하다

| 근거 | 판정 | 설명 |
|---|---|---|
| MacBERTh 2021/2022 [V] | 일치(간접) | 역사 언어에서는 현대 모델을 그대로 쓰는 것보다 역사 자료에 맞춘 처리가 유리하다. 다만 이 연구가 비교한 것은 어휘가 아니라 사전학습 방식이다. |
| 서브컬처+ML 문헌 | 다루지 않음 | 팬픽션·웹소설 연구는 현대 표준 문자를 쓰므로 표기 문제가 생기지 않는다. 본 연구 고유의 기여다. |
| 본 연구 내부 근거 | 주의 | 이득은 권별 옛한글 비율과 상관했고(ρ=0.82) 출간 연도와는 상관하지 않았다. 따라서 (b)는 **"대중 장르라서"가 아니라 "문자 체계 때문에"** 성립하는 시사점이다. 장르 시사점과 섞지 말아야 한다. |

**증거가 약한 부분**: 학습 텍스트를 맞춘 비교에서 이득은 0.05–0.09 BPC로 줄었다. 하위 과제에서 어휘 확장이 효과가 있는지는 옛 표기 선택 과제 외에는 확인하지 않았다.

### 4.3 (c) 소형 LM은 판독·점검을 보조할 뿐 독해·해석을 대신하지 않는다

| 근거 | 판정 | 설명 |
|---|---|---|
| Bamman et al. 2024 [V] | 일치 | LLM은 새로 만든 과제에서 지도학습 모델에 뒤진다. 본 연구의 개방형 추출 실패와 같은 방향이다. |
| Underwood et al. 2025 [V] | 일치 | 미세조정으로 시대 문체는 흉내 내지만 인간은 구별한다. 본 연구의 생성물 판별 AUC 0.875–0.9와 같은 방향이다. 다만 본 연구의 판별자는 기계이고 인간이 아니다. |
| Chakrabarty et al. 2024 [V] | 일치 | 생성 서사는 전문가 기준에 크게 못 미치고, LLM 심판은 신뢰할 수 없다. |
| Ma et al. 2026 [V] | 일치·경고 | LLM 생성 웹서사는 구조적으로 획일화된다. 반복 패널티로 표면의 반복을 고쳐도 구조 수준의 정형성은 남을 수 있다. |
| Short 2019 [V] | 일치 | 대중 인쇄물에서 ML의 1차 용도를 목록·디지털화 업무 보조로 설정한 선례. |

**증거가 약한 부분(중요)**
1. 오류 탐지(AUC 0.943)는 **인공적으로 넣은 오류**로 평가했다. 실제 판독 오류와 분포가 다를 수 있다. Underwood et al. 2025와 Chakrabarty et al. 2024 수준의 근거를 갖추려면 실제 오류에 대한 전문가 판정이 필요하다.
2. 추출 평가의 기준이 **교사 LLM 두 개의 일치도(0.48)**다. 인간 정답이 없으므로 "추출이 실패했다"는 결론도 "교사 수준에 못 미쳤다"는 뜻으로 한정해야 한다.
3. 오류 탐지가 문자 3-gram(0.932)보다 0.011 높은 차이가 권 단위 변동을 넘는지 보고해야 한다.

### 4.4 (d) 권 단위로 평가하고, 분할(fold) 변동을 보고하고, 판정 기준을 사전에 정하라

| 근거 | 판정 | 설명 |
|---|---|---|
| Piper 2020 [V] | 일치 | 일반화 문제를 정면으로 다룬다. 권 단위 평가와 분할 변동 보고는 개별 관찰에서 일반 주장으로 넘어가는 문제에 대한 실무적 답이다. |
| Da 2019 [V-서지] | 일치 | 재현성과 강건성 비판에 대응한다. 사전 등록한 판정 규칙과 시드 부호 일치 같은 장치는 이 비판에 대한 방어로 제시할 수 있다. |
| Chang et al. 2023 [V] | 일치·확장 | 하위 과제 성능이 책마다 다르고(인기도·기억), 이는 권 단위로 보고해야 할 이유가 된다. |
| 서브컬처+ML 문헌 일반 | 확장 | 검토한 팬픽션·웹소설 연구 가운데 **작품 단위 분할 변동이나 사전 등록을 보고한 사례는 확인하지 못했다**(Columbia 펄프 연구는 사전 설계 단계). 본 연구가 방법론상 앞서는 부분이다. |

**증거가 약한 부분**: 분할에 따라 BPC가 약 0.2 움직이는데, 절대 수치(5.157→3.390 등)를 보고할 때 단일 테스트 분할(63권)을 기준으로 하면 이 변동 안에서 해석해야 한다. 판정 규칙을 중간에 고쳤으므로(0.02 BPC에서 시드 SD, 부트스트랩, 부호 일치로) 그 시점과 이유를 명시해야 사전 등록이라는 주장이 유지된다.

### 4.5 추가 질문: "대중적·정형적 장르" 텍스트는 LM에게 다르게 행동하는가?

선행연구가 말하는 것
1. **더 예측 가능하다(모델링이 쉽다)**: 베스트셀러는 perplexity가 낮고 정전은 높다(Bizzoni et al. 2024; Wu et al. 2024) [V]. 단, 현대 영어 소설, GPT-2 규모, 범주가 "장르 대 문학"과 정확히 일치하지 않는다는 조건이 붙는다.
2. **더 많이 기억되는가?** 대중성 자체보다 **웹 유통 빈도와 정전화**가 기억을 정한다(Chang et al. 2023; D'Souza & Mimno 2023) [V]. SF·판타지와 베스트셀러가 많이 기억된 것은 웹에 많이 돌기 때문이다.
3. **정형성은 생성 쪽에서도 생긴다**: LLM은 웹서사 생성에서 스스로 획일화된다(Ma et al. 2026) [V]. 따라서 생성물이 정형적이라는 사실이 원래 장르를 잘 학습했다는 뜻은 아니다.
4. **역사적 대중 인쇄물의 예측 가능성**은 아직 검증되지 않았다(Columbia 펄프 연구는 설계 단계) [V-서지].

본 연구 결과와 대조
- 1920년대 대중소설에서 이득이 가장 작고 고전 가정·영웅소설에서 가장 컸다. 그러나 이 차이는 옛한글 비율로 설명되었으므로(ρ=0.82), **장르의 정형성에 따른 차이라는 증거는 아직 없다**. 정형성(텍스트 재사용, 상투구 반복)은 측정하지 않았다.
- 기억 흔적이 없다는 결과는 "웹 유통이 적은 자료는 덜 기억된다"는 선행연구 예측과 맞는다. 다만 **고소설 재간본(웹에 현대역과 원문이 흔한 유명 작품)**은 기저 모델이 이미 내용을 알고 있을 수 있다. 그러면 기저 BPC와 추출 성능이 유형별로 다르게 오염되었을 수 있다. 접두 검사는 표기가 다른(옛한글 PUA) 원문의 축자 재현만 보므로, 내용을 아는지(인물명, 줄거리)는 확인하지 못한다.
- 따라서 "대중 장르라서 모델링이 쉬웠다"거나 "정형적이라 생성이 쉬웠다"는 주장은 현재 근거로 할 수 없다. §5의 연구 3과 5로 검증할 수 있다.

---

## 5. 권고

### 5.1 연구목적 재진술(안)

> 본 연구는 1910–30년대 저가 대중소설(딱지본) 303권을 대상으로, 소형 언어모델을 이 시기 대중 인쇄물의 언어(옛한글 표기 포함)에 적응시키는 일이 **어느 정도 가능한지에 대한 초기 평가**(Underwood et al. 2025의 "initial assessment of difficulty")를 수행한다. 목적은 (1) 적응의 효과와 그 효과가 무엇에 따라 달라지는지(데이터 양, 표기, 작품 유형)를 언어모델링 지표로 측정하고, (2) 판독 점검, 표기 선택, 인물·관계 추출, 생성이라는 DH 작업 몇 가지에서 **어떤 작업에 쓸 수 있는 정도인지**를 대리 과제로 가늠하는 데 있다. 해석적·문학사적 주장은 목적에 넣지 않는다.

이 진술은 Milli & Bamman(자료의 활용 가능성 제시)과 Short(업무 보조)의 목적 설정을 따르고, Da, Bode, Piper가 지적한 과잉 일반화를 피한다. 정전 밖 대중 아카이브를 계산 대상으로 만든다는 의의(Moretti 2000; Algee-Hewitt et al. 2016)를 배경 문단에 둘 수 있다.

### 5.2 시사점 재진술(안)

- (a) → "**언어모델링 지표에서는** 같은 장르의 데이터 양이 모델 규모나 학습 기법보다 큰 변수였다. 같은 시기라도 다른 장르의 텍스트는 대체재가 되지 못했다(Röttger & Pierrehumbert 2021과 같은 방향). 하위 과제에서도 그런지는 미확인이다."
- (b) → "이득은 옛한글 비율에 비례했다. 이는 장르의 속성이 아니라 **문자 체계의 문제**이며, 역사 문자를 다루는 적응에서는 어휘 처리를 설계 변수로 다뤄야 한다."
- (c) → "인공 오류와 교사 LLM 기준으로 볼 때, 소형 모델은 판독 점검의 후보 생성에는 쓸 만하지만 개방형 독해와 추출은 교사 수준에 미치지 못했다. **인간 정답에 대한 검증은 후속 과제다.**"
- (d) → 방법론적 기여로 유지한다. 단, 판정 규칙을 바꾼 이력을 명시하고, 절대 수치는 분할 간 범위와 함께 보고한다.
- 추가 → "대중·정형 장르라서 모델링이 쉽다는 가설은 현재 자료로 검증되지 않았다."

### 5.3 가치가 큰 후속 연구 (5개)

1. **실제 판독 오류에 대한 전문가 평가**(Underwood et al. 2025의 인간 판정과 κ 보고, Chakrabarty et al. 2024의 전문가 기준): 원문 이미지와 대조해 실제 전사 오류를 표본으로 뽑고, 모델 신호와 3-gram 신호를 전문가 2–3명이 판정한다. 평가자 간 일치도를 함께 보고한다. 인공 오류라는 약점을 직접 해소한다.
2. **소규모 인간 정답으로 인물·관계 추출 평가**(Milli & Bamman 2016의 BookNLP 인물 분석, LitBank 계열 주석): 10–20권에 인물명과 관계를 사람이 주석하고, 교사 LLM과 소형 모델을 모두 인간 기준으로 다시 잰다. 교사끼리의 일치도(0.48)가 상한이라는 가정도 함께 검증한다.
3. **정형성과 예측 가능성 검증**(Wu et al. 2024; Bizzoni et al. 2024; Columbia 펄프 연구의 대조군 설계): 유형별로 텍스트 재사용과 상투구 빈도를 재고, 옛한글 비율을 통제한 뒤 권별 BPC와의 관계를 권 단위 부트스트랩으로 검정한다. "대중 장르가 더 예측 가능한가"라는 질문을 한국 역사 자료로 처음 검증하는 연구가 된다.
4. **장르 대 시대 데이터 혼합의 학습 곡선**(Gururangan et al. 2020; Röttger & Pierrehumbert 2021; Muennighoff et al. 2023): 딱지본을 25/50/100%로 늘리면서 같은 시기 다른 장르(신문·잡지)와 같은 장르 인접 자료(연재 신소설 등)를 섞는다. BPC와 하위 과제를 함께 측정해 (a)를 하위 과제까지 넓힌다.
5. **기저 모델의 사전 지식과 오염 감사**(Chang et al. 2023의 name cloze; D'Souza & Mimno 2023): 고소설 재간본과 신작 신소설에 대해 현대 표기로 인물명 빈칸 채우기를 실시해, 기저 Kanana가 작품 내용을 이미 아는지 유형별로 측정한다. 아는 작품과 모르는 작품의 BPC 이득과 추출 성능을 비교해 결과 해석의 오염 여부를 점검한다.

---

## 6. 서지 목록

### [V] 서지와 해당 주장 확인
- Bamman, D., & Burns, P. J. (2020). Latin BERT: A Contextual Language Model for Classical Philology. arXiv:2009.10053.
- Bamman, D., Chang, K. K., Lucy, L., & Zhou, N. (2024). On Classification with Large Language Models in Cultural Analytics. CHR 2024, 494–527. arXiv:2410.12029.
- Bizzoni, Y., Feldkamp, P., Lassen, I. M., Jacobsen, M., Thomsen, M. R., & Nielbo, K. (2024). Good Books are Complex Matters: Gauging Complexity Profiles Across Diverse Categories of Perceived Literary Quality. arXiv:2404.04022. (프리프린트, 발표처 미확인)
- Chakrabarty, T., Laban, P., Agarwal, D., Muresan, S., & Wu, C.-S. (2024). Art or Artifice? Large Language Models and the False Promise of Creativity. CHI 2024. arXiv:2309.14556.
- Chang, K. K., Cramer, M., Soni, S., & Bamman, D. (2023). Speak, Memory: An Archaeology of Books Known to ChatGPT/GPT-4. EMNLP 2023, 7312–7327. doi:10.18653/v1/2023.emnlp-main.453.
- D'Souza, L., & Mimno, D. (2023). The Chatbot and the Canon: Poetry Memorization in LLMs. CHR 2023, CEUR-WS Vol. 3558. https://ceur-ws.org/Vol-3558/paper5712.pdf
- Fan, A., Lewis, M., & Dauphin, Y. (2018). Hierarchical Neural Story Generation. ACL 2018, 889–898. doi:10.18653/v1/P18-1082.
- Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). Don't Stop Pretraining: Adapt Language Models to Domains and Tasks. ACL 2020, 8342–8360.
- Johnson, N., Bertsch, A., Deal, M.-E., & Strubell, E. (2025). FicSim: A Dataset for Multi-Faceted Semantic Similarity in Long-Form Fiction. Findings of EMNLP 2025. arXiv:2510.20926.
- Lin, L., Zheng, J., & Wang, H. (2026). WebNovelBench: Placing LLM Novelists on the Web Novel Distribution. Findings of EACL 2026. arXiv:2505.14818.
- Lucy, L., & Bamman, D. (2021). Gender and Representation Bias in GPT-3 Generated Stories. Workshop on Narrative Understanding, 48–55. doi:10.18653/v1/2021.nuse-1.5.
- Ma, Y., et al. (2026). Creative Convergence or Imitation? Genre-Specific Homogeneity in LLM-Generated Chinese Literature. arXiv:2603.14430. (프리프린트)
- Manjavacas, E., & Fonteyn, L. (2021). MacBERTh: Development and Evaluation of a Historically Pre-trained Language Model for English (1450–1950). NLP4DH 2021, 23–36.
- Manjavacas, E., & Fonteyn, L. (2022). Adapting vs. Pre-training Language Models for Historical Languages. Journal of Data Mining & Digital Humanities. doi:10.46298/jdmdh.9152.
- Migal, A., Seredina, D., Telnina, L., Nazarov, N., Kolmogorova, A., & Mikhaylovskiy, N. (2024). Overview of Long Story Generation Challenge (LSGC) at INLG 2024. INLG 2024 Generation Challenges. https://aclanthology.org/2024.inlg-genchal.4
- Milli, S., & Bamman, D. (2016). Beyond Canonical Texts: A Computational Analysis of Fanfiction. EMNLP 2016, 2048–2053. doi:10.18653/v1/D16-1218.
- Muennighoff, N., Rush, A. M., Barak, B., et al. (2023). Scaling Data-Constrained Language Models. NeurIPS 2023. arXiv:2305.16264.
- Pianzola, F., Rebora, S., & Lauer, G. (2020). Wattpad as a resource for literary studies: Quantitative and qualitative examples of the importance of digital social reading and readers' comments in the margins. PLOS ONE 15(1): e0226708. doi:10.1371/journal.pone.0226708.
- Piper, A. (2020). Can We Be Wrong? The Problem of Textual Evidence in a Time of Data. Cambridge Elements in Digital Literary Studies. doi:10.1017/9781108922036.
- Röttger, P., & Pierrehumbert, J. (2021). Temporal Adaptation of BERT and Performance on Downstream Document Classification: Insights from Social Media. Findings of EMNLP 2021, 2400–2412. doi:10.18653/v1/2021.findings-emnlp.206.
- Schweter, S., März, L., Schmid, K., & Çano, E. (2022). hmBERT: Historical Multilingual Language Models for Named Entity Recognition. CLEF 2022 Working Notes, CEUR-WS, 1109–1129. arXiv:2205.15575.
- Short, M. (2019). Text Mining and Subject Analysis for Fiction; or, Using Machine Learning and Information Extraction to Assign Subject Headings to Dime Novels. Cataloging & Classification Quarterly 57(5), 315–336. doi:10.1080/01639374.2019.1653413.
- Underwood, T., Nelson, L. K., & Wilkens, M. (2025). Can Language Models Represent the Past without Anachronism? arXiv:2505.00030. (프리프린트)
- Wang, L., et al. (2023). Findings of the WMT 2023 Shared Task on Discourse-Level Literary Translation: A Fresh Orb in the Cosmos of LLMs. WMT 2023, 55–67. doi:10.18653/v1/2023.wmt-1.3.
- Warstadt, A., et al. (2023). Findings of the BabyLM Challenge: Sample-Efficient Pretraining on Developmentally Plausible Corpora. CoNLL BabyLM, 1–34. doi:10.18653/v1/2023.conll-babylm.1.
- Wu, Y., Bizzoni, Y., Moreira, P., & Nielbo, K. (2024). Perplexing Canon: A study on GPT-based perplexity of canonical and non-canonical literary works. LaTeCH-CLfL 2024, 172–184. doi:10.18653/v1/2024.latechclfl-1.16.
- Yu, Z., & Pianzola, F. (2024). Across the Pages: A Comparative Study of Reader Response to Web Novels in Chinese and English on Qidian and WebNovel. CHR 2024, CEUR-WS Vol. 3834.
- Zhang, E., et al. (2025). DITING: A Multi-Agent Evaluation Framework for Benchmarking Web Novel Translation. arXiv:2510.09116. (프리프린트)

### [V-서지] 서지만 확인(내용은 초록이나 2차 자료 수준)
- Aizawa, K., et al. (2020). Building a Manga Dataset "Manga109" With Annotations for Multimedia Applications. IEEE MultiMedia 27(2), 8–18.
- Algee-Hewitt, M., Allison, S., Gemma, M., Heuser, R., Moretti, F., & Walser, H. (2016). Canon/Archive: Large-scale Dynamics in the Literary Field. Stanford Literary Lab Pamphlet 11.
- Bode, K. (2020). Why You Can't Model Away Bias. Modern Language Quarterly 81(1), 95–124. doi:10.1215/00267929-7933102.
- Columbia University Narrative Intelligence Lab. Fast Fiction Papers (프로젝트 페이지, 연구설계 단계). https://nil.columbia.edu/projects/fast-fiction/
- Da, N. Z. (2019). The Computational Case against Computational Literary Studies. Critical Inquiry 45(3), 601–639. doi:10.1086/702594.
- Han, X., et al. (2025). Pastiche Novel Generation Creating: Fan Fiction You Love in Your Favorite Author's Style. arXiv:2502.15616.
- Johnson, N. (2025). Computing the Formal and Institutional Boundaries of Contemporary Genre and Literary Fiction. arXiv:2511.10546.
- Li, Y., Aizawa, K., & Matsui, Y. (2024). Manga109Dialog: A Large-scale Dialogue Dataset for Comics Speaker Detection. IEEE ICME 2024. arXiv:2306.17469.
- Moretti, F. (2000). The Slaughterhouse of Literature. MLQ 61(1), 207–227.
- National Library of Scotland. Chapbooks printed in Scotland (dataset). doi:10.34812/vb2s-9g58.
- Underwood, T. (2016). The Life Cycles of Genres. Journal of Cultural Analytics (May 2016).
- Underwood, T. (2019). Distant Horizons: Digital Evidence and Literary Change. University of Chicago Press.
- COLING 2025 중국 웹소설 개체명 코퍼스, aclanthology 2025.coling-main.259 (저자명과 정확한 제목은 미확인).

---

## 7. 확인하지 못했거나 인용을 보류한 항목

- **한국 웹소설 LM·데이터셋 동료심사 논문**: 영어 검색에서 찾지 못했다. 국내 문헌 검색이 별도로 필요하다.
- **일본 「小説家になろう」 관련 논문**(Suslov의 "Let LLMs Become Writers…", "Human vs AI Authorship in Fan Fiction…"): Hugging Face 모델 카드에서 제목만 보았고 내용과 발표처는 미확인이다. Syosetu711K는 논문이 없는 데이터셋 카드이고 무단 수집 논란이 있다.
- **페니 드레드풀·펄프를 LM으로 분석한 완료 논문**: 찾지 못했다(Columbia 연구는 설계 단계).
- **Digital Scholarship in the Humanities의 Qidian 코퍼스 논문**(2026, CityU): 접근이 거부되어(403) 서지를 확인하지 못했다.
- **Underwood 2016 "Life Cycles of Genres"의 구체적 결과**(어떤 장르가 얼마나 오래 안정적인지): 원문에 접근하지 못해 내용 주장은 넣지 않았다.
- **FicSim 본문의 "AO3가 2022년 Common Crawl 수집을 차단했다"는 서술**: 검색 스니펫에서만 보았고 초록에는 없어서 본문에 넣지 않았다.
- **Critical Inquiry 2019 온라인 포럼의 참여자 목록과 각 반론의 내용**: 확인하지 못했다.
- **요청받았으나 이번 범위 축소로 검증하지 않은 항목**: GysBERT, Riemenschneider & Frank 2023, Singh et al. 2021, SikuBERT/GuwenBERT, 일본 구즈시지(kuzushiji) LM, Agarwal & Nenkova 2022, MonadGPT. 필요하면 별도로 검증해야 한다.
- **Bizzoni et al. 2024의 동료심사 발표처**: arXiv 외에는 찾지 못했다.
