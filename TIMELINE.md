# 연구 과정의 타임라인과 시계열 분석

자동 생성 01-03 04:17 (10분마다). 자료: 연구자의 요청 기록, 작업 상태 파일, 실행 기록, 모델 서버 기록, 손으로 적은 사건([data/timeline/notes.json](data/timeline/notes.json)).

## 요약

- 유형·관계 연구를 시작한 12-18 17:03부터 371.2시간 가운데 계산이 돈 시간은 84.1시간(23%)이다.
- 한 시간 넘게 아무 계산도 돌지 않은 구간이 3번 있었다. 12-20 02:19~12-20 14:56 12.6시간(모든 단계가 끝나고 다음 연구 지시를 기다림). 12-20 15:03~12-21 11:37 20.6시간(세션이 끊겨 다음 단계가 뜨지 못함). 12-21 21:24~12-21 22:27 1.0시간(원인 기록 없음).
- 실패와 문제는 48건 기록되었다.
- Gemma가 같은 종류의 질문 한 건에 쓴 시간(중앙값, 초). 15:17 전에는 모델 일부를 주메모리에 두었고, 뒤에는 GPU에 모두 올렸다: base 132.3→138.9 (0.95배); motif 178.5→142.7 (1.25배); harm 107.6→136.1 (0.79배); love 74.2→132.3 (0.56배); topic 77.0→135.2 (0.57배).

## 예상과 실제 (분)

| 단계 | 첫 예상 | 실제 | 배 |
|---|---|---|---|
| 4. 신경망 학습 (분류와 대조학습) | 115 | 108 | 0.9 |
| 5. 유형별 질문 (Qwen3.8-27B) | 180 | 267 | 1.5 |
| 6. 유형별 질문 (Gemma-4-31B) | 200 | 1098 | 5.5 |
| 7. 근거 재판정 (Gemma-4-31B) | 35 | 10 | 0.3 |
| 8. 근거 재판정 (Qwen3.8-27B) | 35 | 9 | 0.3 |
| 9. 인물 관계 추출 (Gemma-4-31B) | 210 | 293 | 1.4 |
| 10. 인물 관계 추출 (Qwen3.8-27B) | 210 | 191 | 0.9 |

## 단계

| 단계 | 시작 | 끝 | 시간 | 상태 |
|---|---|---|---|---|
| 1. 외부 데이터 연결 | 12-16 22:18 | 12-16 22:27 | 0.15 | done |
| 3-1. GPU 추가 학습 (seed 1) | 12-16 22:30 | 12-17 00:42 | 2.2 | done |
| 2. API 추가 분석 (누적 사용액, 상한 500) | 12-16 22:30 | 12-16 22:35 | 0.08 | done |
| 4. 분석·논문 보완 | 12-16 22:37 | 12-17 12:50 | 14.22 | done |
| 5. 남은 크레딧 분석 (잔액 10.90달러) | 12-16 22:49 | 12-16 22:50 | 0.01 | done |
| 3-2. GPU 추가 학습 (seed 2) | 12-17 00:42 | 12-17 02:53 | 2.19 | done |
| 3-3. GPU 추가 학습 (seed 3) | 12-17 02:54 | 12-17 05:06 | 2.21 | done |
| 0. 모델 4종 내려받기 | 12-17 12:44 | 12-17 14:09 | 1.41 | done |
| 2. EXAONE-4.5-33B 채점·대조 | 12-17 15:21 | 12-17 16:46 | 1.42 | done |
| 4. Qwen3.8-27B 채점·대조 | 12-17 16:12 | 12-17 18:07 | 1.92 | done |
| 1. Ministral-3-14B 채점·대조 | 12-17 16:43 | 12-17 16:46 | 0.06 | done |
| 3. Gemma-4-31B 채점·대조 | 12-17 16:49 | 12-17 18:07 | 1.32 | done |
| 1. 문장 임베딩 (KURE-v1) | 12-18 16:35 | 12-18 16:53 | 0.3 | done |
| 4. 신경망 학습 (분류와 대조학습) | 12-18 17:03 | 12-18 18:51 | 1.81 | done |
| 2. 분류 학습과 교차검증 | 12-18 17:05 | 12-18 17:17 | 0.2 | done |
| 3. 군집, 화제, 관계망, 서사 곡선 | 12-18 17:19 | 12-18 17:20 | 0.01 | done |
| 5. 유형별 질문 (Qwen3.8-27B) | 12-18 18:54 | 12-18 23:22 | 4.46 | done |
| 6. 유형별 질문 (Gemma-4-31B) | 12-18 23:25 | 12-19 17:42 | 18.3 | done |
| 1. 경계: 시기·발행처 통제, 지우기, 길이, 섞임 | 12-19 15:51 | 12-20 00:01 | 8.17 | done |
| 7. 근거 재판정 (Gemma-4-31B) | 12-19 17:43 | 12-19 17:52 | 0.16 | done |
| 8. 근거 재판정 (Qwen3.8-27B) | 12-19 17:54 | 12-19 18:02 | 0.15 | done |
| 9. 인물 관계 추출 (Gemma-4-31B) | 12-19 18:04 | 12-19 22:57 | 4.88 | done |
| 10. 인물 관계 추출 (Qwen3.8-27B) | 12-19 22:59 | 12-20 02:09 | 3.18 | done |
| 2. 본문 재사용: 찾기, 관계, 방향, 이본 나무 | 12-20 14:56 | 12-20 15:03 | 0.12 | done |
| 1. 장르·시기·작품마다 따로 배우기 | 12-21 11:37 | 12-21 21:20 | 9.71 | done |
| 4. 교감과 계보 (실질 이문·표기 이문) | 12-21 12:39 | 12-21 12:39 | 0.0 | done |
| 3. 고쳐 쓴 글 찾기 (의미 벡터) | 12-21 21:20 | 12-21 21:24 | 0.06 | done |
| 2. 서술 방식과 사회 (Qwen3.8-27B) | 12-21 22:27 | 12-22 14:58 | 16.53 | done |
| 3. 서술 방식과 사회 (Gemma-4-31B) | 12-22 00:32 | 12-23 07:28 | 30.92 | done |
| 4. 언어모델 방식 비교 | 12-23 07:28 | 12-23 15:24 | 7.92 | done |

## 시간순 기록

| 시각 | 구분 | 내용 |
|---|---|---|
| 12-15 21:00 | 단계 | 추리소설 딱지본 연구: 문자 언어모델 학습과 장르 적응 실험 |
| 12-15 21:51 | 요청 | 계속 학습 진행, 모든 학습이 끝나면 결과 리포트 |
| 12-15 21:53 | 요청 | 학습 끝나면 민감도 실험까지 하고 결과 리포트 작성, 모든 학습/분석 멈춤없이 진행, 벤치마킹까지 실시, 테스트 검증 포함 |
| 12-15 21:59 | 요청 | 진행 상황 알려줘, 계속 학습, 실험진행 |
| 12-15 22:00 | 요청 | 진행 상황 알려줘, % 시각화 |
| 12-15 22:01 | 요청 | 진행상황 실시간 표시 |
| 12-15 22:02 | 요청 | 프로그램 종료하여도, 서버에서 계속 수행하도록 진행, 다음날 연결되면 확인할 수 있도록, 남은 시간 표시 |
| 12-15 22:16 | 요청 | 학습 현황 외부 타 기기(모바일, 다른 사람 등)에서도 모니터링할 수 있도록, 브라우저에서 실행가능하도록 표시 |
| 12-15 22:20 | 요청 | 다른 방법으로 외부에서 모니터링 |
| 12-15 22:23 | 요청 | 다른 세션에서 진행되는 작업들도 모니터링 가능하게 |
| 12-15 22:26 | 요청 | 버튼으로 구분하여 각 세션별 모니터링, 다른 세션도 동일하게 단계별 진행상황 표시 |
| 12-16 19:00 | 단계 | OpenAI API로 채점·대조 (크레딧 소진까지) |
| 12-16 19:02 | 요청 | 키 저장했어, 시험 실행 후 본 실행까지 진행 |
| 12-16 19:32 | 요청 | 진행 상황 알려줘, 연구 방법에 따른 계산 과정 표시 |
| 12-16 19:35 | 요청 | 디지털인문학 연구적 의의 |
| 12-16 19:38 | 요청 | 2~3 고려하여 논문으로 발전, 검증보다는 가능성 검토, 공개된 자료라 4번은 해결 |
| 12-16 22:18 | 시작 | 1. 외부 데이터 연결 |
| 12-16 22:27 | 완료 | 1. 외부 데이터 연결 |
| 12-16 22:30 | 시작 | 3-1. GPU 추가 학습 (seed 1) |
| 12-16 22:30 | 시작 | 2. API 추가 분석 (누적 사용액, 상한 500) |
| 12-16 22:35 | 완료 | 2. API 추가 분석 (누적 사용액, 상한 500) |
| 12-16 22:37 | 시작 | 4. 분석·논문 보완 |
| 12-16 22:39 | 요청 | 나머지 크레딧 소진하여 분석 |
| 12-16 22:49 | 시작 | 5. 남은 크레딧 분석 (잔액 10.90달러) |
| 12-16 22:50 | 완료 | 5. 남은 크레딧 분석 (잔액 10.90달러) |
| 12-17 00:42 | 완료 | 3-1. GPU 추가 학습 (seed 1) |
| 12-17 00:42 | 시작 | 3-2. GPU 추가 학습 (seed 2) |
| 12-17 02:53 | 완료 | 3-2. GPU 추가 학습 (seed 2) |
| 12-17 02:54 | 시작 | 3-3. GPU 추가 학습 (seed 3) |
| 12-17 05:06 | 완료 | 3-3. GPU 추가 학습 (seed 3) |
| 12-17 12:44 | 시작 | 0. 모델 4종 내려받기 |
| 12-17 12:48 | 요청 | 현재까지 구글드라이브에 올라온 내용들도 모두 추가 학습, 데이터가 계속 올라오니 매일 업데이트하여 자동 추가 학습, 주기 설정 |
| 12-17 12:50 | 완료 | 4. 분석·논문 보완 |
| 12-17 14:09 | 완료 | 0. 모델 4종 내려받기 |
| 12-17 14:29 | 요청 | 웹 지시 창 암호 설정 |
| 12-17 15:00 | 단계 | 공개 모델 4종으로 다시 채점 (Ministral, EXAONE, Gemma, Qwen) |
| 12-17 15:21 | 시작 | 2. EXAONE-4.5-33B 채점·대조 |
| 12-17 16:12 | 시작 | 4. Qwen3.8-27B 채점·대조 |
| 12-17 16:43 | 시작 | 1. Ministral-3-14B 채점·대조 |
| 12-17 16:46 | 완료 | 1. Ministral-3-14B 채점·대조 |
| 12-17 16:46 | 완료 | 2. EXAONE-4.5-33B 채점·대조 |
| 12-17 16:49 | 시작 | 3. Gemma-4-31B 채점·대조 |
| 12-17 18:07 | 완료 | 3. Gemma-4-31B 채점·대조 |
| 12-17 18:07 | 완료 | 4. Qwen3.8-27B 채점·대조 |
| 12-17 20:12 | 요청 | 중단된 연구들 계속 진행 |
| 12-17 20:21 | 요청 | 모니터링 페이지 출력 |
| 12-17 20:32 | 요청 | 임시 새 주소로 |
| 12-17 22:00 | 결정 | OpenAI API 사용 중지 (연구자 지시). 이후 공개 모델만 씀 |
| 12-17 22:29 | 요청 | 삭제하지는 말고 사용만 중지, 결과는 논문 형태로 출력, 검토 필요 - 첨부로 모델별 비교 결과 상세, raw data 표시 |
| 12-17 22:54 | 요청 | 나머지 10건도 본문 확인하여 논문에 반영, 각 전문용어들 설명은 주석처리, 인용구도 주석 |
| 12-17 23:44 | 요청 | 6.3절에 첫 채점과 재채점 값 구분 반영 |
| 12-18 15:30 | 문제 | 공개 모델에게 고를 답을 질문에 적지 않은 설계 실수 발견. 405건에서 멈추고 고쳐 다시 실행 |
| 12-18 15:45 | 요청 | 추리소설 외에 다른 딱지본 소설들도 분석 검토, 연구방법론 제시, 각 장르나 특성에 맞는 연구방법으로 |
| 12-18 16:35 | 시작 | 1. 문장 임베딩 (KURE-v1) |
| 12-18 16:53 | 완료 | 1. 문장 임베딩 (KURE-v1) |
| 12-18 17:03 | 단계 | 유형·관계 학습 시작 (임베딩, 분류, 군집, 신경망, 유형별 질문, 인물 관계) |
| 12-18 17:03 | 시작 | 4. 신경망 학습 (분류와 대조학습) |
| 12-18 17:05 | 시작 | 2. 분류 학습과 교차검증 |
| 12-18 17:08 | 실패 | FAILED scripts/dh_learn.py (try 1) |
| 12-18 17:08 | 문제 | 분류 학습이 스레드 과다로 실패 → 스레드 1개로 고쳐 재실행 |
| 12-18 17:17 | 완료 | done scripts/dh_learn.py |
| 12-18 17:17 | 완료 | done scripts/dh_map.py |
| 12-18 17:17 | 완료 | 2. 분류 학습과 교차검증 |
| 12-18 17:19 | 시작 | 3. 군집, 화제, 관계망, 서사 곡선 |
| 12-18 17:20 | 완료 | 3. 군집, 화제, 관계망, 서사 곡선 |
| 12-18 17:37 | 요청 | 진행 상황 알려줘, 남은 시간 표시, 종료되면 결과 시각화 |
| 12-18 18:51 | 완료 | done scripts/dh_neural.py |
| 12-18 18:51 | 완료 | 4. 신경망 학습 (분류와 대조학습) |
| 12-18 18:52 | 실패 | FAILED scripts/genre_models.py all (try 1) |
| 12-18 18:52 | 문제 | 다른 세션 작업이 GPU 메모리를 더 써서 공개 모델 시작 실패(3회) → 남은 메모리에 맞추고 일부를 주메모리로 내려 재실행 |
| 12-18 18:53 | 실패 | FAILED scripts/genre_models.py all (try 2) |
| 12-18 18:53 | 실패 | FAILED scripts/genre_models.py all (try 3) |
| 12-18 18:54 | 재시작 | restarted the reading stages: less free GPU memory than before |
| 12-18 18:54 | 시작 | 5. 유형별 질문 (Qwen3.8-27B) |
| 12-18 23:22 | 완료 | 5. 유형별 질문 (Qwen3.8-27B) |
| 12-18 23:25 | 시작 | 6. 유형별 질문 (Gemma-4-31B) |
| 12-19 15:17 | 실패 | FAILED scripts/genre_models.py all (try 1) |
| 12-19 15:17 | 재시작 | restarted Gemma fully on the GPU (other session's job ended) |
| 12-19 15:17 | 고침 | Gemma가 다섯 배 느림을 확인. 다른 작업이 끝나 모델을 GPU에 모두 올려 재시작 |
| 12-19 15:17 | 요청 | 다음 연구 스탭 설명, 모두 종료되면 해야 할 분석 |
| 12-19 15:35 | 요청 | 각 연구로 알 수 있는 것들, 논문은 여러 개 나올 수 있음 |
| 12-19 15:48 | 요청 | 2 고대소설과 신소설의 경계 그 경계가 본문에도 있는가 계산 끝남, 사람 확인 필요 3 본문 재사용과 이본 책들이 무엇을 베끼고 잘라 냈는가 계산 끝남, 원문 대조 필요 위 두 가지 관련하여 필요한 추가 연구 진행, 사람 확인은 현 단계에서 없음, 기 |
| 12-19 15:49 | 설계 | 경계·재사용 연구 설계 고정 (EXPERIMENT_BOUNDARY_REUSE.md) |
| 12-19 15:51 | 문제 | 경계 연구 코드 오류로 첫 계산에서 멈춤. 세션이 끊겨 8시간 동안 모름 |
| 12-19 15:51 | 시작 | 1. 경계: 시기·발행처 통제, 지우기, 길이, 섞임 |
| 12-19 17:42 | 완료 | 6. 유형별 질문 (Gemma-4-31B) |
| 12-19 17:43 | 시작 | 7. 근거 재판정 (Gemma-4-31B) |
| 12-19 17:52 | 완료 | 7. 근거 재판정 (Gemma-4-31B) |
| 12-19 17:54 | 시작 | 8. 근거 재판정 (Qwen3.8-27B) |
| 12-19 18:02 | 완료 | 8. 근거 재판정 (Qwen3.8-27B) |
| 12-19 18:03 | 완료 | done scripts/genre_models.py all |
| 12-19 18:04 | 시작 | 9. 인물 관계 추출 (Gemma-4-31B) |
| 12-19 22:57 | 완료 | 9. 인물 관계 추출 (Gemma-4-31B) |
| 12-19 22:59 | 시작 | 10. 인물 관계 추출 (Qwen3.8-27B) |
| 12-19 23:40 | 요청 | 이번 완료되면 다음 연구 진행, 딱지본 ML 모델 관련한 추가 연구 수행 |
| 12-19 23:41 | 고침 | 경계 연구 코드 고쳐 재실행 |
| 12-20 00:01 | 발견 | 발행년 1년 안·같은 발행처 짝에서도 본문이 신소설을 93% 맞게 가림. 22책은 여섯 방법 모두 총서와 반대 |
| 12-20 00:01 | 완료 | 1. 경계: 시기·발행처 통제, 지우기, 길이, 섞임 |
| 12-20 02:09 | 완료 | done scripts/dh_people.py all |
| 12-20 02:09 | 완료 | all finished |
| 12-20 02:09 | 완료 | 10. 인물 관계 추출 (Qwen3.8-27B) |
| 12-20 14:54 | 요청 | 각 소설/장르/사회별 서사 분석 관련 연구 각각 기준점 잡아서 개별 학습 모델로 과거 선행연구를 현대 AI ML 연구방법으로 재해석도 가능 |
| 12-20 14:56 | 시작 | 2. 본문 재사용: 찾기, 관계, 방향, 이본 나무 |
| 12-20 14:59 | 설계 | 서사·언어모델 연구 설계 고정 (EXPERIMENT_NARRATIVE.md) |
| 12-20 15:03 | 발견 | 「수일롱」이 신소설 세 편의 글을 이어 붙인 책임을 찾음(39%). 베낀 방향 판정은 실제 책에서 65%로 믿을 수 없음 |
| 12-20 15:03 | 완료 | 2. 본문 재사용: 찾기, 관계, 방향, 이본 나무 |
| 12-20 15:23 | 문제 | 걸음 수 시험이 끝났으나 다음 단계를 띄우던 세션이 끊겨 20시간 동안 계산이 멈춤 |
| 12-21 11:36 | 요청 | 연구 진행 상황 확인, 문제점 보고 |
| 12-21 11:37 | 고침 | 모든 단계를 서버 실행 묶음으로 다시 띄움 |
| 12-21 11:37 | 시작 | 1. 장르·시기·작품마다 따로 배우기 |
| 12-21 12:07 | 요청 | 학습량이 많아도 진행, 시간 오래 걸려도 좋으니 계속 진행, 깊게 연구할 수 있는 분야로, 필요하다면 반복학습도 가능, 고전 연구방법론 참고 |
| 12-21 12:26 | 재시작 | queue started (pid 2478428) |
| 12-21 12:26 | 시작 | start (try 1): scripts/nv_models.py all |
| 12-21 12:26 | 고침 | 서버 작업 대기열 도입: 세션이 끊겨도 단계별로 이어짐 |
| 12-21 12:34 | 재시작 | queue started (pid 2480876) |
| 12-21 12:34 | 시작 | start (try 1): scripts/br_stemma.py |
| 12-21 12:34 | 완료 | done: scripts/br_stemma.py |
| 12-21 12:39 | 시작 | start (try 1): scripts/br_stemma.py  # accidentals with missing witnesses |
| 12-21 12:39 | 완료 | done: scripts/br_stemma.py  # accidentals with missing witnesses |
| 12-21 12:39 | 발견 | 춘향전 이본 6종의 계보: 「옥중화」-「신옥중가인」, 「증수」-「선한문」 가지가 재표집 300번에서 거의 매번 나옴 |
| 12-21 12:39 | 시작 | 4. 교감과 계보 (실질 이문·표기 이문) |
| 12-21 12:39 | 완료 | 4. 교감과 계보 (실질 이문·표기 이문) |
| 12-21 12:42 | 실패 | FAILED (try 1): scripts/nv_models.py all |
| 12-21 12:45 | 시작 | start (try 2): scripts/nv_models.py all |
| 12-21 12:45 | 설계 | 시드 3개와 학습 곡선으로 반복 학습을 늘림(연구자 요청) |
| 12-21 18:59 | 요청 | 중간 과정도 보고, 타임라인으로, 연구 과정 시계열 분석 |
| 12-21 19:15 | 요청 | 모니터링, 평가 방법 관련 연구도 추가, 별도 수행 |
| 12-21 19:24 | 설계 | 평가·모니터링 방법 연구 설계 고정 (EXPERIMENT_EVAL_MONITOR.md). GPU 사용 1분 기록 시작 |
| 12-21 19:39 | 시작 | start (try 1): OMP_NUM_THREADS=4 scripts/em_eval.py |
| 12-21 19:41 | 완료 | done: OMP_NUM_THREADS=4 scripts/em_eval.py |
| 12-21 19:41 | 시작 | start (try 1): OMP_NUM_THREADS=2 scripts/em_monitor.py |
| 12-21 19:41 | 완료 | done: OMP_NUM_THREADS=2 scripts/em_monitor.py |
| 12-21 19:41 | 시작 | start (try 1): OMP_NUM_THREADS=2 scripts/em_after_nv.py |
| 12-21 19:45 | 발견 | 지난 실행을 다시 돌려 보니 책 크기를 반영한 남은 시간 추정의 오차 중앙값이 5~27%로, 지금 방식(34~65%)보다 작음 |
| 12-21 19:50 | 발견 | 서사 모델 곡선의 앞 3만 자 평가가 전체 평가와 순위상관 0.991 — 계산을 줄인 지름길이 결론을 바꾸지 않음(중간 자료) |
| 12-21 21:20 | 완료 | done: scripts/nv_models.py all |
| 12-21 21:20 | 시작 | start (try 1): scripts/br_semantic.py |
| 12-21 21:20 | 완료 | 1. 장르·시기·작품마다 따로 배우기 |
| 12-21 21:20 | 시작 | 3. 고쳐 쓴 글 찾기 (의미 벡터) |
| 12-21 21:21 | 완료 | done: OMP_NUM_THREADS=2 scripts/em_after_nv.py |
| 12-21 21:21 | 시작 | start (try 1): OMP_NUM_THREADS=2 scripts/em_monitor.py  # again, with the finished nv_models run |
| 12-21 21:21 | 완료 | done: OMP_NUM_THREADS=2 scripts/em_monitor.py  # again, with the finished nv_models run |
| 12-21 21:24 | 완료 | done: scripts/br_semantic.py |
| 12-21 21:24 | 시작 | start (try 1): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:24 | 실패 | FAILED (try 1): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:24 | 완료 | 3. 고쳐 쓴 글 찾기 (의미 벡터) |
| 12-21 21:27 | 시작 | start (try 2): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:27 | 실패 | FAILED (try 2): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:33 | 시작 | start (try 3): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:33 | 실패 | FAILED (try 3): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:42 | 시작 | start (try 4): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:42 | 실패 | FAILED (try 4): scripts/nv_read.py pilot qwen 18749 |
| 12-21 21:54 | 시작 | start (try 1): scripts/nv_read.py all |
| 12-21 21:54 | 실패 | FAILED (try 1): scripts/nv_read.py all |
| 12-21 21:57 | 시작 | start (try 2): scripts/nv_read.py all |
| 12-21 21:57 | 실패 | FAILED (try 2): scripts/nv_read.py all |
| 12-21 22:03 | 시작 | start (try 3): scripts/nv_read.py all |
| 12-21 22:03 | 실패 | FAILED (try 3): scripts/nv_read.py all |
| 12-21 22:12 | 시작 | start (try 4): scripts/nv_read.py all |
| 12-21 22:12 | 실패 | FAILED (try 4): scripts/nv_read.py all |
| 12-21 22:24 | 시작 | start (try 1): scripts/nv_read.py pilot qwen 18749 |
| 12-21 22:26 | 완료 | done: scripts/nv_read.py pilot qwen 18749 |
| 12-21 22:26 | 시작 | start (try 1): scripts/nv_read.py all |
| 12-21 22:27 | 시작 | 2. 서술 방식과 사회 (Qwen3.8-27B) |
| 12-21 22:37 | 요청 | 영상 여기서 다운가능하게 |
| 12-21 23:05 | 보고 | 서사 연구 1부 결과(RESULTS_NARRATIVE.md): 장르 이득 10/12 유형, 1920년대 +0.18비트, 작품 모델은 20걸음 뒤 과적합 |
| 12-21 23:13 | 요청 | 각 연구의 의의, 의미 분석 |
| 12-21 23:20 | 보고 | 경계·재사용 결과(RESULTS_BOUNDARY_REUSE.md): 경계는 같은 해·같은 발행처 짝에서도 93%, 재사용은 이본 관계 안 7.7% 대 밖 0.7% |
| 12-21 23:20 | 발견 | 의미 벡터로 찾은 새 재사용 후보 57짝 중 54짝은 책 끝 문안으로 보임 — 고쳐 쓴 재사용은 새로 드러나지 않음 |
| 12-21 23:20 | 요청 | 논문 형태로 출력, 연구별 의의 상세하게 |
| 12-21 23:37 | 요청 | 기존 연구 계속 수행 |
| 12-22 00:32 | 시작 | 3. 서술 방식과 사회 (Gemma-4-31B) |
| 12-22 00:33 | 실패 | FAILED (try 1): scripts/nv_read.py all |
| 12-22 00:36 | 시작 | start (try 2): scripts/nv_read.py all |
| 12-22 00:37 | 실패 | FAILED (try 2): scripts/nv_read.py all |
| 12-22 00:43 | 시작 | start (try 3): scripts/nv_read.py all |
| 12-22 00:45 | 실패 | FAILED (try 3): scripts/nv_read.py all |
| 12-22 00:54 | 시작 | start (try 4): scripts/nv_read.py all |
| 12-22 00:56 | 실패 | FAILED (try 4): scripts/nv_read.py all |
| 12-22 00:56 | 실패 | Gemma 판정 서버가 첫 요청에서 GPU 메모리 부족으로 멈춤(다른 세션 vLLM이 59GB로 늘어 계산 여유분이 없었음). Qwen 판정 454건은 끝남 |
| 12-22 01:08 | 시작 | start (try 1): scripts/ml_compare.py all |
| 12-22 01:08 | 실패 | FAILED (try 1): scripts/ml_compare.py all |
| 12-22 01:11 | 시작 | start (try 2): scripts/ml_compare.py all |
| 12-22 01:12 | 실패 | FAILED (try 2): scripts/ml_compare.py all |
| 12-22 01:18 | 시작 | start (try 3): scripts/ml_compare.py all |
| 12-22 01:18 | 실패 | FAILED (try 3): scripts/ml_compare.py all |
| 12-22 01:27 | 시작 | start (try 4): scripts/ml_compare.py all |
| 12-22 03:11 | 실패 | FAILED (try 4): scripts/ml_compare.py all |
| 12-22 03:11 | 실패 | 언어모델 방식 비교(ml_compare)가 Qwen3-0.6B 미세조정 중 메모리 부족으로 4번 모두 실패. 29건 중 4건 끝남 |
| 12-22 14:52 | 요청 | 진행상황 보고 |
| 12-22 14:58 | 시작 | start (try 1): scripts/nv_read.py all |
| 12-22 14:58 | 고침 | Gemma 시작 시 계산 여유분 1.2→4.5GB, ml_compare 손실을 4개씩 나눠 계산(묶음 16 유지). 두 단계를 대기열에 다시 올림 |
| 12-22 14:58 | 완료 | 2. 서술 방식과 사회 (Qwen3.8-27B) |
| 12-22 15:14 | 요청 | 계속 수행, 이슈 있을 때 결과 리포트 |
| 12-22 15:50 | 고침 | 2·3부 분석 스크립트(nv_claims.py)를 Gemma 답 전에 고정하고 대기열에 넣음(Gemma 판정 다음, ml_compare 앞) |
| 12-22 16:05 | 고침 | 모니터의 남은 시간을 '시작부터 평균'에서 '최근 60분 속도'로 바꿈(M1 결과 반영). Gemma 표시가 589시간에서 7.9시간으로 |
| 12-22 16:07 | 요청 | 다른 세션도 로컬에 전부 표시 |
| 12-22 16:21 | 요청 | 분석 코드와 연구방법론도 제시 |
| 12-22 17:20 | 보고 | 논문형 문서 '연구별 의의'에 부록 A(공통 절차 그림, 분할·통계·확인 방법)와 부록 B(연구별 스크립트 표, 재현 명령, 핵심 코드 발췌)를 넣고 PDF 20쪽으로 다시 냄 |
| 12-23 07:28 | 완료 | done: scripts/nv_read.py all |
| 12-23 07:28 | 시작 | start (try 1): scripts/nv_claims.py |
| 12-23 07:28 | 완료 | done: scripts/nv_claims.py |
| 12-23 07:28 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/ml_compare.py all |
| 12-23 07:28 | 완료 | Gemma 서사·사회 판정 끝(454문항). 주1~주7 분석이 이어서 돎(30초) |
| 12-23 07:28 | 완료 | 3. 서술 방식과 사회 (Gemma-4-31B) |
| 12-23 07:28 | 시작 | 4. 언어모델 방식 비교 |
| 12-23 15:24 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/ml_compare.py all |
| 12-23 15:24 | 완료 | 언어모델 방식 비교(ml_compare) 끝. Kanana-2.1B 미세조정이 가장 나음(BPC 3.66, 이야기 잇기 0.59) |
| 12-23 15:24 | 완료 | 4. 언어모델 방식 비교 |
| 12-23 15:32 | 요청 | 논문은 각 연구분야로 여러 편 진행, 각 편에 맞는 각기 다른 연구방법론 적용 |
| 12-23 16:30 | 보고 | 서사 2~4부 결과를 RESULTS_NARRATIVE에 씀. 주1·주3 지지, 주2·4·5·6·7 지지 안 됨 |
| 12-23 16:38 | 요청 | 캐릭터별 서사, 사회상 반영, 분석 |
| 12-23 17:01 | 요청 | Rust 검토 끝나면 결과 리포트, rust로 해 볼 만한 연구방법론 검토 |
| 12-23 18:00 | 분석 | 분야별 표준 방법(델타, 거리 나무, 네트워크 공동체, 일반화가능도, 크리펜도르프 알파)을 연구별로 돌려 대조(fm_methods, fm_measure) |
| 12-23 19:30 | 분석 | 인물별 서사와 사회(ch_people): 신소설에서 근대 직업 인물이 늘고 왕실·무장이 줄며, 여성 주인공은 혼인으로 오르고 경찰·재판이 구함 |
| 12-24 09:00 | 분석 | Rust 연구 R1~R3: GPU가 계산의 98%라 Rust 재작성 이득은 0.1~1.1%; 커널은 알고리즘 변경이 이득의 대부분; 제목어 가림이 PYTHONHASHSEED에 따라 27권 달라지는 문제 발견 |
| 12-24 10:30 | 분석 | Rust 연구 R4: B=10만 부트스트랩으로 결론 유지(고관 감소 1건 새로 유의), 삼국지 계통 0 정보자리는 대조 기준 탓, 다중 명세 4320개 모두 경계 F1 유지, 치우친 자료에서 부호뒤집기 검정 오류율 6~14% |
| 12-24 14:33 | 요청 | 연구 현황 보고 |
| 12-24 15:24 | 요청 | 기존 연구 계속 수행 |
| 12-24 16:24 | 요청 | 권한 요청없이 모두 승인 |
| 12-24 17:01 | 요청 | md 등 문서들 다운로드 가능하게, 여기서 열 수 없음, 가능하면 구글독스로 |
| 12-24 17:20 | 설계 | 별도 연구 ⑩ 시작: Rust를 컴파일러·해석 방법론으로(형 체계, 규칙 컴파일, 소유권 모형, 질의 인터프리터, 재현 빌드·웹어셈블리) — 세 갈래 병렬 |
| 12-24 17:21 | 요청 | rust 관련 연구 다층적으로 수행, rust를 컴파일러 및 해석방법론으로 활용할 수 있는 방법 검토, 모든 추가 연구는 별도로 진행, 논문도 여러 갈래로 진행 가능 |
| 12-24 17:23 | 요청 | gpu 활용 |
| 12-24 18:00 | 분석 | 별도 연구 ⑩ 끝(C1~C6 모두 기준 충족): Rust는 '도구'로 — 검사기·질의 엔진·재현 고정본·GPU 통계 커널. 기존 코드 문제 4건(관계 집합 불일치, 발행처 불명 누락, p 반올림 후 Holm, 인용 검사 맹점) 기록. 원고 ⑩~⑬ |
| 12-24 20:05 | 요청 | 계속 진행 |
| 12-24 20:12 | 분석 | ⑩ C1 후속: ②에서 버린 관계 196개·인용 427개를 넣어 재계산, 유형별 비율 최대 1.2%p 변화, 모두 원래 95% 구간 안 |
| 12-24 20:19 | 재시작 | queue started (pid 3080640) |
| 12-24 20:19 | 재시작 | queue started (pid 3080641) |
| 12-24 20:19 | 요청 | 유지하고 계속 진행 |
| 12-24 20:26 | 요청 | 연구 현황 보고 |
| 12-24 20:26 | 요청 | 딱지본 SLM 제작 |
| 12-24 20:38 | 요청 | 계속 진행 |
| 12-24 20:40 | 설계 | 별도 연구 ⑪ 딱지본 SLM 제작 시작: 방법 선정(옛 한글 표현·바탕 모델·적응 용량·시드)을 미리 정한 판정 규칙으로, 이어 제작과 판독 증류. 발견: 본문의 10.4%가 PUA 옛 한글이고 모든 토크나이저가 글자당 약 3토큰을 씀 |
| 12-24 20:41 | 요청 | 관계 판독도 진행, 계속 진행 |
| 12-24 20:49 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_tie_zeroshot.py |
| 12-24 22:11 | 요청 | 계속 진행, 패자 원인 분석 |
| 12-24 22:16 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_tie_zeroshot.py |
| 12-24 22:16 | 시작 | start (try 1): scripts/slm_tie_why.py |
| 12-24 22:16 | 완료 | done: scripts/slm_tie_why.py |
| 12-24 22:16 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A1-R1 |
| 12-24 23:26 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A1-R1 |
| 12-24 23:26 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A1-R2 |
| 12-24 23:55 | 요청 | 현황 보고, 스텝별 남은 시간 |
| 12-25 00:51 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A1-R2 |
| 12-25 00:51 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A1-R3 |
| 12-25 01:47 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A1-R3 |
| 12-25 01:47 | 시작 | start (try 1): scripts/slm_decide.py |
| 12-25 01:47 | 완료 | done: scripts/slm_decide.py |
| 12-25 01:47 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 01:52 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 01:52 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-kanana-base |
| 12-25 02:48 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-kanana-base |
| 12-25 02:48 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-midm |
| 12-25 03:49 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-midm |
| 12-25 03:49 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-qwen |
| 12-25 04:21 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-qwen |
| 12-25 04:21 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-kanana8b |
| 12-25 06:52 | 요청 | 진행상황 보고 |
| 12-25 06:54 | 요청 | 계속 진행 |
| 12-25 07:17 | 요청 | 연구 외부에서 제어할 수 있도록, 웹 페이지로 작성, 버튼/시스템 만들기, 암호는 [PIN]로 설정 |
| 12-25 07:20 | 판정 | ⑪ A1·A2 판정: 옛 한글은 새 토큰(R3)이 원 바이트보다 0.103비트 낫고, 바탕 모델은 Kanana-8B가 2.1B보다 0.167비트 나음(BPC 3.399) |
| 12-25 07:23 | 재시작 | queue started (pid 3160635) |
| 12-25 07:35 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A2-kanana8b |
| 12-25 07:35 | 시작 | start (try 1): bash scripts/queue_handover.sh data/queue.txt h1 |
| 12-25 07:35 | 시작 | handover: ending old manager 3080640, starting the new one |
| 12-25 07:35 | 재시작 | queue started (pid 3162256) |
| 12-25 07:35 | 시작 | start (try 1): scripts/slm_decide.py |
| 12-25 07:35 | 완료 | done: scripts/slm_decide.py |
| 12-25 07:35 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 07:46 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 07:46 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_context.py |
| 12-25 07:55 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_context.py |
| 12-25 07:55 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A3-r64 |
| 12-25 07:56 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A3-r64 |
| 12-25 07:56 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A3-r64emb |
| 12-25 07:57 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A3-r64emb |
| 12-25 07:57 | 시작 | start (try 1): scripts/slm_decide.py |
| 12-25 07:57 | 완료 | done: scripts/slm_decide.py |
| 12-25 07:57 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 07:57 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 07:57 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s2 |
| 12-25 10:27 | 요청 | 본 채팅 로그 구글드라이브에 연결 |
| 12-25 11:38 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s2 |
| 12-25 11:38 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s3 |
| 12-25 13:00 | 요청 | 연구 과정, 결과, 논문, 보고서 등 연구결과물들 구글드라이브에 별도 폴더 만들고, 문서 및 raw data 등으로 아카이빙 |
| 12-25 14:27 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s3 |
| 12-25 14:27 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top2-s2 |
| 12-25 15:22 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top2-s2 |
| 12-25 15:22 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top2-s3 |
| 12-25 15:38 | 요청 | pdf 제외, 계속 진행, slm학습에 중점 |
| 12-25 16:01 | 요청 | 연구 관련 내용은 계속 구글드라이브에 업데이트, 날짜별 폴더 또는 별도 구분하여 연구노트/분석자료 등 |
| 12-25 16:10 | 분석 | ⑪ 문맥 길이 시험: R3 이득 0.103비트의 약 절반은 같은 창에 본문이 더 드는 효과, 나머지는 표현 자체 |
| 12-25 16:12 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top2-s3 |
| 12-25 16:12 | 시작 | start (try 1): scripts/slm_decide.py |
| 12-25 16:12 | 완료 | done: scripts/slm_decide.py |
| 12-25 16:12 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 16:13 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-25 16:13 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py X-R3pua |
| 12-25 16:20 | 설계 | ⑪ 8B에서 메모리로 건너뛴 A3(r=64)를 Adam 상태를 CPU에 두어 다시 돌림; 임베딩 전체 학습은 8B에서 불가로 적고 2.1B에서 따로 잼; B단계(겹 2·3 × 시드 3) 대기열에 넣음 |
| 12-25 16:30 | 판정 | ⑪ A4 시드 판정: Kanana-8B(R3, r=16)가 시드 3개 평균 BPC 3.402(표준편차 0.013)로 2.1B 바탕(3.562)보다 0.160 낮음 [0.154, 0.166] — 방법 선정의 잠정 승자. A3 r=64 재실행 결과로 확정 |
| 12-25 16:40 | 설계 | ⑪ 연구 기록을 구글 드라이브에 날짜별로 남김: 연구노트 시트(계속 갱신), 날짜 폴더(연구노트·분석자료·문서) |
| 12-25 17:01 | 요청 | slm 완료되면 github에 푸시/커밋, 웹 페이지에서 실행할 수 있도록 |
| 12-25 17:10 | 설계 | ⑪ 제어 페이지에 'SLM 실행' 추가: 이야기 잇기·인물관계 판독·관계 종류. GPU 학습이 없을 때만 켜지고, 켜 있는 동안 GPU 대기열을 쉬게 함. 시험은 Qwen-0.6B로 함 |
| 12-25 17:13 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py X-R3pua |
| 12-25 17:13 | 시작 | start (try 1): scripts/slm_unskip.py A3-r64 |
| 12-25 17:13 | 완료 | done: scripts/slm_unskip.py A3-r64 |
| 12-25 17:13 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A3-r64 |
| 12-25 17:25 | 요청 | oj-o |
| 12-25 17:27 | 요청 | GitHub.com/oj-o 에 푸시 |
| 12-25 17:28 | 요청 | 로그인, 공개 저장소 |
| 12-25 18:56 | 요청 | 현재까지 상황 먼저 푸시, 과정은 로그로 |
| 12-25 19:00 | 설계 | 현재까지의 연구를 GitHub 공개 저장소(oj-o/ddakjibon-research)에 푸시. PDF는 이력에서도 뺌. 비밀값은 저장소 밖 마스크 파일에서 읽게 바꿈. 이후 진행은 판정마다 로그 커밋으로 푸시 |
| 12-25 19:39 | 요청 | 계속 진행, 판정 나오면 푸시, slm 성능평가 실시, 추가 문제점/의문점 등 연속적으로 연구 시행, 본 연구가 끝나더라도 이후 연구 계속 진행 |
| 12-25 19:50 | 설계 | ⑪ E단계 성능평가를 설계해 대기열에 넣음(연구용 판 바로 뒤): release·small·zero, E1~E8. 선별 시험의 천장(repair 1.0)과 둔감(T3·T4) 문제를 풀 시험을 포함. 이후 연구 후보 F1~F5 기록 |
| 12-25 20:20 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A3-r64 |
| 12-25 20:20 | 시작 | start (try 1): scripts/slm_decide.py |
| 12-25 20:20 | 완료 | done: scripts/slm_decide.py |
| 12-25 20:20 | 시작 | start (try 1): scripts/slm_release.py |
| 12-25 20:20 | 실패 | FAILED (try 1, exit 1): scripts/slm_release.py |
| 12-25 20:20 | 판정 | ⑪ A3 재판정: 8B r=64가 r=16보다 BPC 0.0228 [0.018, 0.027] 낮아 승자. A4가 옛 설정의 것이 되어 연구용 판을 멈춤 |
| 12-25 20:22 | 시작 | passed over by control: scripts/slm_release.py |
| 12-25 20:22 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s2 |
| 12-25 20:25 | 결정 | ⑪ A4 다시: 옛 8B r=16 시드 실행은 새 A4-top2와 같은 설정이라 이름만 바꿔 재사용. 8B r=64 시드 2·3만 새로 돌림(약 6시간). B단계도 Adam 상태 CPU |
| 12-25 20:40 | 요청 | 드라이브 폴더는 상위 폴더 만들고 거기에 보관, 최상위 폴더는 번호/영문 약자로 간단히 |
| 12-25 23:29 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s2 |
| 12-25 23:29 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s3 |
| 12-26 02:35 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py A4-top1-s3 |
| 12-26 02:35 | 시작 | start (try 1): scripts/slm_decide.py |
| 12-26 02:35 | 완료 | done: scripts/slm_decide.py |
| 12-26 02:35 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-26 02:35 | 판정 | ⑪ A4 판정: r=64 대 r=16 시드 3개 평균 BPC 3.3845 대 3.4017, 차 0.0172 < 0.02 → 비김, 더 싼 r=16(8B) 채택. 공개판 A4-top2-s3 (BPC 3.3899) |
| 12-26 02:40 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_loser.py |
| 12-26 02:40 | 시작 | start (try 1): scripts/slm_release.py |
| 12-26 02:40 | 완료 | done: scripts/slm_release.py |
| 12-26 02:40 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py release |
| 12-26 03:12 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py release |
| 12-26 03:12 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py small |
| 12-26 03:40 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py small |
| 12-26 03:40 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py zero |
| 12-26 04:20 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py zero |
| 12-26 04:20 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_eval_report.py |
| 12-26 04:20 | 완료 | done: PYTHONPATH=scripts scripts/slm_eval_report.py |
| 12-26 04:20 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-slm |
| 12-26 04:20 | 판정 | ⑪ E 성능평가: 적응 이득 BPC −1.77, 암기 흔적 없음, 오류 찾기 AUC 0.943(3-gram보다 +0.011), 생성은 실제 글과 구별됨(판별 AUC 0.875) |
| 12-26 04:28 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-slm |
| 12-26 04:28 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-base |
| 12-26 04:38 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-base |
| 12-26 04:38 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-slm |
| 12-26 04:58 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-slm |
| 12-26 04:58 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-base |
| 12-26 05:24 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-base |
| 12-26 05:24 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-zero-slm |
| 12-26 05:55 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-zero-slm |
| 12-26 05:55 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-26 05:55 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-26 05:55 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-26 05:55 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-26 05:55 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-base-gemma |
| 12-26 05:55 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-base-gemma |
| 12-26 05:55 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f1-s1 |
| 12-26 05:55 | 판정 | ⑪ C단계(8B): 관계 분류 SFT 0.778 대 바탕 0.722(구간 겹침). SFT 없는 적응 모델은 0.076으로 지시 따르기 붕괴. 열린 판독 SFT 3개는 메모리 초과로 건너뜀 |
| 12-26 09:01 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f1-s1 |
| 12-26 09:01 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f1-s2 |
| 12-26 12:07 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f1-s2 |
| 12-26 12:07 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f1-s3 |
| 12-26 15:13 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f1-s3 |
| 12-26 15:13 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f2-s1 |
| 12-26 17:42 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f2-s1 |
| 12-26 17:42 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f2-s2 |
| 12-26 20:12 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f2-s2 |
| 12-26 20:12 | 시작 | start (try 1): SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f2-s3 |
| 12-26 23:03 | 완료 | done: SLM_OFFLOAD=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py B-f2-s3 |
| 12-26 23:03 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py X-base-r64 |
| 12-26 23:55 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py X-base-r64 |
| 12-26 23:55 | 시작 | start (try 1): PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py X-base-r64emb |
| 12-27 00:49 | 완료 | done: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py X-base-r64emb |
| 12-27 00:49 | 판정 | ⑪ B단계 세 겹 평균 BPC 3.402·3.485·3.272(시드 차 0.01, 겹 차 0.2). X: 2.1B r=64 3.517, r=64+임베딩 3.505 — 용량보다 크기가 효과 큼 |
| 12-27 19:21 | 요청 | 현 상황 보고 |
| 12-27 19:30 | 요청 | 계속 진행, 판정 나오면 푸시 |
| 12-27 19:31 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-zero-slm |
| 12-27 19:31 | 결정 | ⑪ C단계를 2.1B로 다시 실행(§9 메모리 규칙), 8개 팔 대기열 투입 |
| 12-27 19:54 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-zero-slm |
| 12-27 19:54 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-27 20:02 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-27 20:02 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-27 20:18 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-27 20:18 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-base-gemma |
| 12-27 20:36 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-base-gemma |
| 12-27 20:36 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-slm |
| 12-27 20:39 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-slm |
| 12-27 20:39 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-base |
| 12-27 20:42 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-zero-base |
| 12-27 20:42 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-slm |
| 12-27 20:51 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-slm |
| 12-27 20:51 | 시작 | start (try 1): SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-base |
| 12-27 21:00 | 판정 | ⑪ C단계 판정: 열린 판독(C-a)은 2.1B에서도 기준에 크게 못 미침(이름 Jaccard 최고 0.17 대 0.48, 관계 거의 0). 관계 F1 기준이 빈 답에 점수를 주는 결함 발견, 관계 있는 책에서 재계산. 관계 분류(C-b)는 SFT로 0.69~0.78이나 딱지본 적응의 덤은 미확인 |
| 12-27 21:01 | 완료 | done: SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Cb-sft-base |
| 12-27 21:01 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_fix.py release |
| 12-27 21:03 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_fix.py release |
| 12-27 21:03 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_fix.py small |
| 12-27 21:05 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_fix.py small |
| 12-27 21:05 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_fix.py report |
| 12-27 21:06 | 완료 | done: PYTHONPATH=scripts scripts/slm_fix.py report |
| 12-27 21:06 | 시작 | start (try 1): SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-27 21:07 | 판정 | ⑪ F2 교정 제안: 8B가 위치를 알 때 96.4% 바로 고침, 3-gram보다 +1.3%p [0.1, 2.7] — 기준은 겨우 넘음. 2.1B는 3-gram과 같음. 자동 교정 net 0.31이나 3-gram이 더 나음(덜 망침). 병목은 찾기(상위 3 적중 0.44) |
| 12-27 21:23 | 완료 | done: SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-27 21:23 | 시작 | start (try 1): SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-27 21:38 | 완료 | done: SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-27 21:38 | 시작 | start (try 1): SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-27 22:03 | 요청 | 각 연구 선행연구 분석 |
| 12-27 22:06 | 완료 | done: SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-27 22:06 | 시작 | start (try 1): SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-27 22:12 | 정리 | 연구별 선행연구 분석(①~⑪) LITERATURE_REVIEW.md 작성: 연구마다 선행연구 지형·주요 문헌 표·본 연구의 자리·남은 공백, 서지는 페이지에서 확인한 것만. 초안 인용 오류 2곳 발견 |
| 12-27 22:35 | 완료 | done: SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-27 22:35 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d25 |
| 12-27 22:40 | 판정 | ⑪ F5 판정: 열린 판독 실패의 주된 병목은 학습 양(6회분에서 이름 Jaccard 0.03→0.28, 0.17→0.27). 해독(시작 채움)은 +0.04~0.09로 주병목 아님. 이름은 기준의 58%, 관계는 0.05로 여전히 멀다. 12회분(F5b) 대기열 투입 |
| 12-27 22:48 | 요청 | 학습에 따른 성능 변화/분포/개선점 표시 및 분석 |
| 12-27 22:56 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d25 |
| 12-27 22:56 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d50 |
| 12-27 23:26 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d50 |
| 12-27 23:26 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d25 |
| 12-27 23:35 | 요청 | 진행 보고 |
| 12-28 00:29 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d25 |
| 12-28 00:29 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d50 |
| 12-28 02:00 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d50 |
| 12-28 02:00 | 시작 | start (try 1): SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-28 02:00 | 판정 | ⑪ F3 자료량 곡선: 50%→100%에서 8B 0.131, 2.1B 0.138 감소(기준 0.02) — 말뭉치를 늘리면 더 나아짐. 자료 두 배 ≈ 2.1B→8B. 크기 간격은 자료가 적을수록 큼(0.21→0.17) |
| 12-28 02:44 | 완료 | done: SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma |
| 12-28 02:44 | 시작 | start (try 1): SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-28 03:27 | 완료 | done: SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen |
| 12-28 03:27 | 판정 | ⑪ F5b SFT 12회분: 이름 Jaccard 6회분보다 +0.02~0.03으로 평평(학습 손실 0.004, 과적합). 2.1B·240권에서 열린 판독은 이름 0.28~0.30이 한계, 관계는 못 배움 |
| 12-28 13:12 | 요청 | 상황 보고 |
| 12-28 13:25 | 요청 | 세션이 끊겨도 계속, 왜 끊겼는지 원인도 분석하여 연구과정 추가 |
| 12-28 13:34 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F1-R1-s686 |
| 12-28 13:40 | 과정 | 세션 끊김 원인 분석(§20): VS Code 원격 연결이 정상 종료되면 확장 프로그램과 함께 세션이 즉시 꺼짐(12-25 22:38, 12-27 23:45 기록). 대기열은 계속 돌았지만 다음 실험을 넣는 일이 멈춰 GPU가 약 70시간(40%) 놂. 대책: 대기열 길게 채우기, 판정 수치 자동 계산(slm_auto_verdict.py), tmux 세션 안내. 무인 자동 진행기는 안전 검사에서 막힘 |
| 12-28 13:45 | 설계 | ⑪ F1(학습 쪽 문맥 길이)·D1(두 교사 함께 SFT)·F6(반복 줄이는 생성)·F3 시드 보강 설계와 판정 규칙(§19·§21), 대기열 약 14시간 분량 투입 |
| 12-28 13:46 | 요청 | 계속 진행, 판정 나오면 푸시 |
| 12-28 14:39 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F1-R1-s686 |
| 12-28 14:39 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F1-R3-s382 |
| 12-28 15:35 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F1-R3-s382 |
| 12-28 15:35 | 시작 | start (try 1): SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-both |
| 12-28 16:19 | 완료 | done: SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-both |
| 12-28 16:19 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_context.py f1 |
| 12-28 16:28 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_context.py f1 |
| 12-28 16:28 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F1 D1 |
| 12-28 16:28 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F1 D1 |
| 12-28 16:28 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:28 | 실패 | FAILED (try 1, exit 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:29 | 판정 | ⑪ F1: 학습 구간을 맞춰도 R3가 약 0.05비트 낮음(문맥 몫 거의 없음). D1: 두 교사 함께 이름 J 0.332/0.324, +0.05 기준 안 |
| 12-28 16:31 | 시작 | start (try 2): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:31 | 실패 | FAILED (try 2, exit 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:37 | 시작 | start (try 3): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:37 | 실패 | FAILED (try 3, exit 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:46 | 시작 | start (try 4): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:47 | 실패 | FAILED (try 4, exit 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 12-28 16:47 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_decode.py report |
| 12-28 16:47 | 실패 | FAILED (try 1, exit 1): PYTHONPATH=scripts scripts/slm_decode.py report |
| 12-28 16:47 | 과정 | ⑪ F6 첫 실행 실패(SMOKE 정의가 주석 안에 있음), 고쳐서 D2 뒤로 다시 넣음 |
| 12-28 16:48 | 시작 | passed over by control: PYTHONPATH=scripts scripts/slm_decode.py report |
| 12-28 16:48 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F6 |
| 12-28 16:48 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F6 |
| 12-28 16:48 | 시작 | start (try 1): SLM_EPOCHS=4 SLM_TAG=-ep4 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen-split |
| 12-28 17:20 | 완료 | done: SLM_EPOCHS=4 SLM_TAG=-ep4 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-qwen-split |
| 12-28 17:20 | 시작 | start (try 1): SLM_EPOCHS=4 SLM_TAG=-ep4 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma-split |
| 12-28 17:51 | 완료 | done: SLM_EPOCHS=4 SLM_TAG=-ep4 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_distill.py Ca-sft-slm-gemma-split |
| 12-28 17:51 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after D2 |
| 12-28 17:51 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after D2 |
| 12-28 17:51 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run  # F6 retry (SMOKE fix) |
| 12-28 18:41 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run  # F6 retry (SMOKE fix) |
| 12-28 18:41 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_decode.py report  # F6 retry |
| 12-28 18:41 | 완료 | done: PYTHONPATH=scripts scripts/slm_decode.py report  # F6 retry |
| 12-28 18:41 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F6 retry |
| 12-28 18:41 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F6 retry |
| 12-28 18:41 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d25-s2 |
| 12-28 19:02 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d25-s2 |
| 12-28 19:02 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d50-s2 |
| 12-28 19:32 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d50-s2 |
| 12-28 19:32 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d100-s2 |
| 12-28 20:27 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-21b-d100-s2 |
| 12-28 20:27 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d25-s2 |
| 12-28 21:31 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d25-s2 |
| 12-28 21:31 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d50-s2 |
| 12-28 23:01 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d50-s2 |
| 12-28 23:01 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d100-s2 |
| 12-29 01:50 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F3-8b-d100-s2 |
| 12-29 01:50 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F3 seed 2 |
| 12-29 01:50 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F3 seed 2 |
| 12-29 01:50 | 판정 | ⑪ D2 기준 안(이름 J 0.327/0.287), F6 탐욕+rp1.15 채택(반복 0.20→0.016), F3 시드 2 판정 유지 |
| 12-29 15:45 | 과정 | 서버 재시동으로 상주 프로그램이 모두 꺼짐. 대기열은 01:50에 이미 바닥나 GPU 약 16시간 유휴 |
| 12-29 17:45 | 요청 | 진행 보고 |
| 12-29 17:47 | 재시작 | queue started (pid 13765) |
| 12-29 17:47 | 재시작 | queue started (pid 13777) |
| 12-29 17:52 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr1e4-s2 |
| 12-29 17:52 | 설계 | ⑪ F7 학습률(1e-4·4e-4) 설계·투입, ensure_djb.sh(5분·재시동 때 자동 복구) 설치(§25·§26) |
| 12-29 18:15 | 요청 | 현재 기록들 공유폴더에 기록 |
| 12-29 18:55 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr1e4-s2 |
| 12-29 18:55 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr4e4-s2 |
| 12-29 19:50 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr4e4-s2 |
| 12-29 19:50 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr1e4-s1 |
| 12-29 20:37 | 실패 | FAILED (try 1, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr1e4-s1 |
| 12-29 20:40 | 시작 | start (try 2): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr1e4-s1 |
| 12-29 21:36 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-21b-lr1e4-s1 |
| 12-29 21:36 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F7 2.1B |
| 12-29 21:36 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F7 2.1B |
| 12-29 21:36 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-8b-lr1e4-s2 |
| 12-29 22:05 | 판정 | ⑪ F7 2.1B: 1e-4 기준 안(−0.009/−0.014, 과적합 늦음), 4e-4 나쁨(+0.035) |
| 12-29 22:05 | 요청 | 계속 진행, 판정 나오면 푸시 |
| 12-29 22:10 | 설계 | ⑪ F8: 2.1B 1e-4로 6회분 학습(시드 1·2), 같은 시드 1e-4 4회분과 비교(§27) |
| 12-29 23:11 | 요청 | 진행 보고 |
| 12-29 23:34 | 요청 | 다음 연구도 계속 진행 |
| 12-29 23:40 | 설계 | ⑪ F9: 한국 역사 말뭉치(1946년 전, 공공 영역, 한글 위주 7,047만 자) 1배·3배를 학습에 섞기 설계·투입, 시험 책과 겹치는 글 6건 제외(§28) |
| 12-29 23:48 | 요청 | 계속 진행, 판정 나오면 푸시 |
| 12-29 23:48 | 요청 | 모니터링 사이트 - 구글드라이브에 별도 표기, 바뀔 때마다 업데이트 |
| 12-30 01:17 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-8b-lr1e4-s2 |
| 12-30 01:17 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-8b-lr4e4-s2 |
| 12-30 03:20 | 판정 | ⑪ F7 8B: 1e-4 나음(3.3801, −0.025, 공개 모델보다 낮음), 4e-4 나쁨 |
| 12-30 04:57 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F7-8b-lr4e4-s2 |
| 12-30 04:57 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F7 |
| 12-30 04:57 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F7 |
| 12-30 04:57 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F8-21b-lr1e4-p6-s1 |
| 12-30 05:58 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F8-21b-lr1e4-p6-s1 |
| 12-30 05:58 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F8-21b-lr1e4-p6-s2 |
| 12-30 06:10 | 판정 | ⑪ F8: 1e-4로 6회분 학습은 기준 안(+0.008~0.011) |
| 12-30 06:53 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F8-21b-lr1e4-p6-s2 |
| 12-30 06:53 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F8 |
| 12-30 06:53 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F8 |
| 12-30 06:53 | 시작 | start (try 1): mkdir -p runs/slm/smoke_f9 && PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-21b-ext3-s2 --smoke runs/slm/smoke_f9 |
| 12-30 06:56 | 완료 | done: mkdir -p runs/slm/smoke_f9 && PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-21b-ext3-s2 --smoke runs/slm/smoke_f9 |
| 12-30 06:56 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-21b-ext1-s2 |
| 12-30 08:26 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-21b-ext1-s2 |
| 12-30 08:26 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-21b-ext3-s2 |
| 12-30 11:05 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-21b-ext3-s2 |
| 12-30 11:05 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F9 2.1B |
| 12-30 11:05 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F9 2.1B |
| 12-30 11:05 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-8b-ext1-s2 |
| 12-30 16:07 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F9-8b-ext1-s2 |
| 12-30 16:07 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F9 |
| 12-30 16:07 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F9 |
| 12-30 16:07 | 판정 | ⑪ F9: 바깥 글 섞기 세 판 모두 기준 안(딱지본 두 배 효과의 0.05~0.08배) |
| 12-30 16:11 | 요청 | 진행 보고 |
| 12-30 16:12 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F10-8b-lr1e4-s3 |
| 12-30 16:15 | 설계 | ⑪ F10: 8B 1e-4 시드 1·3과 5e-5, 세 시드 모두 나음이면 공개 모델 교체(§30) |
| 12-30 17:32 | 요청 | 연구 시사점 |
| 12-30 17:33 | 요청 | github에는 외부인들이 볼 수 있도록 표시, 사용법 명시, 웹에서 쓸 수 있는 형태로 개발 |
| 12-30 17:57 | 요청 | 모델 파일은 미공개, 사용만 |
| 12-30 19:28 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F10-8b-lr1e4-s3 |
| 12-30 19:28 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F10-8b-lr1e4-s1 |
| 12-30 22:43 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F10-8b-lr1e4-s1 |
| 12-30 22:43 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F10-8b-lr5e5-s2 |
| 12-31 02:24 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F10-8b-lr5e5-s2 |
| 12-31 02:24 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F10 |
| 12-31 02:24 | 완료 | done: PYTHONPATH=scripts scripts/slm_auto_verdict.py  # after F10 |
| 12-31 13:15 | 요청 | 끊기면 다시 시도, 지속 진행, 상황 보고 |
| 12-31 13:20 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f1-s1 |
| 12-31 13:23 | 요청 | 관련 해외 선행연구로 분석/검토, 연구목적/시사점 관련해서도 선행연구방법론으로 검토 |
| 12-31 14:03 | 요청 | 한국 서브컬처 ml 연구방법론 측면 |
| 12-31 14:04 | 요청 | 없는 것 굳이 참조하지 말 것, 기존 연구가 없어 독자적 연구로 진행, 연구방법은 선행연구 참조 |
| 12-31 14:04 | 요청 | ml 연구를 위해 필요한 것들 가능성 연구도도 추가 |
| 12-31 15:01 | 요청 | 연산 측면으로 중점, 모델 관련 |
| 12-31 15:24 | 요청 | gpu, ml을 최대한 활용, 연산 방법론 등 |
| 12-31 16:21 | 요청 | 실험은 계속 진행, 비어있으면 다음 연구 계속 자동으로 진행 |
| 12-31 16:30 | 요청 | 세션이 살아 있지 않을 때에도 진행하는 방법 |
| 12-31 17:09 | 요청 | 진행 |
| 12-31 17:19 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f1-s1 |
| 12-31 17:19 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compute.py gpu; true  # §35 compute bench, after the first F11 run |
| 12-31 17:19 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compute.py gpu; true  # §35 compute bench, after the first F11 run |
| 12-31 17:19 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-f3-s1 |
| 12-31 17:37 | 요청 | 효율적 방법도 비교, 추론 방식/기법 관련도 비교분석 |
| 12-31 17:41 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= scripts/slm_efficiency.py cpu; true  # §39 cpu |
| 12-31 17:44 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= scripts/slm_efficiency.py cpu; true  # §39 cpu |
| 12-31 17:47 | 요청 | 컴파일러 형태로 구현/구동/연구가 가능한지 검토 |
| 12-31 17:52 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= scripts/slm_compile.py aoti --model 2.1B --device cpu; true  # §40 aoti cpu |
| 12-31 17:52 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= scripts/slm_compile.py aoti --model 2.1B --device cpu; true  # §40 aoti cpu |
| 12-31 18:16 | 요청 | 진행 |
| 12-31 18:20 | 설계 | ⑪ §40·§41: 어댑터를 합친 평범한 Llama로 컴파일 런타임(ONNX Runtime·OpenVINO·llama.cpp) 비교 설계 |
| 12-31 18:21 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 2.1B --only ort-fp32,ort-int8,ov-fp,ov-int8,ov-int4; true  # §41 2.1B |
| 12-31 18:24 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 2.1B --only ort-fp32,ort-int8,ov-fp,ov-int8,ov-int4; true  # §41 2.1B |
| 12-31 18:24 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py gguf --model 2.1B; true  # §41 gguf 2.1B |
| 12-31 18:28 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py gguf --model 2.1B; true  # §41 gguf 2.1B |
| 12-31 18:28 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 8B --only torch-bf16,ov-int8,ov-int4; true  # §41 8B |
| 12-31 18:29 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 8B --only torch-bf16,ov-int8,ov-int4; true  # §41 8B |
| 12-31 18:29 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py gguf --model 8B; true  # §41 gguf 8B |
| 12-31 18:36 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py gguf --model 8B; true  # §41 gguf 8B |
| 12-31 18:36 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 2.1B --only ort-int8; true  # §41 2.1B ort-int8 retry |
| 12-31 18:36 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 2.1B --only ort-int8; true  # §41 2.1B ort-int8 retry |
| 12-31 18:36 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 2.1B --only ov-fp,ov-int8,ov-int4; true  # §41 2.1B OpenVINO (torch 2.15 venv) |
| 12-31 18:36 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 2.1B --only ov-fp,ov-int8,ov-int4; true  # §41 2.1B OpenVINO (torch 2.15 venv) |
| 12-31 18:36 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 8B --only ov-int8,ov-int4; true  # §41 8B OpenVINO (torch 2.15 venv) |
| 12-31 18:38 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 8B --only ov-int8,ov-int4; true  # §41 8B OpenVINO (torch 2.15 venv) |
| 12-31 18:42 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 2.1B --only ort-fp32,ort-int8; true  # §41 2.1B ORT after rope fix |
| 12-31 18:45 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 2.1B --only ort-fp32,ort-int8; true  # §41 2.1B ORT after rope fix |
| 12-31 18:45 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 2.1B --only ov-fp,ov-int8,ov-int4; true  # §41 2.1B OpenVINO after patch |
| 12-31 18:45 | 발견 | ⑪ §41: transformers 4.57이 RoPE 설정(theta 8e6)을 읽지 못해 torch·ORT 기준 행이 잘못됨 → 설정 고치고 다시 잼 |
| 12-31 18:47 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= .venv-ov/bin/python scripts/slm_runtime.py run --model 2.1B --only ov-fp,ov-int8,ov-int4; true  # §41 2.1B OpenVINO after patch |
| 12-31 18:47 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 8B --only torch-bf16; true  # §41 8B reference after rope fix |
| 12-31 18:48 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 8B --only torch-bf16; true  # §41 8B reference after rope fix |
| 12-31 19:30 | 판정 | ⑪ §41: 8B OpenVINO 8비트 가중치만 기준 통과(채점 1.83배, 생성 1.71배, BPC −0.0003) → 공개 페이지 전환(150자 74초→38초) |
| 12-31 20:28 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-f3-s1 |
| 12-31 20:28 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compute.py quant; true  # §35 bench 2 (accelerate installed) |
| 12-31 20:30 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compute.py quant; true  # §35 bench 2 (accelerate installed) |
| 12-31 20:30 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py train; true  # §39 train |
| 12-31 20:32 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py train; true  # §39 train |
| 12-31 20:32 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py infer; true  # §39 infer |
| 12-31 20:32 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py infer; true  # §39 infer |
| 12-31 20:32 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py decode; true  # §39 decode |
| 12-31 20:33 | 판정 | ⑪ §35 2차: 8B 4비트 바탕 학습 44% 빠름 → 품질 확인 판 M2-8b-q4-s3(§42); GPU 8·4비트 추론은 느리고 BPC 기준 넘음; 31B 학습 불가 |
| 12-31 21:14 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py decode; true  # §39 decode |
| 12-31 21:14 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compile.py check --model 8B --device cuda; true  # §40 check 8B |
| 12-31 21:15 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compile.py check --model 8B --device cuda; true  # §40 check 8B |
| 12-31 21:15 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compile.py aoti --model 2.1B --device cuda; true  # §40 aoti 2.1B gpu |
| 12-31 21:15 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compile.py aoti --model 2.1B --device cuda; true  # §40 aoti 2.1B gpu |
| 12-31 21:15 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compile.py aoti --model 8B --device cuda; true  # §40 aoti 8B gpu |
| 12-31 21:17 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_compile.py aoti --model 8B --device cuda; true  # §40 aoti 8B gpu |
| 12-31 21:17 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f3-s1 |
| 12-31 21:20 | 판정 | ⑪ §39: 학습 기법 ±5% 안; 디코딩은 nucleus·typical만 비트·rep8에서 실제 글과 구별 안 됨 → 페이지 기본 nucleus .95 |
| 12-31 22:10 | 판정 | ⑪ §40 GPU: 합친 8B는 bf16 반올림 차이만, torch.compile·AOTInductor는 GPU에서 이득 없음 |
| 12-31 22:27 | 요청 | 진행 보고 |
| 01-01 00:52 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f3-s1 |
| 01-01 00:52 | 요청 | 연구 보고, 시사점 검토, 연구 보완점 있는지 |
| 01-01 00:53 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f2-s1 |
| 01-01 01:00 | 설계 | ⑪ §43 보완 연구 등록: S1 nucleus 판별기, S2 다중 비교 보정, S3 사람 판정 묶음, S4 실제 오류 교정 |
| 01-01 01:03 | 요청 | 오늘 연구 예상 스케줄 보고, 1시간 간격, 드라이브 일일 연구노트에 타임라인도 기록 |
| 01-01 01:05 | 설계 | 하루 예상 스케줄(1시간 간격)을 data/schedule/2027-01-01.md에 적고 일일 연구노트에 타임라인 추가 |
| 01-01 01:32 | 요청 | 신경과학, 인지과학, 행동과학 측면 연구 |
| 01-01 01:40 | 설계 | ⑪ §44 인지·행동 관점 등록: 두 독자의 놀람(UID·연속성·반복 이득), C5 사람 읽기 실험 설계 |
| 01-01 02:05 | 요청 | 연구윤리 문제없음, 스케줄표 표시 |
| 01-01 02:20 | 설계 | ⑪ §44 C5 자기조절 읽기 페이지 /reading, 모니터 페이지에 오늘 예상 스케줄 표 |
| 01-01 04:05 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f2-s1 |
| 01-01 04:05 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 01-01 04:38 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_decode.py run |
| 01-01 04:38 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_decode.py report |
| 01-01 04:38 | 완료 | done: PYTHONPATH=scripts scripts/slm_decode.py report |
| 01-01 04:38 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-f4-s1 |
| 01-01 04:38 | 판정 | ⑪ §43 S1: nucleus .95 생성도 글자 n-gram 판별기에 가려짐(AUC 0.852, 기준 0.75) |
| 01-01 07:15 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-f4-s1 |
| 01-01 07:15 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f4-s1 |
| 01-01 07:15 | 완료 | ⑪ F11 겹 4 2e-4 판 끝(BPC 3.4422) |
| 01-01 09:08 | 결정 | ⑪ §44 C5 사람 실험 보류, 추후 진행 가능하게 유지(사용자 지시) |
| 01-01 09:08 | 요청 | 사람 실험은 추후 진행가능하게 유지 |
| 01-01 10:25 | 요청 | 오늘 계획, 시간별 타임라인 |
| 01-01 10:36 | 요청 | 상세 계획, 드라이브 문서에, 매 일 연구노트와 함께 기록 |
| 01-01 10:40 | 설계 | 일일 상세 계획(작업별 이유·방법·시간·판정 기준·다음 할 일)을 Drive에 연구노트와 함께 올림 |
| 01-01 11:27 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F11-8b-lr1e4-f4-s1 |
| 01-01 11:27 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_rejudge.py  # after F11 |
| 01-01 11:27 | 완료 | done: PYTHONPATH=scripts scripts/slm_rejudge.py  # after F11 |
| 01-01 11:27 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py spec; true  # §39 spec rerun |
| 01-01 11:28 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_efficiency.py spec; true  # §39 spec rerun |
| 01-01 11:28 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_select.py M2-8b-q4-s3 |
| 01-01 11:28 | 판정 | ⑪ F11: 학습률 1e-4가 일곱 짝 모두에서 나음(−0.0246 [−0.0262, −0.0229]) → 배포 모델 F10-8b-lr1e4-s3(BPC 3.3806)로 교체 |
| 01-01 11:28 | 판정 | ⑪ 추측 디코딩 재측정: 15.7~22.5 tok/s로 기준 55.2보다 느림 → 쓸 만하지 않음 |
| 01-01 11:30 | 시작 | start (try 1): bash scripts/slm_swap_demo.sh  # F11: demo model -> F10-8b-lr1e4-s3 |
| 01-01 11:33 | 완료 | done: bash scripts/slm_swap_demo.sh  # F11: demo model -> F10-8b-lr1e4-s3 |
| 01-01 11:36 | 시작 | start (try 1): OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 8B --only torch-bf16; true  # F11: torch reference for the new merged 8B (§41 bar) |
| 01-01 11:36 | 완료 | done: OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 .venv-compile/bin/python scripts/slm_runtime.py run --model 8B --only torch-bf16; true  # F11: torch reference for the new merged 8B (§41 bar) |
| 01-01 11:50 | 고침 | ⑪ 데모 모델을 새 배포 판으로 다시 만듦: OpenVINO 8비트가 torch와 +0.0006 BPC |
| 01-01 13:45 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_select.py M2-8b-q4-s3 |
| 01-01 13:45 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py release |
| 01-01 13:45 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py release |
| 01-01 13:45 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_eval_report.py |
| 01-01 13:45 | 완료 | done: PYTHONPATH=scripts scripts/slm_eval_report.py |
| 01-01 13:45 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run --smoke |
| 01-01 13:45 | 판정 | ⑪ M2: 4비트 바탕 학습 23% 빠르지만 BPC +0.0236(기준 0.02 초과) → 채택하지 않음 |
| 01-01 13:46 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run --smoke |
| 01-01 13:46 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 13:46 | 실패 | FAILED (try 1, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 13:49 | 시작 | start (try 2): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 13:50 | 실패 | FAILED (try 2, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 13:56 | 시작 | start (try 3): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 13:56 | 실패 | FAILED (try 3, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 14:05 | 시작 | start (try 4): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 14:05 | 판정 | ⑪ §43 S2: 판정 19개 BH 보정 뒤 약해지는 '나음·나쁨' 없음(결정은 0.02 문턱과 시드 일치가 가름) |
| 01-01 14:06 | 실패 | FAILED (try 4, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 14:06 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py release |
| 01-01 14:39 | 완료 | done: PYTHONHASHSEED=0 PYTHONPATH=scripts PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_eval.py release |
| 01-01 14:39 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_eval_report.py |
| 01-01 14:40 | 완료 | done: PYTHONPATH=scripts scripts/slm_eval_report.py |
| 01-01 14:40 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run  # §44 retry |
| 01-01 14:40 | 분석 | ⑪ 새 배포 판 E 평가: BPC 3.3806, 나머지 시험은 이전 판과 구간이 겹침 |
| 01-01 14:59 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run  # §44 retry |
| 01-01 14:59 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_cognition.py report  # §44 report |
| 01-01 14:59 | 완료 | done: PYTHONPATH=scripts scripts/slm_cognition.py report  # §44 report |
| 01-01 15:00 | 시작 | start (try 1): OMP_NUM_THREADS=8 PYTHONPATH=scripts scripts/slm_formula.py |
| 01-01 15:00 | 완료 | done: OMP_NUM_THREADS=8 PYTHONPATH=scripts scripts/slm_formula.py |
| 01-01 15:00 | 판정 | ⑪ G1: 책 안 반복(rep8)과 BPC 부분상관 −0.352 → 관계 있음; 다른 책과의 구절 공유 −0.199 → 기준 안 |
| 01-01 15:01 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run  # §44 run 3 (cap 8) |
| 01-01 15:10 | 고침 | ⑪ §44: 학습 전 모델 쪽 29권이 글자 맞추기에서 빠짐(토큰 상한 4) → 8로 고쳐 다시 돌림 |
| 01-01 15:22 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run  # §44 run 3 (cap 8) |
| 01-01 15:22 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_cognition.py report  # §44 report 3 |
| 01-01 15:23 | 완료 | done: PYTHONPATH=scripts scripts/slm_cognition.py report  # §44 report 3 |
| 01-01 15:23 | 판정 | ⑪ §44: C1 정보 밀도 관련 없음, C2 앞 문맥 이득은 예측과 반대(익숙한 모델이 −0.89), C3 반복 이득 있음(두 모델), 익숙한 모델의 놀람 분산 −41% |
| 01-01 15:25 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:25 | 실패 | FAILED (try 1, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:28 | 시작 | start (try 2): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:28 | 실패 | FAILED (try 2, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:34 | 시작 | start (try 3): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:35 | 실패 | FAILED (try 3, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:44 | 시작 | start (try 4): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:44 | 실패 | FAILED (try 4, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 15:44 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 15:50 | 실패 | FAILED (try 1, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 15:53 | 시작 | start (try 2): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 15:58 | 실패 | FAILED (try 2, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 16:04 | 시작 | start (try 3): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 16:10 | 실패 | FAILED (try 3, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 16:19 | 시작 | start (try 4): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 16:25 | 실패 | FAILED (try 4, exit 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 16:25 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_memorize.py |
| 01-01 17:19 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_memorize.py |
| 01-01 17:20 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f1-s1 |
| 01-01 17:23 | 판정 | 암기 재측정(Carlini 방식) 판정: 추출된 학습 글 없음(학습 책 0/600, 시험 책 0/600; 평균 일치 1.24자 대 0.81자). G2 이름 맞히기는 모듈 경로 오류로 멈춰 고쳐 다시 넣음(F13 1겹 뒤) |
| 01-01 18:13 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f1-s1 |
| 01-01 18:13 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke  # G2 retry (sys.path) |
| 01-01 18:14 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke  # G2 retry (sys.path) |
| 01-01 18:14 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run  # G2 retry (sys.path) |
| 01-01 18:29 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run  # G2 retry (sys.path) |
| 01-01 18:29 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f2-s1 |
| 01-01 18:45 | 판정 | ⑪ G2 이름 맞히기: 측정이 성립하지 않음(배포 모델은 질문에 답하지 않고 원문을 이음, 정답률 0.001/0.003). 가능도로 고르는 G2b를 정해 F13 2겹 뒤에 넣음 |
| 01-01 19:12 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f2-s1 |
| 01-01 19:12 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run --smoke |
| 01-01 19:12 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run --smoke |
| 01-01 19:12 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run |
| 01-01 19:39 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run |
| 01-01 19:39 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f3-s1 |
| 01-01 19:40 | 판정 | ⑪ G2b 가능도 이름 빈칸: K3 학습 책 이름을 익힘(+0.31 [0.25, 0.37]; 배포 0.74/0.43, 바탕 0.28/0.29), K1 알려진 유형 5개(고전·역사 계열), K2 사전 지식과 적응 이득 관계 없음(ρ −0.05) |
| 01-01 20:32 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f3-s1 |
| 01-01 20:32 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f4-s1 |
| 01-01 21:01 | 요청 | 드라이브 루트 DJB에 폴더별 설명/기능 등 개요 문서 추가 |
| 01-01 21:06 | 요청 | github slm 용도 다양화, 쉬운 설명 별도 추가, 연구자들이 써볼 수 있는 요소들 추가 |
| 01-01 21:26 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F13-21b-f4-s1 |
| 01-01 21:26 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 21:30 | 요청 | (21:06~21:25 사이 지시 넷) 라이선스 추가 / 연구 개요·과정·방법론을 웹 한 화면 옆에, 모바일은 스크롤, 기능 단추는 짧게·색 / 타인이 쓰면 API·요금·크레딧이 드는지, 누가 부담하는지 / 웹으로 모든 컨트롤 가능하도록 모니터링 웹에 제어 기능 탑재 |
| 01-01 21:33 | 판정 | ⑪ F13 크기 이득(303권, 시드 1): 2.1B − 8B 평균 0.186 [0.182, 0.190], 303권 모두 8B가 나음. 판소리계 0.244로 가장 크고 고전 가정 0.156으로 가장 작음. 어려운 책일수록 이득이 큼(부분 ρ 0.47) |
| 01-01 21:37 | 시작 | STOPPED by control: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_cognition.py run |
| 01-01 21:37 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 21:38 | 시작 | STOPPED by control: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke |
| 01-01 21:38 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 21:39 | 시작 | STOPPED by control: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run |
| 01-01 21:40 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f3-s2 |
| 01-01 21:40 | 고침 | GPU 대기열: 예전에 실패한 §44·G2 줄이 재시도 규칙으로 다시 돌아 중지함. 멈춘 G2 재시도가 이름 빈칸 원답 파일을 지워, F12 첫 판 뒤에 G2를 한 번 다시 돌려 원답을 되살림. F12는 21:40 시작 |
| 01-01 21:54 | 요청 | 이전 날짜 기록은 별도 기록/보관 |
| 01-01 22:00 | 완료 | Drive 2_LOG에 '이전 날짜 기록 (보관)/2026-12'를 만들고 12-15~12-31 폴더를 옮김, 날짜별 목록 문서를 둠 |
| 01-02 00:17 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f3-s2 |
| 01-02 00:17 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run  # G2 rerun to restore the raw answers (items file was overwritten by a stopped retry, 01-01 21:39) |
| 01-02 00:31 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run  # G2 rerun to restore the raw answers (items file was overwritten by a stopped retry, 01-01 21:39) |
| 01-02 00:31 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f3-s3 |
| 01-02 00:32 | 완료 | G2 재실행으로 이름 빈칸 원답 파일을 되살림(정답률 0.001·0.003 그대로) |
| 01-02 03:08 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f3-s3 |
| 01-02 03:08 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f4-s2 |
| 01-02 05:45 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f4-s2 |
| 01-02 05:45 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f4-s3 |
| 01-02 08:21 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F12-8b-f4-s3 |
| 01-02 08:21 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_rejudge.py  # after F12 |
| 01-02 08:21 | 완료 | done: PYTHONPATH=scripts scripts/slm_rejudge.py  # after F12 |
| 01-02 08:25 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F14-8b-p2-s1 |
| 01-02 10:22 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F14-8b-p2-s1 |
| 01-02 10:22 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F14-8b-p2-s2 |
| 01-02 12:19 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F14-8b-p2-s2 |
| 01-02 12:19 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F14-8b-p2-s3 |
| 01-02 14:17 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F14-8b-p2-s3 |
| 01-02 14:17 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_rejudge.py  # after F14 |
| 01-02 14:17 | 완료 | done: PYTHONPATH=scripts scripts/slm_rejudge.py  # after F14 |
| 01-02 14:17 | 판정 | ⑪ F12 배포 설정의 시드 퍼짐: 3겹 SD 0.0046, 4겹 0.0131(합동 0.0092). 기준 0.020은 그대로 둠 |
| 01-02 14:17 | 판정 | ⑪ F14 2회분 대 4회분(8B, 2e-4, 시드 3): 차 −0.043 [−0.045, −0.041], 63권 모두 2회분이 나음 → 2회분을 기본값으로. 사후 비교로 배포 설정(1e-4, 4회분)보다도 −0.023 나음 |
| 01-02 14:20 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F15-8b-attn-s1 |
| 01-02 17:26 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F15-8b-attn-s1 |
| 01-02 17:26 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F15-8b-attn-s2 |
| 01-02 20:25 | 요청 | 진행보고, 멈춘 것 있으면 재실행 |
| 01-02 20:31 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F15-8b-attn-s2 |
| 01-02 20:31 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F15-8b-attn-s3 |
| 01-02 20:45 | 설계 | F14 사후 결과 확인용 F18(2회분·2e-4, 1–4겹)과 원인 가르기 F19(2회분·1e-4, 시드 1–3)를 미리 정해 F17 뒤 대기열에 넣음. 배포 모델은 F18 판정 전까지 그대로 |
| 01-02 21:00 | 완료 | 각 실험 시사점·보완사항 정리(채팅 보고): 0겹 의존, 2회분 기본값 전환 뒤 핵심 판정 재확인, FDR 재보정, 스모크 확인 절차, 사람 쪽 검증 |
| 01-02 21:30 | 요청 | 각 실험 시사점, 보완사항 |
| 01-02 23:37 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F15-8b-attn-s3 |
| 01-02 23:37 | 시작 | start (try 1): PYTHONPATH=scripts scripts/slm_rejudge.py  # after F15 |
| 01-02 23:37 | 완료 | done: PYTHONPATH=scripts scripts/slm_rejudge.py  # after F15 |
| 01-02 23:40 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F17-8b-seq1024-s1 |
| 01-02 23:40 | 판정 | ⑪ F15 LoRA 주의층만 대 모든 층(8B, 시드 3): 차 +0.082 [+0.075, +0.089], 63권 모두 주의층만 나쁨. 시간 4.6%, 메모리 0.4 GB만 줄어 연산 절약 후보로 적지 않음 |
| 01-03 02:09 | 완료 | done: PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F17-8b-seq1024-s1 |
| 01-03 02:09 | 시작 | start (try 1): PYTHONHASHSEED=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True scripts/slm_select.py F17-8b-seq1024-s2 |
| 01-03 02:51 | 요청 | 연구의 의의, 연구 목적, 결과중심이 되지 않을 것, 실패이유, 향후 연구/한계점 항상 표시 및 해당사항 반영하여 연구 개선 지속 |
| 01-03 02:53 | 설계 | 연구의 틀(FRAME_SLM.md): 목적(물음 Q1~Q5)·의의·기록 원칙(결과 중심 피하기)·실패와 이유(기대 불일치 8, 측정 불성립 3, 과정 잘못 5)·한계·향후 연구. 판정 기록마다 다섯 줄(물음·의미·안 된 것과 이유·한계·다음)을 붙임 |
| 01-03 02:56 | 완료 | 틀을 데모(목적·의의, 실패·한계 탭), 소개 사이트(목적·의의, 실패와 이유, 향후 연구), README, 결과 문서 앞머리, 일일 노트 고정 칸에 반영 |
| 01-03 04:10 | 발견 | 원자료에 쪽 스캔 30,854쪽과 ABBYY 글자 상자 1,440만 자(옛 글자 174만 자)가 있고, 학습 글과 같은 글임을 확인 |
| 01-03 04:10 | 요청 | slm에서 이미지/영상 멀티모달 모델로 학습 가능성 검토 |
| 01-03 04:20 | 분석 | 멀티모달 가능성 검토: 기존 한국어 OCR 바로 읽기 CER 0.362(시험 책 50줄), 옛 글자는 표기 체계 차이로 판정 보류, 영상은 자료 없음. V0–V2를 향후 연구에 올림 |
