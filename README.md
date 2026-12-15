# 딱지본 SLM 연구 패키지

이 패키지는 Google Drive의 딱지본 데이터로 **“근대 딱지본만 학습한 소형 언어모델이 시대 언어를 얼마나 학습하는가?”**를 재현 가능하게 실험하기 위한 최소 파이프라인입니다. 데이터 원본은 포함하지 않습니다.

## 현재 데이터에 대해 확인된 사실

Drive 폴더의 5개 ZIP에서 압축을 전부 풀지 않고 원격 ZIP 인덱스와 TXT 항목을 점검했습니다.

- PDF·TXT·JSON·ABBYY FineReader XML로 된 문서 레코드 306건
- TXT 306건, 총 16,686,138자; TXT 항목 모두 ZIP CRC 검증 통과
- 문서별 한글 비율 평균 67.8%, 한자 비율 평균 5.6%
- 8자리 숫자로만 된 페이지 표식 줄 30,854개
- Private Use Area(PUA) 문자 1,735,074개(약 10.4%); UTF-8 대체문자(U+FFFD) 없음
- 완전히 동일한 TXT는 SHA-256 기준 발견되지 않음

이는 TXT 전체에 대한 기본 집계입니다. 메타데이터와 OCR 정확도는 전수 검증된 것이 아닙니다. 특히 PUA 문자를 임의로 삭제하거나 치환하지 마세요.

## 1. Ubuntu 서버 준비

이 연구의 데이터 복사, 전처리, GPU 확인, 학습, 평가 명령은 모두 VS Code **Remote-SSH로 접속한 Ubuntu 창**에서 실행합니다. 이 패키지 ZIP만 원격 프로젝트 폴더로 옮긴 뒤, Remote Explorer에서 그 원격 폴더를 엽니다. 로컬 PC에서 학습 명령을 실행하지 마세요. 자세한 단계는 아래 순서를 따릅니다. [VS Code Remote-SSH 문서](https://code.visualstudio.com/docs/remote/ssh)

원격 Ubuntu 터미널에서 우선 GPU를 확인합니다.

```bash
nvidia-smi
python3 --version
```

Python 3.10+를 권장합니다. 가상환경을 만든 후, PyTorch 공식 설치 선택기에서 원격 Ubuntu, pip, Python, CUDA 버전을 선택하고 서버 드라이버와 맞는 설치 명령을 사용합니다 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/). 그 후 PyTorch CUDA를 확인합니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# PyTorch 공식 설치 선택기에서 생성한 명령을 실행하세요.
python scripts/check_gpu.py
```

CUDA Toolkit을 따로 설치하기 전에 `nvidia-smi`의 Driver Version과 선택한 PyTorch wheel 호환성을 확인하세요. PyTorch wheel에는 보통 필요한 CUDA 런타임이 함께 들어갑니다.

## 2. Google Drive 데이터 준비

데이터는 다음 공유 폴더에 있습니다.

<https://drive.google.com/drive/folders/1NL8OzLbYhC5StHUQV82A_sQnYZZ2RDtp>

서버와 Drive 계정의 인증은 이 채팅의 브라우저 연결과 별개입니다. SSH 서버에서 rclone을 사용하려면 설치 후 `rclone config`로 본인의 Google 계정에 로그인하세요. Drive remote의 고급 설정에서 `root_folder_id`를 아래 폴더 ID로 설정하면 그 폴더를 원격의 루트처럼 복사할 수 있습니다 [rclone Drive 문서](https://rclone.org/drive/). 본인 계정이 공유 폴더를 읽을 수 있는지 확인하세요. rclone의 Google Drive 기본 OAuth client는 2026년에 종료 예정 안내가 있으므로, 인증이 실패하면 rclone 문서에 따라 본인 OAuth client 설정을 사용하세요. 인증 파일이나 토큰을 저장소에 올리지 마세요.

```bash
mkdir -p data/raw
rclone config
rclone lsf <remote>: --max-depth 1
rclone copy <remote>: data/raw/ --include '2026*.zip' --progress
```

공유 폴더의 파일은 공개 링크로 다운로드할 수 있습니다. rclone 기본 OAuth 앱이 로그인 제한에 걸리면, 아래처럼 파일 ID로 직접 받으세요.

```bash
python -m pip install gdown
gdown 16dIpoWUB8hRB5VOUtZiojitgKtkbrtU4 -O 'data/raw/2026 텍스트 데이터(한글 딱지본 소설)_1.zip' --continue --retries 2
gdown 1ZvvZmK5ANC7AXu4F77-8Uoosk-fgiCbc -O 'data/raw/2026 텍스트 데이터(한글 딱지본 소설)_2.zip' --continue --retries 2
gdown 1gncGeOWJMeT8wBzvgz5-hnK6wrTo9xUq -O 'data/raw/2026 텍스트 데이터(한글 딱지본 소설)_3.zip' --continue --retries 2
gdown 1p3b6moBrpVVkQsqRxefdZTCoeojLkbur -O 'data/raw/2026 텍스트 데이터(한글 딱지본 소설)_4.zip' --continue --retries 2
gdown 10wjsGi7LsZqwfYw1iX1bSnvRPCVG4YHL -O 'data/raw/2026 텍스트 데이터(한글 딱지본 소설)_5.zip' --continue --retries 2
```

폴더 ID:

```text
1NL8OzLbYhC5StHUQV82A_sQnYZZ2RDtp
```

복사가 끝나면 파일 크기를 확인합니다. 예상 ZIP 크기는 각각 약 1.69, 1.53, 1.53, 1.47, 1.63 GB입니다. ZIP 이름과 크기가 맞지 않으면 전처리를 진행하지 마세요.

```bash
ls -lh data/raw/
```

원격 공유 권한이나 rclone 설정이 허용하지 않으면 Google Drive UI에서 서버로 다운로드 가능한 방식으로 옮기세요. 데이터가 이 패키지에 자동 복사되지는 않습니다.

## 3. 전처리와 작품 단위 분할

```bash
source .venv/bin/activate
python scripts/prepare_corpus.py --input data/raw --output data/processed --seed 1729
```

출력:

- `documents.jsonl`: 문서 텍스트와 가능한 메타데이터
- `train.jsonl`, `valid.jsonl`, `test.jsonl`: 작품 제목을 기준으로 그룹 분할한 문서
- 각 split의 `.txt`: 원문을 이어 붙인 학습용 텍스트
- `stats.json`: 파일 수, 문자 수, 문자 품질, 중복 및 분할에 사용한 작품 수

기본 설정은 원문에 가깝게 보존하며 페이지 표식도 남깁니다. 페이지 표식을 제거하는 정제 실험은 별도 출력 경로로 실행하세요.

```bash
python scripts/prepare_corpus.py --input data/raw --output data/processed_no_page_markers --seed 1729 --strip-page-markers
```

분할 결과에서 동일 작품의 권본이 서로 다른 split으로 나뉘지 않았는지 `stats.json`과 JSONL을 검토하세요. 제목 메타데이터가 서로 다른 권본을 같은 작품으로 묶지 못하면 `prepare_corpus.py`의 `work_key`에 수동 매핑을 추가한 뒤 다시 생성합니다. 모델 선택이나 하이퍼파라미터를 test 결과에 맞춰 조정하지 마세요.

## 4. 모델 사전학습

먼저 짧은 파일럿으로 환경과 속도를 확인합니다.

```bash
python scripts/train_char_lm.py \
  --data data/processed \
  --out runs/pilot \
  --steps 200 \
  --eval-every 50 \
  --batch-size 16 \
  --context 256
```

작동 확인 후 설정을 고정하고 본 학습을 실행합니다.

```bash
python scripts/train_char_lm.py \
  --data data/processed \
  --out runs/main \
  --steps 10000 \
  --eval-every 500 \
  --batch-size 32 \
  --grad-accum 2 \
  --context 256
```

학습 중단 후 **같은 출력 경로와 데이터·모델·학습 설정**으로 같은 명령을 다시 실행하면 `last.pt`에서 자동 재개합니다. `best.pt`는 validation loss가 이전 최고 기록보다 낮아졌을 때만 저장됩니다. 재개 시 최고 validation loss와 난수 상태도 복원하므로 나쁜 checkpoint가 `best.pt`를 덮어쓰지 않습니다. 데이터나 학습 설정이 달라지면 오류로 중단됩니다. 새 실험은 새 `--out` 경로로 시작하세요.

VS Code의 `Terminal → Run Task`에서 GPU 점검·전처리·파일럿·학습·평가 작업을 선택할 수 있습니다. 먼저 ZIP 복사와 전처리를 직접 완료하세요.

GPU가 보이지 않거나 OOM이 발생하면 `nvidia-smi`와 `python scripts/check_gpu.py`를 확인하고, 먼저 batch size를 줄인 뒤 gradient accumulation을 늘리세요. 학습 프로세스가 점유 중인 GPU를 임의로 종료하지 마세요.

오래 실행할 때는 SSH 연결이 끊겨도 학습이 유지되도록 `tmux`를 권장합니다.

```bash
tmux new -s ddakji
# 위 학습 명령 실행
# 분리: Ctrl-b, d / 재접속: tmux attach -t ddakji
```

## 5. 미학습 작품 평가

```bash
python scripts/evaluate_bpc.py \
  --data data/processed \
  --checkpoint runs/main/best.pt \
  --output runs/main/test_metrics.json
```

출력은 test 작품의 글자당 비트(bpc), 평가 문자 수, OOV 문자 수와 작품별 결과입니다. 낮은 bpc는 다음 글자 예측이 더 좋다는 뜻이지, 의미 이해나 역사적 해석 능력의 증거는 아닙니다.

현재 제공된 자동 평가는 SLM과 bigram의 bpc 비교입니다. 빈칸·문체·의미 질의응답 벤치마크는 [RESEARCH_METHOD.md](RESEARCH_METHOD.md)의 수작업 정답/검수 절차가 필요하며 자동 문항 생성은 포함하지 않았습니다.

비교 기준인 문자 bigram의 smoothing 값은 validation에서 선택한 뒤 test에 적용합니다.

```bash
python scripts/evaluate_bigram.py --data data/processed --split valid --alpha 0.1
python scripts/evaluate_bigram.py --data data/processed --split test --alpha 0.1 \
  --output runs/main/test_bigram.json
```

두 결과의 작품 단위 paired bootstrap 95% 신뢰구간을 계산합니다. 양수 차이는 SLM의 bpc가 bigram보다 낮다는 뜻입니다.

```bash
python scripts/compare_bpc.py \
  --slm runs/main/test_metrics.json \
  --baseline runs/main/test_bigram.json \
  --output runs/main/bpc_comparison.json
```

## 연구상 주의

- split은 무작위 문장/페이지가 아니라 작품 단위로 유지합니다. 동일 작품의 권본을 교차 split하지 않습니다.
- 원본 표기 보존과 페이지 표식 제거를 비교할 때는 데이터 처리 이외의 설정을 동일하게 둡니다.
- 모델 크기와 학습량을 정한 뒤 test 결과를 보고 바꾸지 않습니다. 실험 선택에는 validation split만 사용합니다.
- OpenAI/GPT 출력으로 학습 데이터를 만들거나 이를 SLM에 증류하는 기능은 포함하지 않았습니다. OpenAI API 계약에 모델 개발 관련 제한이 있을 수 있으므로, 연구용이라고 자동 허용된다고 가정하지 말고 적용 조건을 먼저 확인하세요.
- 자료별 권리와 배포 조건은 데이터셋 전체에 대해 별도로 확인하고, 원문이나 산출물을 공개할 때 해당 조건을 준수하세요.

연구 질문·가설·분석계획과 참고문헌은 [RESEARCH_METHOD.md](RESEARCH_METHOD.md)를 참고하세요.
