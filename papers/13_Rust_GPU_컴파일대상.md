# Rust 코드는 GPU에서 같은 값을 내는가: 딱지본 언어모델과 통계 커널의 세 가지 GPU 컴파일 경로

*딱지본 디지털인문학 연작 ⑬ · 2026-12-24 · 가능성 검토*

## 초록

⑨는 딱지본 연구의 계산 시간 98%가 GPU에서 쓰였다고 보고했다. 그러면 Rust로 GPU 작업을 할 수 있는가? 세 경로로 실제로 해 보았다. ① Rust 딥러닝 스택 candle의 CUDA 백엔드로 ⑥의 글자 언어모델을 다시 구현했다. ② 직접 쓴 CUDA 커널을 nvcc로 컴파일해 Rust(cudarc)에서 불렀다. ③ WGSL 계산 셰이더를 wgpu(Vulkan)로 돌렸다. 기준은 미리 정했다. 기준 구현과 허용 오차 안에서 같고, 둘 이상의 경로가 동작하면 충족이다.
- **세 경로 모두 같은 값을 냈다.** candle의 시험 책 63권 BPC는 PyTorch와 2.9e-6 다르다(허용 1e-3). 300걸음 학습 손실은 걸음마다 2.7e-6 안에서 겹친다. CUDA 커널과 WGSL은 CPU Rust와 비트까지 같았다(부호 뒤집기 정확 p 40만 개 가운데 13개 예외, 기각률은 같음).
- **속도는 경로마다 반대다.** candle은 PyTorch보다 평가 2.2배, 학습 6.2배 느렸다. 직접 쓴 커널은 8스레드 CPU Rust보다 13~390배 빨랐다.
- **결정성:** candle 학습은 두 번 돌려 비트까지 같았다. PyTorch fp32 학습은 그렇지 않았다.
- **컴파일 경로가 가장 큰 마찰이었다.** 새 nvcc가 쓴 PTX를 옛 드라이버가 거부했다. 오류는 빌드가 아니라 실행 때 났다. Rust의 형 검사는 호스트와 커널 사이의 인자 경계에서 멈춘다.
- **판정: GPU 작업에서 Rust는 '도구'다.** 학습·추론의 주력은 PyTorch·vLLM에 두고, 통계 커널과 결정적 재계산만 Rust로 옆에 둔다.

## 1. 문제

GPU 계산을 다른 언어로 옮기자는 제안에는 두 질문이 숨어 있다. 하나는 같은 값이 나오는가다. 부동소수점 연산은 결합법칙이 성립하지 않는다(Goldberg 1991; Higham 2002). 더하는 순서, FMA 합치기, 수학 함수 라이브러리가 바뀌면 값도 바뀔 수 있다. 다른 하나는 얼마나 빠른가다. 그런데 이득은 바뀌는 부분의 비율에 묶인다(Amdahl 1967). ⑨는 이 연구에서 그 부분이 GPU라고 했다. 이 논문은 다음을 묻는다.
1. Rust에서 GPU로 가는 세 경로는 기준 구현(PyTorch, CPU Rust)과 같은 값을 내는가?
2. 얼마나 빠르며, 두 번 돌려도 같은가?
3. 각 경로는 어떻게 GPU 기계어가 되며, 어떤 잘못이 컴파일 때 잡히는가?
4. 그 결과 Rust는 이 연구의 GPU 작업에서 주력 언어인가, 옆에 두는 도구인가?

## 2. 방법론: 기준 구현 대조와 컴파일 경로 분석

**계보.** GPU 범용 계산은 CUDA의 스레드 묶음 모형에서 출발한다(Nickolls 외 2008). 딥러닝은 그 위에 PyTorch 같은 즉시 실행 스택을 쌓았다(Paszke 외 2019). 같은 계산을 두 구현으로 하고 결과를 맞추는 일은 수치 해석의 오래된 확인 방법이다(Higham 2002). 이 논문은 그 대조를 언어와 스택 사이에서 한다. Rust는 소유권으로 메모리 안전을 컴파일 때 검사하는 언어다(Matsakis & Klock 2014). 그 검사가 GPU 경계 너머까지 가는지를 본다.

**대상.**
- 언어모델: ⑥의 글자 언어모델(1,362만 변수, 폭 384, 6층, 6머리, 문맥 1,024). 첫 겹 기준 모델의 가중치를 safetensors로 바꿔 읽었다. 시험 책 63권(335만 자)을 ⑥의 창 나누기(보폭 256)로 평가했다. 학습은 같은 초기값과 미리 뽑은 같은 배치로 300걸음, AdamW와 학습률 일정은 원래 학습과 같다. 두 쪽 모두 fp32, dropout 0이다.
- 통계 커널: ⑧의 그룹 부트스트랩(Efron 1979; 243검정, B=10^5·10^7), 부호 뒤집기 검정(Fisher 1935; Good 2005)의 모의(20상황 × 2만 번)와 정확 검정(n≤32), 이본 창 1,832쌍의 Gotoh 정렬 점수(Gotoh 1982).
- 난수: ⑨와 같은 xoshiro256++(Blackman & Vigna 2021)와 Lemire(2019)의 구간 정수 뽑기를 CUDA로 그대로 옮겼다. 같은 난수열이면 CPU와 GPU의 반복값이 비트까지 같아야 한다.

**같음의 기준(미리 정함).** 언어모델은 BPC 차 1e-3 이하. 커널은 정수 결과가 완전히 같고, 실수 결과는 먼저 비트 단위로 본다. 다르면 까닭을 찾는다.

**컴파일 경로.** 경로마다 커널 원본, 컴파일 도구와 시점, 빌드 시간, 모듈을 올리는 시간을 적었다. 일부러 잘못을 넣어(형 오류, 모양 오류, 인자 순서, 커널 이름 오타 등) 그 잘못이 빌드 때, 실행 때, 아니면 끝내 잡히지 않는지 기록했다.

**자원 제한.** GPU 메모리 20 GB 이하. 다른 세션의 vLLM 프로세스는 건드리지 않았다. CPU는 8스레드 이하다.

## 3. 결과

### 3.1 같은 값인가

| 경로 | 대상 | 기준 | 차이 |
|---|---|---|---|
| ① candle | 시험 63권 평균 BPC | PyTorch fp32 4.493355 | candle 4.493358, 차 2.9e-6 (책별 최대 2.0e-5) |
| ① candle | 300걸음 학습 손실 | PyTorch | 걸음별 최대 2.7e-6, 끝 값 4.69175 같음 |
| ② CUDA | 그룹 부트스트랩 B=10^5 | CPU Rust, ⑨ 저장값 | 반복 2,430만 개 비트 같음, 구간·p 같음 |
| ② CUDA | 그룹 부트스트랩 B=10^7 | ⑨ 저장값 | 꼬리 수 243개, p, Holm p 모두 같음 |
| ② CUDA | 부호 뒤집기 모의 40만 번 | CPU Rust, ⑨ 저장값 | 몬테카를로 p 모두 같음. 정확 p 13개 다름. 기각률 20상황 모두 같음 |
| ② CUDA | 정확 검정 n=16~32 | 고정소수 정수로 센 정답 | GPU는 모두 정답. CPU 기준은 n=28, 32에서 1 모자람 |
| ② CUDA | Gotoh 1,832쌍 | CPU Rust | 모두 같음 |
| ③ WGSL | Gotoh 1,832쌍 | CPU Rust | 모두 같음 |

참고로 같은 PyTorch 안에서 fp32와 bf16 자동 혼합의 차이는 0.014비트였다. 언어를 바꾼 차이(3e-6)보다 4,800배 크다.

### 3.2 얼마나 빠른가

| 계산 | 기준 | Rust GPU | 배수 |
|---|---|---|---|
| BPC 평가 (fp32) | PyTorch 20.5 s | candle 44.8 s | 0.46배 |
| 학습 한 걸음 | PyTorch 0.054 s | candle 0.335 s | 0.16배 |
| 부트스트랩 B=10^5 (⑨의 묶음 10,000) | CPU 8스레드 0.44 s | 0.49 s | 0.9배 |
| 같은 것, 묶음 500 | 0.44 s | 0.017~0.034 s | 13~26배 |
| 부트스트랩 B=10^7 | 40.8 s | 2.85 s | 14배 |
| 부호 뒤집기 모의 | 21.8 s | 0.35 s | 62배 |
| 정확 검정 n=32 | 3.39 s (1스레드) | 0.026 s | 130배 |
| Gotoh, 쌍마다 한 스레드 | 0.55 s | CUDA 0.36 s, WGSL 0.21 s | 1.5~2.6배 |
| Gotoh, 쌍마다 한 워프(파면) | 0.55 s | 1.4 ms | 390배 |

- candle이 느린 것은 합친 주의 커널이 없어서다. 층마다 1,024×1,024 주의 행렬을 만든다. 배치를 통째로 학습하면 메모리가 29.5 GB였다(PyTorch 4.4 GB). 4창씩 나눠 9.0 GB로 다시 했다.
- 커널의 속도는 병렬의 단위가 정했다. ⑨의 난수열을 지키려고 묶음 10,000을 쓰면 스레드가 2,430개뿐이라 CPU보다 느렸다. 정렬도 쌍마다 한 스레드로는 1.5배였고, 워프가 한 쌍을 파면으로 나눠 맡자 390배가 되었다(Liu 외 2009가 쓴 방향과 같다).

### 3.3 두 번 돌려도 같은가

| | 두 번의 결과 |
|---|---|
| PyTorch fp32 학습 300걸음 | 다름(손실 차 최대 9.5e-7, 변수 해시 다름) |
| candle 학습 300걸음 | 비트까지 같음(통째 배치, 나눈 배치 모두) |
| CUDA 커널 | 같음(원자 연산은 정수 더하기에만 씀) |
| WGSL | 세 번 같음 |

### 3.4 컴파일 경로

| | ① candle | ② cudarc + nvcc | ③ wgpu + WGSL |
|---|---|---|---|
| 커널 | 상자에 든 .cu 12개(8,335줄) + cuBLAS | 직접 쓴 156줄, 커널 6개 | 직접 쓴 30줄 |
| 기계어가 되는 때 | 빌드 때 nvcc → PTX, 실행 때 드라이버 JIT | 빌드 때 nvcc → cubin(SASS) | 실행 때 naga → SPIR-V → 드라이버 (빌드 때 naga 검사 추가 가능) |
| 처음 빌드 / 고친 뒤 | 59.7 s / 0.78 s | 3.3 s / 0.91 s (.cu 고친 뒤 2.17 s) | 15.6 s / 0.50 s |
| 커널 컴파일 | 빌드에 포함 | 0.45 s | 2.6 ms(빌드 때) / 13 ms(실행 때) |
| Rust 코드 | 151줄 | 217줄 + build.rs 20줄 | 62줄 + build.rs 17줄 |
| 막힌 곳 | cudarc가 CUDA 13.5를 모름(빌드), PTX ISA 9.5를 드라이버가 거부(실행) | 없음(cubin). PTX라면 ①과 같음 | 없음. 표준 WGSL에 f64·i64가 없음 |

PTX 거부는 빌드에 쓴 도구(CUDA 13.5)가 드라이버(13.2)보다 새것이라 생겼다. 기계어(cubin)는 같은 큰판 안에서 호환되지만, PTX는 드라이버가 그 판을 알아야 한다. candle은 PTX만 만들어서 nvcc를 감싸 선언된 ISA만 9.2로 내려야 했다.

### 3.5 어떤 잘못이 언제 잡히나

| 잘못 | 빌드 때 | 실행 때 | 잡히지 않음 |
|---|---|---|---|
| 커널 안의 형 오류 | ② nvcc, ③ naga(build.rs) | ③ naga를 실행 때만 쓰면 | |
| 텐서 모양·형 | | ① 모두(행렬곱, 형 섞기, 범위, reshape) | |
| 모양은 맞고 뜻이 틀림(softmax 축) | | | ①②③ |
| 커널 인자의 수명 | ② rustc(E0597) | | |
| 커널 이름 오타 | | ② 함수 찾을 때 | |
| 호스트와 커널의 인자 형·순서 | | | ②: 순서를 바꾸면 조용히 틀린 값 |

Rust의 형 검사는 호스트 코드까지만 간다. ②의 커널 부르기는 바이트를 넘기는 `unsafe` 경계다. ①은 그 경계를 감추지만 모양 검사는 PyTorch처럼 실행 때다. 세 경로 가운데 커널 쪽 잘못을 가장 일찍 잡은 것은 ③이었다. 셰이더 언어 자체가 형을 엄격히 검사하고, 그 검사를 빌드로 옮길 수 있다.

## 4. 논의

- **같음은 쉽게 얻었다.** 두 딥러닝 스택이 같은 모형에서 3e-6 안에서 같았다. 이 연구의 언어모델 수치는 스택에 매여 있지 않다. 오히려 수 형식(fp32 대 bf16, 0.014비트)이 더 큰 변수다. 수 형식은 보고서에 적어야 할 실험 조건이다.
- **비트 단위 같음은 설계해야 얻는다.** 커널이 CPU와 비트까지 같았던 것은 더하는 순서, 난수열, 정수 원자 연산을 일부러 맞췄기 때문이다. nvcc의 기본 FMA 합치기와 수학 함수 라이브러리가 남은 차이를 만들었다(⑫에서 웹어셈블리와 네이티브 사이에 본 것과 같은 경계다).
- **기준 구현도 틀릴 수 있다.** 정확 검정에서 CPU 기준이 43억 번의 덧셈 동안 반올림을 쌓아 패턴 하나를 놓쳤다. 두 구현을 견주는 일은 새 구현만이 아니라 기준을 시험하기도 한다. 셋째 구현(정수)이 판정을 내렸다.
- **이득은 '더 큰 설계'에 있다.** 커널의 배수는 크지만 절대 시간은 몇십 초다. ⑨의 Amdahl 계산은 바뀌지 않는다. 대신 B=10^7, n=32 정확 검정, 모든 이본 쌍의 창 정렬처럼 전에는 아껴 쓰던 설계를 기본값으로 삼을 수 있다.
- **도구인가 주력인가.** GPU 시간의 대부분은 vLLM 추론(67 h)과 학습(26 h)이었다. candle은 값은 같지만 느리고, 합친 주의·bf16 자동 혼합·LoRA·큰 HF 모형을 다시 만들어야 한다. 그러므로 주력은 아니다. 직접 쓴 커널은 작고 빠르며 같은 값을 낸다. 그러나 커널 인자는 형 검사 밖이라 CPU 기준과 늘 맞춰 보아야 한다. 그러므로 **도구**다. 권고는 다음과 같다. 학습·추론은 PyTorch·vLLM, 통계 커널은 Rust+CUDA(cubin), 이식이 필요하면 WGSL+빌드 때 naga 검사, candle은 결정적 재계산으로 결과를 확인할 때.

## 5. 한계

- 언어모델은 한 모델, 300걸음만 견주었다. 긴 학습에서의 차이는 모른다.
- candle은 fp32만 했다. 연구 본문의 bf16 자동 혼합과는 견주지 못했다. tch-rs는 시도하지 않았다.
- vLLM 추론(이 연구 GPU 시간의 72%)에 해당하는 Rust 경로는 다루지 않았다.
- 속도는 한 기계에서 몇 번 잰 값이다. GPU를 다른 세션과 나눠 썼고, 커널 시간은 첫 실행에서 두 배까지 흔들렸다.
- 정확 p 차이 9건(FMA를 끈 뒤)의 원인이 수학 함수라는 것은 추정이다.
- WGSL은 정수 커널 하나만 했다. f64 커널은 이 장치의 확장 기능으로는 가능하지만 이식성을 잃는다.
- 측정 중 한 번 GPU 메모리 20 GB 한도를 넘겼다(29.5 GB, 약 3.5분).

## 자료와 코드

- 설계: [EXPERIMENT_RUST_LANG.md](../EXPERIMENT_RUST_LANG.md) L6. 보고서: [RESULTS_RUST_LANG_C6.md](../RESULTS_RUST_LANG_C6.md)
- Rust: [rust_lang_study/c6/](../rust_lang_study/c6/) (`lm` candle, `kern` CUDA 커널과 `kernels/c6.cu`, `wg` wgpu와 `shaders/gotoh.wgsl`, `tools/nvcc-ptx92`)
- Python 도구: [scripts/rl_c6_prep.py](../scripts/rl_c6_prep.py)(입력과 PyTorch 기준), [scripts/rl_c6_align.py](../scripts/rl_c6_align.py)(정렬 창), [scripts/rl_c6_compare.py](../scripts/rl_c6_compare.py)(대조)
- 원자료: `data/rl/c6_*.json`, 요약 [data/rl/c6_summary.json](../data/rl/c6_summary.json)
- 관련: ⑥ [06_딱지본언어모델_실험방법론.md](06_딱지본언어모델_실험방법론.md), ⑨ [09_Rust_성능평가와방법론.md](09_Rust_성능평가와방법론.md), ⑫ [12_Rust_재현빌드와실행되는논문.md](12_Rust_재현빌드와실행되는논문.md)

## 참고문헌

- Amdahl, G. M. (1967). Validity of the single processor approach to achieving large scale computing capabilities. In *AFIPS Conference Proceedings*, 30, 483–485.
- Blackman, D., & Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4), 1–32.
- Efron, B. (1979). Bootstrap methods: Another look at the jackknife. *The Annals of Statistics*, 7(1), 1–26.
- Fisher, R. A. (1935). *The Design of Experiments*. Oliver and Boyd.
- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48.
- Good, P. (2005). *Permutation, Parametric, and Bootstrap Tests of Hypotheses* (3rd ed.). Springer.
- Gotoh, O. (1982). An improved algorithm for matching biological sequences. *Journal of Molecular Biology*, 162(3), 705–708.
- Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM.
- Lemire, D. (2019). Fast random integer generation in an interval. *ACM Transactions on Modeling and Computer Simulation*, 29(1), 1–12.
- Liu, Y., Maskell, D. L., & Schmidt, B. (2009). CUDASW++: Optimizing Smith-Waterman sequence database searches for CUDA-enabled graphics processing units. *BMC Research Notes*, 2, 73.
- Matsakis, N. D., & Klock, F. S. (2014). The Rust language. *ACM SIGAda Ada Letters*, 34(3), 103–104.
- Nickolls, J., Buck, I., Garland, M., & Skadron, K. (2008). Scalable parallel programming with CUDA. *ACM Queue*, 6(2), 40–53.
- Paszke, A., Gross, S., Massa, F., 외 (2019). PyTorch: An imperative style, high-performance deep learning library. In *Advances in Neural Information Processing Systems 32*.
