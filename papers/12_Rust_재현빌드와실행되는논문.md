# 컴파일 산출물은 재현의 매체가 될 수 있는가: 딱지본 분석 커널의 재현 빌드, 웹어셈블리, 실행되는 논문

*딱지본 디지털인문학 연작 ⑫ · 2026-12-24 · 가능성 검토*

## 초록

딱지본 연구(①~⑨)의 분석 커널 세 개를 Rust로 컴파일해, 컴파일 산출물이 재현과 보관의 매체가 될 수 있는지 검토했다. 커널은 묶음 부트스트랩과 홀름 보정(⑧), Fitch 최대 절약과 부트스트랩 지지도(④), 표기 평탄화(③④)다. 세 가지를 물었다. 같은 소스에서 비트 단위로 같은 바이너리가 나오는가? 웹어셈블리(wasm)로 옮겨도 같은 값이 나오는가? 독자가 논문의 수치를 브라우저에서 다시 계산할 수 있는가?
- **바이너리는 재현된다.** 기본 release 설정에서 경로, 시각, 작업 수, `SOURCE_DATE_EPOCH`, 시간대, 언어 설정을 바꾸어도 네이티브와 wasm의 SHA-256이 같았다. 디버그 정보와 따로 받은 의존 상자는 경로를 바이너리에 남겼고, `--remap-path-prefix`로 고쳐졌다. `--target`을 적었는지, 의존 상자를 vendor로 보관했는지는 해시를 바꾸었다. 빌드 명령과 보관 방식도 재현 단위의 일부다.
- **값은 비트 단위로 같다.** 네이티브와 wasm의 출력 바이트가 같았다. 원래 Python 분석과도 같았다. 부트스트랩 241개 검정의 차·구간·p, 홀름 p 240개, '두 모델 모두' 판정 120개, 계보 지지도 300/299/300, 평탄화 1,280만 음절이 모두 맞았다. 이를 위해 numpy의 난수 생성기, 더하기 순서, 백분위 보간을 그대로 옮겼다.
- **부동소수점의 경계가 보였다.** 사칙연산, 제곱근, fma는 대상마다 같았다. 초월 함수는 대상마다 다른 수학 라이브러리를 써서 입력의 0.04~7%에서 1 ulp 달랐다. 같은 라이브러리를 양쪽에 쓰면 대상끼리는 같아지지만 Python과는 달라진다.
- **실행되는 논문 시제품.** 741 KB의 HTML 한 파일이 원고 ⑧의 표 60개 항목과 원고 ④의 계보 지지도를 네트워크 없이 다시 계산한다. 60개 항목 모두 원고 수치와 같았다. 재표집 횟수를 바꾸면 문턱 근처의 판정이 오가는 것이 독자에게 보인다.
- **판정: Rust는 도구로 쓴다.** 컴파일 산출물은 분석의 마지막 단계를 작고 확실하게 보관한다. 그러나 기준 구현은 Python이고, 입력을 만든 GPU 단계는 옮길 수 없다.

## 1. 문제

계산 인문학의 재현은 보통 "코드와 자료를 공개한다"로 말해진다. 그러나 같은 코드가 같은 답을 내려면 실행 환경까지 같아야 한다(Collberg & Proebsting 2016). 이 연작의 Python 환경은 패키지 85개, 7.97 GB다. 몇 년 뒤 이 환경을 그대로 되살리기는 어렵다. 앞선 연구 ⑨는 Rust가 속도로는 연구를 거의 앞당기지 못함을 보였다. 이 논문은 다른 쪽을 본다. 컴파일된 산출물, 곧 작은 실행 파일과 wasm 모듈이 재현의 매체가 될 수 있는가? 세 물음에 답한다.

1. 같은 소스를 다른 곳, 다른 때에 빌드하면 비트 단위로 같은 산출물이 나오는가? 아니면 무엇을 고정해야 하는가?
2. 같은 커널을 wasm으로 옮겨도 네이티브와, 또 원래 Python과 같은 값이 나오는가? 부동소수점은 어디서 갈라지는가?
3. 독자가 논문의 수치를 브라우저에서 다시 계산하는 '실행되는 논문'은 이 연작에서 가능한가? 무엇을 보장하고 무엇을 못 하는가?

## 2. 방법론: 재현 빌드, 계산 재현, 실행되는 논문

- **계보 1: 재현 가능한 연구.** Claerbout와 Karrenbach(1992)는 논문의 그림을 다시 만드는 명령을 논문과 함께 내자고 했다. Buckheit와 Donoho(1995)는 "논문은 광고이고, 학문 자체는 그림을 만든 소프트웨어 환경 전체"라고 정리했다. Peng(2011)은 출판에서 완전 복제까지의 재현 스펙트럼을 제시했다. 이 논문의 실행되는 논문은 그 스펙트럼에서 '코드와 자료를 함께 내고, 실행할 수 있게 함'에 해당한다. 문서와 계산을 한 몸으로 엮는 생각은 문학적 프로그래밍(Knuth 1984)에 닿는다.
- **계보 2: 재현 빌드.** 재현 빌드는 같은 소스에서 비트 단위로 같은 산출물이 나오게 하는 소프트웨어 공급망의 실천이다(Lamb & Zacchiroli 2022). 흔한 원인은 시각, 경로, 순서, 빌드 식별자다. 이 논문은 그 점검 목록을 분석 커널에 적용했다. 컨테이너로 환경을 통째로 보관하는 방법(Boettiger 2015)과는 다르다. 컨테이너는 환경을 얼리고, 재현 빌드는 산출물을 확인할 수 있게 한다.
- **계보 3: 웹어셈블리와 부동소수점.** wasm은 브라우저에서 돌아가는 이식 가능한 저수준 형식이다(Haas et al. 2017). 연산의 의미가 명세로 정해져 있다. 부동소수점의 함정(Goldberg 1991; Monniaux 2008)은 네 가지를 보았다. 곱셈과 덧셈의 융합(fma), 초월 함수의 라이브러리 차이, NaN의 비트, 정수 크기다. 기준은 IEEE 754(IEEE 2019)다.
- **설계.**
  - 커널: Rust 상자 하나(의존 없음, 선택 기능만 `libm`). 네이티브 CLI와 wasm 내보내기가 같은 함수를 부른다.
  - 비트 일치의 조건: numpy의 PCG64(O'Neill 2014), `Generator.integers`의 Lemire 방법(Lemire 2019)과 호출 사이에 이어지는 32비트 버퍼, `SeedSequence`, 쌍별 합, `percentile`의 양면 보간을 옮겼다. 묶음 부트스트랩은 원래 분석의 난수 상태에서 시작한다. 계보 부트스트랩(Fitch 1971; Felsenstein 1985)은 시드 0~299에서 시작한다. 홀름 보정(Holm 1979)은 원본처럼 반올림한 p로 한다.
  - 재현 빌드: 설정 10가지를 두 번씩 깨끗한 상태에서 빌드했다. 두 번째는 다른 경로, 약 2분 뒤, 다른 작업 수와 환경 변수로 했다. 해시가 다르면 바이트와 기호표를 견주어 원인을 찾았다.
  - 미리 정한 판정 기준: "두 번 빌드한 해시가 같고, wasm 실행 결과가 네이티브와 같으면 충족"(`EXPERIMENT_RUST_LANG.md`).
  - 조건: CPU만, 8스레드 이하. 원래 결과 파일은 고치지 않았다. 실행되는 논문에는 파생 수치만 넣었다. 소설 본문은 넣지 않았다.

## 3. 결과

### 3.1 재현 빌드

| 설정 | 네이티브 | wasm | 다른 까닭 | 고친 방법 |
|---|---|---|---|---|
| 기본 release | 같음 | 같음 | — | 필요 없음 |
| crates.io의 의존 상자(`libm`) | 같음 | 같음 | — | — |
| 같은 상자, `CARGO_HOME`이 다름 | 다름 | 같음 | 등록소 경로가 LLVM 지역 기호의 접미사에 섞임 | `--remap-path-prefix` |
| 디버그 정보 켬 | 다름 | 다름 | 작업 경로가 DWARF에 들어감 | `--remap-path-prefix` |
| `codegen-units=1`, LTO·strip·abort, `target-cpu=native` | 같음 | 같음 | — | — |
| 도구 사슬 `stable` 대 고정 1.97.1 | 같음 | 같음 | — | — |
| `--target` 없이 빌드 | 다름(기본과) | 같음 | cargo가 호스트 빌드와 대상 지정 빌드를 다른 단위로 셈 | 빌드 명령을 고정 |
| vendor 보관본, 오프라인 | 보관본끼리 같음, 온라인과 다름 | 같음 | 상자 출처(등록소 대 디렉터리)가 식별 해시에 들어감 | 보관 방식을 고정 |

- 시각, 시간대, 언어 설정, 작업 수는 아무 영향이 없었다. rustc와 cargo는 시각을 넣지 않는다.
- 바이트가 다른 변형에서도 커널 출력은 모두 같았다.
- 크기: 네이티브 0.42~0.62 MB, wasm 0.11~0.13 MB(디버그 정보를 켜면 6.1 MB와 2.8 MB). 깨끗한 빌드 시간은 0.4~2.7초였다.

### 3.2 값의 일치

| 커널 | 비교 항목 | 네이티브 | wasm |
|---|---|---|---|
| 묶음 부트스트랩(B = 2,000) | 반올림 전 차·구간·p가 Python과 비트 단위로 같은 검정 | 241 / 241 | 241 / 241 |
| | 원고 표의 홀름 p / 판정 | 240 / 240, 120 / 120 | 240 / 240, 120 / 120 |
| Fitch(6본, 3,776자리, 나무 105개) | 길이 5,140, 동률 1, 지지 300 / 299 / 300 | 같음 | 같음 |
| 평탄화(306권, 1,641만 자) | 출력 해시 | 같음 | 같음 |

- ⑨의 같은 계산은 최대 오차 1.1e-16이었다. numpy의 더하기 순서를 따르지 않았기 때문이다. 이번에는 0이다.
- 처음 만든 난수 모형은 틀렸다. numpy의 32비트 버퍼가 호출마다 새로 시작한다고 보았지만, 실제로는 생성기 상태에 남아 이어진다. 원본 라이브러리의 문서화되지 않은 세부가 비트 일치를 좌우했다.

### 3.3 속도(부수 측정)

| 커널 | Python 원본 | 네이티브 | wasm(Node 18) | wasm / 네이티브 |
|---|---|---|---|---|
| 묶음 부트스트랩 241개 | 2.3초 | 0.128초 | 0.254초 | 1.98 |
| Fitch + 부트스트랩 300번 | 2.7초 | 1.19초 | 1.44초 | 1.21 |
| 평탄화 306권 | 10.1초 | 0.127초 | 0.141초 | 1.10 |

### 3.4 부동소수점

입력 5,000개에서 비트가 다른 결과의 수.

| 함수 | 네이티브 대 wasm | 네이티브 대 Python | 같은 `libm`을 양쪽에 쓸 때 |
|---|---|---|---|
| exp, ln, sin, cos, tan, atan, pow | 141~353 (모두 1 ulp) | 0 | 0 |
| ln_1p | 2 | 0 | 0 |
| sqrt, fma, x·x−1 | 0 | 0 | 0 (음수의 sqrt만 NaN 부호 비트가 다름) |

- 차이의 원인은 컴파일러가 아니라 수학 라이브러리다. 네이티브는 glibc를, `wasm32-unknown-unknown`은 Rust로 옮긴 libm을 쓴다.
- Rust는 `a*b+c`를 몰래 fma로 바꾸지 않았다. `target-cpu=native`에서도 결과가 같았다.
- wasm 명세는 NaN의 부호와 내용을 정하지 않는다. NaN을 비트로 비교하면 안 된다.

### 3.5 보관

| 보관할 것 | 크기 |
|---|---|
| 소스, 잠금 파일, vendor 상자(tar.xz) | 144 KB |
| wasm 모듈 / 네이티브 실행 파일 | 128 KB / 607 KB |
| Rust 도구 사슬 1.97.1(공식 서버에서 판 번호로 받음) | 718 MB |
| 이 연작의 Python venv(torch 포함) | 7.97 GB, 41,997개 파일 |

- `Cargo.lock`은 의존 상자의 판과 검사합을 고정한다. 상자를 어디서 받았는지와 빌드 명령은 고정하지 않는다. 도구 사슬은 `rust-toolchain.toml`이 고정한다.

### 3.6 실행되는 논문

| 시험(Node, 페이지 안의 스크립트를 그대로 실행) | 결과 |
|---|---|
| 원고 ⑧ 표 60개 항목(B = 2,000) | 60 / 60 같음, 판정 10개, 0.18초 |
| 재표집 10만 번 | 판정 11개(고관·벼슬 추가, ⑨와 같음), 8.5초 |
| 재표집 2만 번 | 판정 12개(해치는 편의 여성 비율이 문턱을 넘음), 1.8초 |
| 원고 ④ 계보 지지도 | 300 / 299 / 300, 1.5초 |
| 바깥 연결 | 0개 |

- 원래 코드의 작은 함정도 드러났다. 홀름 보정 전에 p를 넷째 자리로 반올림하므로, 재표집을 크게 늘리면 p = 0.00001이 0이 된다. 2,000번에서는 해가 없다.

## 4. 논의

- **재현의 단위가 넓어진다.** 소스만으로는 부족했다. 잠금 파일, 도구 사슬 판, 빌드 명령(`--target`), 의존 상자의 출처(등록소 대 vendor), 경로 다시 쓰기 설정이 모두 결과 해시에 들어갔다. 이것들을 결과 파일에 적어야 한다. 그러면 독자는 "같은 바이너리인가"를 해시 하나로 확인할 수 있다. 환경을 통째로 얼리는 컨테이너와 달리, 확인 가능한 작은 산출물이 남는다.
- **비트 일치는 의미의 이식이다.** 같은 값을 얻으려면 numpy가 무엇을 어떤 순서로 하는지를 옮겨야 했다. 재현을 주장하려면 기준 구현을 정하고, 그 의미(난수열, 더하기 순서, 보간식)를 문서로 고정해야 한다. 이 연작의 기준은 Python이다.
- **산술은 이식되고, 수학 라이브러리는 이식되지 않는다.** 이번 커널은 합, 나눗셈, 비교만 써서 모든 대상에서 같았다. 로그·지수를 쓰는 분석(로지스틱 회귀, 엔트로피)은 미리 허용 오차를 정하거나, 모든 대상에 같은 라이브러리를 써야 한다. 후자는 Python과의 일치를 포기하는 선택이다.
- **실행되는 논문이 바꾸는 것(가설).** 독자는 수치를 받아들이는 사람에서 조건을 바꾸어 보는 사람이 된다. 재표집 횟수를 바꾸자 문턱 근처의 판정이 오갔다. 원고 ⑧이 "'확인 안 됨'은 '2,000번으로는 확인되지 않음'으로 읽어야 한다"고 적은 경고를 독자가 직접 겪는다. 인문학 논증에서 수치의 지위를 바꿀 수 있다는 가설이다. 독자 연구로 확인하지는 않았다.
- **도구로 쓸까, 주력으로 쓸까.** 이 갈래의 증거는 '도구'를 가리킨다. 산출물의 재현성, 크기, 이식성은 Rust에 유리했다. 그러나 (1) 기준 구현은 Python이고 Rust는 그 의미를 따라간다. (2) 입력을 만든 모델 판독과 이문 대조는 GPU와 긴 Python 전처리의 산물이라 wasm으로 옮길 수 없다. (3) 커널은 각 분석의 마지막 단계(289줄)뿐이다. 권하는 자리는 이렇다. 분석은 Python으로 하고, 원고에 들어가는 최종 통계 단계만 Rust로 '얼려' 네이티브와 wasm으로 함께 낸다. 커널마다 Python과의 비트 일치 시험을 둔다.

## 5. 한계

- 두 번째 빌드는 약 2분 뒤(작업 사본은 7분 뒤)였다. 다른 기계, 운영체제, 링커 판에서는 빌드하지 않았다.
- 서로 다른 rustc 판끼리는 비교하지 않았다(`stable`과 1.97.1은 같은 배포본이다).
- wasm은 Node 18(V8, x86-64)에서만 돌렸다. 다른 엔진과 ARM 기계는 시험하지 않았다.
- 실행되는 논문은 실제 브라우저의 화면에서 시험하지 않았다. 계산 부분만 Node에서 시험했다.
- Python 환경 자체의 재현성과 Docker 보관은 재지 않았다.
- 부트스트랩 입력에는 원래 분석의 난수 상태가 들어 있다. 처음부터 다시 계산하려면 원래 분석의 앞부분까지 옮겨야 한다.
- 손으로 더한 두 검정(`people.json["extra"]`)은 비교에 넣지 않았다.
- 가능성 검토다. 해석적 주장은 가설이다.

## 자료와 코드

- 설계: [EXPERIMENT_RUST_LANG.md](../EXPERIMENT_RUST_LANG.md). 보고서: [RESULTS_RUST_LANG_C5.md](../RESULTS_RUST_LANG_C5.md). 앞선 연구: [RESULTS_RUST.md](../RESULTS_RUST.md), [RESULTS_RUST_METHODS.md](../RESULTS_RUST_METHODS.md)
- Rust 상자: [rust_lang_study/c5/](../rust_lang_study/c5/)(`cargo build --release --locked --target x86_64-unknown-linux-gnu`, `--target wasm32-unknown-unknown --lib`)
- 도구: [scripts/rl_c5_export.py](../scripts/rl_c5_export.py), [rl_c5_build.py](../scripts/rl_c5_build.py), [rl_c5_check.py](../scripts/rl_c5_check.py), [rl_c5_archive.py](../scripts/rl_c5_archive.py), [rl_c5_paper.py](../scripts/rl_c5_paper.py)
- 원자료: [data/rl/](../data/rl/)`c5_*.json`
- 실행되는 논문: [output/rl_executable_paper.html](../output/rl_executable_paper.html)

## 참고문헌

- Boettiger, C. (2015). An introduction to Docker for reproducible research. *ACM SIGOPS Operating Systems Review*, 49(1), 71–79.
- Buckheit, J. B., & Donoho, D. L. (1995). WaveLab and reproducible research. In A. Antoniadis & G. Oppenheim (Eds.), *Wavelets and Statistics* (Lecture Notes in Statistics 103, pp. 55–81). Springer.
- Claerbout, J. F., & Karrenbach, M. (1992). Electronic documents give reproducible research a new meaning. In *SEG Technical Program Expanded Abstracts 1992* (pp. 601–604). Society of Exploration Geophysicists.
- Collberg, C., & Proebsting, T. A. (2016). Repeatability in computer systems research. *Communications of the ACM*, 59(3), 62–69.
- Felsenstein, J. (1985). Confidence limits on phylogenies: An approach using the bootstrap. *Evolution*, 39(4), 783–791.
- Fitch, W. M. (1971). Toward defining the course of evolution: Minimum change for a specific tree topology. *Systematic Zoology*, 20(4), 406–416.
- Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing Surveys*, 23(1), 5–48.
- Haas, A., Rossberg, A., Schuff, D. L., Titzer, B. L., Holman, M., Gohman, D., Wagner, L., Zakai, A., & Bastien, J. F. (2017). Bringing the web up to speed with WebAssembly. In *Proceedings of the 38th ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI)* (pp. 185–200).
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- IEEE. (2019). *IEEE Standard for Floating-Point Arithmetic* (IEEE Std 754-2019).
- Knuth, D. E. (1984). Literate programming. *The Computer Journal*, 27(2), 97–111.
- Lamb, C., & Zacchiroli, S. (2022). Reproducible builds: Increasing the integrity of software supply chains. *IEEE Software*, 39(2), 62–70.
- Lemire, D. (2019). Fast random integer generation in an interval. *ACM Transactions on Modeling and Computer Simulation*, 29(1), 3:1–3:12.
- Monniaux, D. (2008). The pitfalls of verifying floating-point computations. *ACM Transactions on Programming Languages and Systems*, 30(3), 12:1–12:41.
- O'Neill, M. E. (2014). *PCG: A family of simple fast space-efficient statistically good algorithms for random number generation* (Technical Report HMC-CS-2014-0905). Harvey Mudd College.
- Peng, R. D. (2011). Reproducible research in computational science. *Science*, 334(6060), 1226–1227.
