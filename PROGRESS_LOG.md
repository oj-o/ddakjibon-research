# 진행 로그

[scripts/git_progress.sh](scripts/git_progress.sh)가 한 시간마다 바뀐 것이 있으면 대기열 상태를 여기에 적고 커밋·푸시합니다. 자세한 사건은 [TIMELINE.md](TIMELINE.md), 연구 설계와 변경은 [EXPERIMENT_SLM.md](EXPERIMENT_SLM.md)에 있습니다.


## 2026-12-25 18:59

- 실행 중: `scripts/slm_select.py A3-r64 `
- 최근 완료:
  - ok scripts/slm_loser.py 
  - ok scripts/slm_select.py X-R3pua 
  - ok scripts/slm_unskip.py A3-r64 
- 바뀐 파일: 3개

## 2026-12-25 19:49

- 실행 중: `scripts/slm_select.py A3-r64 `
- 최근 완료:
  - ok scripts/slm_loser.py 
  - ok scripts/slm_select.py X-R3pua 
  - ok scripts/slm_unskip.py A3-r64 
- 바뀐 파일: 8개

## 2026-12-25 19:49

- 실행 중: `scripts/slm_select.py A3-r64 `
- 최근 완료:
  - ok scripts/slm_loser.py 
  - ok scripts/slm_select.py X-R3pua 
  - ok scripts/slm_unskip.py A3-r64 
- 바뀐 파일: 5개

## 2026-12-25 20:24

- 실행 중: `scripts/slm_select.py A4-top1-s2 `
- 최근 완료:
  - ok SLM_OFFLOAD=1 scripts/slm_select.py A3-r64 
  - ok scripts/slm_decide.py 
  - skipped scripts/slm_release.py 
- 바뀐 파일: 8개

## 2026-12-25 20:25

- 실행 중: `scripts/slm_select.py A4-top1-s2 `
- 최근 완료:
  - ok SLM_OFFLOAD=1 scripts/slm_select.py A3-r64 
  - ok scripts/slm_decide.py 
  - skipped scripts/slm_release.py 
- 바뀐 파일: 5개

## 2026-12-27 19:23

- 최근 완료:
  - ok SLM_OFFLOAD=1 scripts/slm_select.py B-f2-s3 
  - ok scripts/slm_select.py X-base-r64 
  - ok scripts/slm_select.py X-base-r64emb 
- 바뀐 파일: 7개

## 2026-12-27 21:03

- 실행 중: `scripts/slm_fix.py release `
- 최근 완료:
  - ok SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Cb-zero-base 
  - ok SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Cb-sft-slm 
  - ok SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Cb-sft-base 
- 바뀐 파일: 10개

## 2026-12-27 21:08

- 실행 중: `scripts/slm_distill.py Ca-sft-slm-gemma `
- 최근 완료:
  - ok PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_fix.py release 
  - ok PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_fix.py small 
  - ok PYTHONPATH=scripts scripts/slm_fix.py report 
- 바뀐 파일: 9개

## 2026-12-27 22:12

- 실행 중: `scripts/slm_distill.py Ca-sft-slm-qwen `
- 최근 완료:
  - ok SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-gemma 
  - ok SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
  - ok SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-gemma 
- 바뀐 파일: 6개

## 2026-12-27 22:37

- 실행 중: `scripts/slm_select.py F3-21b-d25 `
- 최근 완료:
  - ok SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
  - ok SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-gemma 
  - ok SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
- 바뀐 파일: 7개

## 2026-12-27 22:55

- 실행 중: `scripts/slm_select.py F3-21b-d25 `
- 최근 완료:
  - ok SLM_PREFILL=1 SLM_TAG=-prefill SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
  - ok SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-gemma 
  - ok SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
- 바뀐 파일: 16개

## 2026-12-28 13:13

- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F3-8b-d50 
  - ok SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-gemma 
  - ok SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
- 바뀐 파일: 7개

## 2026-12-28 13:38

- 실행 중: `scripts/slm_select.py F1-R1-s686 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F3-8b-d50 
  - ok SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-gemma 
  - ok SLM_EPOCHS=12 SLM_TAG=-ep12 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-qwen 
- 바뀐 파일: 18개

## 2026-12-28 16:31

- 최근 완료:
  - ok SLM_EPOCHS=6 SLM_TAG=-ep6 SLM_REL=runs/slm/small21 SLM_RUNS=data/slm/distill_runs_21b.jsonl PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_distill.py Ca-sft-slm-both 
  - ok PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_context.py f1 
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
- 바뀐 파일: 13개

## 2026-12-29 17:54

- 실행 중: `scripts/slm_select.py F7-21b-lr1e4-s2 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F3-8b-d50-s2 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F3-8b-d100-s2 
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
- 바뀐 파일: 14개

## 2026-12-29 22:06

- 실행 중: `scripts/slm_select.py F7-8b-lr1e4-s2 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F7-21b-lr4e4-s2 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F7-21b-lr1e4-s1 
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
- 바뀐 파일: 8개

## 2026-12-29 23:37

- 실행 중: `scripts/slm_select.py F7-8b-lr1e4-s2 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F7-21b-lr4e4-s2 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F7-21b-lr1e4-s1 
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
- 바뀐 파일: 10개

## 2026-12-30 16:13

- 실행 중: `scripts/slm_select.py F10-8b-lr1e4-s3 `
- 최근 완료:
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F9-8b-ext1-s2 
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
- 바뀐 파일: 10개

## 2026-12-31 13:22

- 실행 중: `scripts/slm_select.py F11-8b-lr1e4-f1-s1 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F10-8b-lr1e4-s1 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F10-8b-lr5e5-s2 
  - ok PYTHONPATH=scripts scripts/slm_auto_verdict.py 
- 바뀐 파일: 4개

## 2026-12-31 20:33

- 실행 중: `scripts/slm_efficiency.py decode `
- 최근 완료:
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_compute.py quant 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_efficiency.py train 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_efficiency.py infer 
- 바뀐 파일: 5개

## 2026-12-31 21:24

- 실행 중: `scripts/slm_select.py F11-8b-lr1e4-f3-s1 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_compile.py check --model 8B --device cuda 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_compile.py aoti --model 2.1B --device cuda 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_compile.py aoti --model 8B --device cuda 
- 바뀐 파일: 5개

## 2027-01-01 11:31

- 실행 중: `scripts/slm_select.py M2-8b-q4-s3 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F11-8b-lr1e4-f4-s1 
  - ok PYTHONPATH=scripts scripts/slm_rejudge.py 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_efficiency.py spec 
- 바뀐 파일: 8개

## 2027-01-01 13:49

- 최근 완료:
  - ok PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_eval.py release 
  - ok PYTHONPATH=scripts scripts/slm_eval_report.py 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_cognition.py run --smoke 
- 바뀐 파일: 5개

## 2027-01-01 13:56

- 실행 중: `scripts/slm_cognition.py run `
- 최근 완료:
  - ok PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_eval.py release 
  - ok PYTHONPATH=scripts scripts/slm_eval_report.py 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_cognition.py run --smoke 
- 바뀐 파일: 3개

## 2027-01-01 14:43

- 실행 중: `scripts/slm_cognition.py run `
- 최근 완료:
  - failed PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_cognition.py run 
  - ok PYTHONHASHSEED=0 PYTHONPATH=scripts scripts/slm_eval.py release 
  - ok PYTHONPATH=scripts scripts/slm_eval_report.py 
- 바뀐 파일: 4개

## 2027-01-01 15:03

- 실행 중: `scripts/slm_cognition.py run `
- 최근 완료:
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_cognition.py run 
  - ok PYTHONPATH=scripts scripts/slm_cognition.py report 
  - ok OMP_NUM_THREADS=8 PYTHONPATH=scripts scripts/slm_formula.py 
- 바뀐 파일: 4개

## 2027-01-01 15:24

- 최근 완료:
  - ok OMP_NUM_THREADS=8 PYTHONPATH=scripts scripts/slm_formula.py 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_cognition.py run 
  - ok PYTHONPATH=scripts scripts/slm_cognition.py report 
- 바뀐 파일: 3개

## 2027-01-01 17:24

- 실행 중: `scripts/slm_select.py F13-21b-f1-s1 `
- 최근 완료:
  - failed PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke 
  - failed PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_memorize.py 
- 바뀐 파일: 3개

## 2027-01-01 18:32

- 실행 중: `scripts/slm_select.py F13-21b-f2-s1 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F13-21b-f1-s1 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run --smoke 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze.py run 
- 바뀐 파일: 3개

## 2027-01-01 19:41

- 실행 중: `scripts/slm_select.py F13-21b-f3-s1 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F13-21b-f2-s1 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run --smoke 
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run 
- 바뀐 파일: 3개

## 2027-01-01 21:33

- 실행 중: `scripts/slm_cognition.py run `
- 최근 완료:
  - ok PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 scripts/slm_namecloze2.py run 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F13-21b-f3-s1 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F13-21b-f4-s1 
- 바뀐 파일: 3개

## 2027-01-03 04:14

- 실행 중: `scripts/slm_select.py F17-8b-seq1024-s2 `
- 최근 완료:
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F15-8b-attn-s3 
  - ok PYTHONPATH=scripts scripts/slm_rejudge.py 
  - ok PYTHONHASHSEED=0 scripts/slm_select.py F17-8b-seq1024-s1 
- 바뀐 파일: 3개
