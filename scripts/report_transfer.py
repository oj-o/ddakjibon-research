#!/usr/bin/env python3
"""Write RESULTS_GENRE_TRANSFER.md from the result files; missing parts are reported as missing."""
import argparse
import json
from datetime import datetime
from pathlib import Path

NAMES = {"scratch": "추리만으로 처음부터(scratch)", "zero_shot": "사전학습만(zero-shot)",
         "adapt_mystery": "사전학습+추리 적응", "adapt_control": "사전학습+비추리 적응",
         "ngram_mystery": "n-gram(추리만)", "ngram_pretrain": "n-gram(사전학습 자료)",
         "ngram_pooled": "n-gram(둘 다)"}


def interval(ci, scale=1, digits=4):
    return f"[{ci[0] * scale:+.{digits}f}, {ci[1] * scale:+.{digits}f}]"


def main_part(a):
    c, t = a["conditions"], a["contrasts"]
    p1, p2 = t["primary1_scratch_minus_adapt_mystery"], t["primary2_genre_specificity"]

    def verdict(test, up, down):
        if test["p_holm"] < 0.05:
            return up if test["mean"] > 0 else down
        return "이 표본에서는 통계적으로 확인되지 않았다. 효과가 없다는 증거는 아니다"

    out = ["## 1. 주요 결과", "",
           f"- **RQ1 (사전학습의 가치):** 추리 시험작에서 사전학습+추리 적응 모델은 scratch보다 평균 {p1['mean']:.3f} BPC 낮았다"
           f" (95% CI {interval(p1['ci'], digits=3)}, Holm 보정 p={p1['p_holm']:.4f}, {p1['positive_works']}/9작품). 판정: "
           + verdict(p1, "사전학습 후 적응이 유리하다", "scratch가 유리하다") + ".",
           f"- **RQ2 (장르 특이성):** 같은 장르로 적응한 쪽의 이득은 평균 {p2['mean']:+.4f} BPC였다"
           f" (95% CI {interval(p2['ci'])}, Holm 보정 p={p2['p_holm']:.4f}, {p2['positive_works']}/9작품). 판정: "
           + verdict(p2, "같은 장르 적응이 유리하다", "다른 장르 적응이 오히려 유리하다") + ".", "",
           "### 추리 시험작 평균 BPC (낮을수록 좋음)", "", "| 조건 | 평균 | 95% CI | seed 간 SD |", "|---|---:|---|---:|"]
    for key in sorted((k for k in c if k.endswith("/mystery")), key=lambda k: c[k]["mean_bpc"]):
        v = c[key]
        sd = f"{v['seed_sd']:.4f}" if "seed_sd" in v else "–"
        out.append(f"| {NAMES[key.split('/')[0]]} | {v['mean_bpc']:.4f} | [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] | {sd} |")
    cols = ["scratch", "ngram_pooled", "zero_shot", "adapt_mystery", "adapt_control"]
    out += ["", "### 작품별 BPC", "", "| 추리 시험작 | 짝지은 비추리 작품 | " + " | ".join(NAMES[x] for x in cols) + " |",
            "|---|---|" + "---:|" * len(cols)]
    for i, (m, ctrl) in enumerate(a["works"]):
        out.append(f"| {m} | {ctrl} | " + " | ".join(f"{c[x + '/mystery']['by_work'][i]:.3f}" for x in cols) + " |")
    labels = {"specificity_on_mystery_works": "추리 시험작: 비추리 적응 − 추리 적응",
              "specificity_on_control_works": "비추리 시험작: 추리 적응 − 비추리 적응",
              "zero_shot_minus_adapt_mystery": "추리 시험작: zero-shot − 추리 적응",
              "zero_shot_minus_adapt_control_on_mystery": "추리 시험작: zero-shot − 비추리 적응",
              "zero_shot_minus_adapt_control_on_control": "비추리 시험작: zero-shot − 비추리 적응",
              "scratch_minus_zero_shot": "추리 시험작: scratch − zero-shot",
              "ngram_mystery_minus_scratch": "추리 시험작: n-gram(추리만) − scratch",
              "ngram_pooled_minus_adapt_mystery": "추리 시험작: n-gram(둘 다) − 추리 적응"}
    out += ["", "### 탐색적 비교 (p값 보정 없음, 양수면 뒤쪽 조건이 좋음)", "", "| 비교 | 평균 차이 | 95% CI | p | 양수 작품 |", "|---|---:|---|---:|---:|"]
    out += [f"| {label} | {t[k]['mean']:+.4f} | {interval(t[k]['ci'])} | {t[k]['p']:.4f} | {t[k]['positive_works']}/9 |" for k, label in labels.items()]
    s = a["selected"]
    out += ["", "검증으로 선택된 적응 설정:", ""]
    out += [f"- {NAMES[k]}: 학습률 {s[k]['lr']}, 중단 step {s[k]['steps']}" for k in ("adapt_mystery", "adapt_control")]
    return out


def sensitivity_part(s):
    out = ["## 2. 민감도 실험 (탐색적)", "",
           "seed 1의 중간 결과를 본 뒤 설계했다. p값은 보정하지 않았고, 여러 설정 중 좋은 것만 골라 결론으로 삼으면 안 된다.", "",
           "| 설정 | 장르 특이성 | 95% CI | p | 추리 적응 이득(zero-shot 대비) | 비추리 적응 이득(zero-shot 대비) |", "|---|---:|---|---:|---:|---:|"]
    for k, v in [*s["fixed_dose"].items(), ("검증으로 선택", s["validation_selected"])]:
        g = v["specificity"]
        out.append(f"| {k} | {g['mean']:+.4f} | {interval(g['ci'])} | {g['p_uncorrected']:.3f} | "
                   f"{v['gain_adapt_mystery']['mean']:+.4f} | {v['gain_adapt_control']['mean']:+.4f} |")
    return out + ["", f"검증으로 선택된 설정의 분포: {s['validation_selected_choices']}", "", "이득은 모두 추리 시험작 기준이며 양수가 좋다."]


def benchmark_part(b):
    q, g, v = b["continuation_choice"], b["generation"], b["speed"]
    out = ["## 3. 벤치마크", "", "### 이어질 글 고르기 (4지선다, 무작위 25%)", "",
           f"미학습 추리 작품마다 {q['items_per_work']}문항. 자동 생성했고 사람이 검수하지 않았다. 국소적 연결성을 재며 의미 이해를 재지 않는다.", "",
           "| 조건 | 정답률 | 95% CI |", "|---|---:|---|"]
    for k, r in sorted(q["conditions"].items(), key=lambda x: -x[1]["accuracy"]):
        out.append(f"| {NAMES[k]} | {100 * r['accuracy']:.1f}% | [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}] |")
    out += ["", "| 비교 | 차이(%p) | 95% CI | p(보정 없음) |", "|---|---:|---|---:|"]
    for k, r in q["contrasts"].items():
        a, c = k.split(" - ")
        out.append(f"| {NAMES[a]} − {NAMES[c]} | {100 * r['mean']:+.1f} | {interval(r['ci'], 100, 1)} | {r['p_uncorrected']:.4f} |")
    kinds = {"hangul": "한글", "pua": "PUA(옛한글 등)", "hanja": "한자", "space": "공백", "digit": "숫자", "other": "기타"}
    models = [k for k in ("zero_shot", "adapt_mystery", "adapt_control", "scratch") if k in g]
    out += ["", "### 생성문 (seed 1, temperature 0.8, top-k 50)", "", "| 조건 | " + " | ".join(kinds.values()) + " | 10자 복제율 | 20자 복제율 |",
            "|---|" + "---:|" * (len(kinds) + 2)]
    rows = [("실제 시험작 원문", g["reference_heldout_profile"], g["heldout_real_text_10gram_in_pretrain"], g["heldout_real_text_20gram_in_pretrain"])]
    rows += [(NAMES[k], g[k]["profile"], g[k]["copied_10gram_pretrain"], g[k]["copied_20gram_pretrain"]) for k in models]
    out += [f"| {name} | " + " | ".join(f"{100 * p[k]:.1f}%" for k in kinds) + f" | {100 * x:.2f}% | {100 * y:.2f}% |" for name, p, x, y in rows]
    out += ["", "복제율은 사전학습 원문에 그대로 나오는 n자 구간의 비율이다.", "", "### 속도와 크기", "", f"- 장치: {v['device']} (다른 프로세스와 공유한 상태로 측정)",
            f"- 파라미터: {v['parameters']:,}개", f"- 채점: {v['scoring_chars_per_s']:,.0f}자/초",
            f"- 생성: {v['generation_chars_per_s_batch1']:,.0f}자/초(1개씩), {v['generation_chars_per_s_batch64']:,.0f}자/초(64개 동시)",
            f"- 학습: {v['train_steps_per_s_batch64']:.1f} step/초, 최대 메모리 {v['peak_training_mib']:,.0f} MiB", "", "## 4. 검증", "",
            "기록된 설정으로 다시 학습한 모델과 원래 기록의 BPC 차이:", "", "| 조건 | 횟수 | 평균 차이 | 최대 차이 |", "|---|---:|---:|---:|"]
    out += [f"| {NAMES[k]} | {r['runs']} | {r['mean']:.5f} | {r['max']:.5f} |" for k, r in b["reproducibility_abs_bpc_gap"].items()]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=Path("runs/transfer"))
    parser.add_argument("--output", type=Path, default=Path("RESULTS_GENRE_TRANSFER.md"))
    args = parser.parse_args()
    out = ["# 추리 딱지본 장르 적응 실험 결과", "", f"자동 생성: {datetime.now():%Y-%m-%d %H:%M}. 설계와 주요 비교는 결과를 보기 전에 "
           "[EXPERIMENT_GENRE_TRANSFER.md](EXPERIMENT_GENRE_TRANSFER.md)에 고정했다. 분석 단위는 작품 9개다.", ""]
    for name, title, part in (("analysis.json", "주요 결과", main_part), ("sensitivity_analysis.json", "민감도 실험", sensitivity_part),
                              ("benchmark.json", "벤치마크", benchmark_part)):
        path = args.run / name
        out += (part(json.loads(path.read_text(encoding="utf-8"))) if path.exists()
                else [f"## {title}", "", f"**결과 없음**: {path}가 만들어지지 않았다. {args.run}/status.log를 확인할 것."]) + [""]
    log = args.run / "tests.log"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
    ran = [l for l in lines if l.startswith("Ran ")]
    final = [l for l in lines if l == "OK" or l.startswith(("OK (", "FAILED ("))]
    out += ["자동 테스트: " + (f"{ran[-1]}, 결과 {final[-1]}" if ran and final else "실행 기록 없음"), "",
            "## 5. 한계와 기존 보고서 정정", "",
            "- 작품이 9개뿐이라 작은 효과는 검출하지 못할 수 있다.",
            "- 「名金」은 이전 실험에서도 시험작으로 쓰였다.",
            "- BPC와 4지선다는 글자 수준의 예측을 재며, 플롯이나 추리 구조를 재지 않는다.",
            "- 비추리 대조군은 국립중앙도서관 목록과 표제로 골랐으므로 범죄·추리 요소가 섞였을 수 있다.",
            "- 정정: 「구의산」 두 문서는 판본이 아니라 하편(1920)과 상편(1922)이다.",
            "- 정정: 기존 전체 코퍼스 분할에는 제목이 다르고 내용이 겹치는 문서 쌍이 split 사이에 34개 있다(한글 5-gram 5% 이상). 기존 시험 BPC는 실제보다 좋게 나왔을 수 있다.", ""]
    args.output.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
