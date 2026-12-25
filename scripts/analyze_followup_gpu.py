#!/usr/bin/env python3
"""Genre specificity by context length and pretraining text. Writes runs/followup/analysis.json and prints a table."""
import itertools
import json
import statistics
from pathlib import Path

from analyze_genre_transfer import ci, sign_flip


def load():
    rows = [{**r, "context": 256, "pretrain": "corpus"} for r in map(json.loads, open("runs/transfer/neural.jsonl")) if r["condition"] != "scratch"]
    path = Path("runs/followup/neural.jsonl")
    return rows + ([json.loads(l) for l in path.open()] if path.exists() else [])


def main():
    table = {}
    for r in load():
        for genre, s in r["scores"].items():
            table[r["context"], r["pretrain"], r["condition"], r["fold"], r["seed"], genre] = s["bpc"]
    result = []
    for context, source in itertools.product((256, 1024, 2048), ("corpus", "external")):
        seeds = sorted({k[4] for k in table if k[:2] == (context, source)})
        seeds = [s for s in seeds if all((context, source, c, f, s, g) in table for c in ("zero_shot", "adapt_mystery", "adapt_control")
                                         for f in range(9) for g in ("mystery", "control"))]
        if not seeds:
            continue
        value = lambda c, f, g: statistics.mean(table[context, source, c, f, s, g] for s in seeds)
        zero, mystery, control = ([value(c, f, "mystery") for f in range(9)] for c in ("zero_shot", "adapt_mystery", "adapt_control"))
        # Positive: adapting to mysteries helps an unseen mystery more than adapting to matched other works does.
        specific = [c - m for c, m in zip(control, mystery)]
        # Same, after removing how much easier one adaptation set is overall; halved as in the first experiment.
        crossed = [((value("adapt_control", f, "mystery") - value("adapt_mystery", f, "mystery"))
                    - (value("adapt_control", f, "control") - value("adapt_mystery", f, "control"))) / 2 for f in range(9)]
        row = {"context": context, "pretrain": source, "seeds": seeds, "zero_shot": statistics.mean(zero), "adapt_mystery": statistics.mean(mystery),
               "adapt_control": statistics.mean(control), "specificity": statistics.mean(specific), "ci": ci(specific), "p": sign_flip(specific),
               "folds_positive": sum(x > 0 for x in specific), "crossed": statistics.mean(crossed), "crossed_ci": ci(crossed), "by_fold": specific}
        result.append(row)
        print(context, source, "seeds", seeds, *(f"{k}={row[k]:.4f}" for k in ("zero_shot", "adapt_mystery", "adapt_control", "specificity")),
              "ci", row["ci"], "p", row["p"], f"{row['folds_positive']}/9", f"crossed={row['crossed']:.4f}", row["crossed_ci"])
    Path("runs/followup").mkdir(exist_ok=True)
    lines = ["# GPU 추가 학습 결과", "", "설계는 [EXPERIMENT_FOLLOWUP.md](EXPERIMENT_FOLLOWUP.md)의 D절. 자동 생성했다. 탐색 분석이며 p값은 보정하지 않았다.", "",
             "BPC는 추리 작품 9종 평균(낮을수록 좋다). 특이성은 두 장르를 교차한 값이며, 양수면 추리 작품 학습이 추리 작품에 더 도움이 된다는 뜻이다.", "",
             "| 문맥 | 사전학습 | seed | 사전학습만 | +추리 | +비추리 | 특이성 | 95% CI |", "|---:|---|---|---:|---:|---:|---:|---|"]
    lines += [f"| {r['context']} | {'딱지본' if r['pretrain'] == 'corpus' else '외부+딱지본'} | {len(r['seeds'])}개 | {r['zero_shot']:.3f} | {r['adapt_mystery']:.3f} | {r['adapt_control']:.3f} "
              f"| {r['crossed']:+.4f} | [{r['crossed_ci'][0]:+.4f}, {r['crossed_ci'][1]:+.4f}] |" for r in result]
    Path("RESULTS_FOLLOWUP_GPU.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path("runs/followup/analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
