"""Study ⑪, 12-30: the BPC verdicts judged again with a decision rule from the literature (docs/EVAL_CRITERIA.md, 권고안).

A beats B only if all three hold:
  1. the gap of the seed means is at least T = max(0.02, 2 * SD_seed * sqrt(2/n)), n = the smaller number of seeds of the two arms;
  2. the paired bootstrap 95% interval over books (each book's BPC averaged over seeds first) excludes 0;
  3. with seeds paired (the same seed in both arms), every pair points the same way.
Otherwise a tie. With n < 3 the verdict is marked as screening only. SD_seed is pooled from the arms run with the same setting and several seeds.
Reads data/slm/select.jsonl only (per-book BPC of the 63 test books); writes data/slm/rejudge.json and rejudge.txt.  CPU, seconds.
"""
import json, math
from pathlib import Path
import numpy as np

OUT = Path("data/slm"); BAR = .02; B = 10000
rows = {r["key"]: r for r in map(json.loads, open(OUT / "select.jsonl", encoding="utf-8")) if r.get("status") == "done" and not r.get("smoke")}

# arms with one setting and several seeds (same fold): the pooled seed SD
SAME = [["A2-kanana8b", "A4-top2-s2", "A4-top2-s3"], ["A3-r64", "A4-top1-s2", "A4-top1-s3"], ["A2-kanana-base", "A4old-top2-s2", "A4old-top2-s3"],
        ["B-f1-s1", "B-f1-s2", "B-f1-s3"], ["B-f2-s1", "B-f2-s2", "B-f2-s3"], ["F3-21b-d25", "F3-21b-d25-s2"], ["F3-21b-d50", "F3-21b-d50-s2"],
        ["F3-8b-d25", "F3-8b-d25-s2"], ["F3-8b-d50", "F3-8b-d50-s2"], ["F7-21b-lr1e4-s1", "F7-21b-lr1e4-s2"], ["F8-21b-lr1e4-p6-s1", "F8-21b-lr1e4-p6-s2"]]
ss = sum(np.var([rows[k]["bpc_mean"] for k in g], ddof=1) * (len(g) - 1) for g in SAME); df = sum(len(g) - 1 for g in SAME); SD = math.sqrt(ss / df)

# (name, A arms, B arms, earlier verdict): A is the new or larger option; seeds are paired by position
C = [("A1 표현: R3 대 R1 (2.1B instruct)", ["A1-R3"], ["A1-R1"], "R3 나음"),
     ("A2 바탕: 8B 대 2.1B instruct", ["A2-kanana8b"], ["A1-R3"], "8B 나음"),
     ("A2 바탕: 2.1B base 대 instruct", ["A2-kanana-base"], ["A1-R3"], "기준 안"),
     ("A3/A4 용량: r=64 대 r=16 (8B, 시드 3)", ["A3-r64", "A4-top1-s2", "A4-top1-s3"], ["A2-kanana8b", "A4-top2-s2", "A4-top2-s3"], "비김(0.017) → r=16"),
     ("X 용량: r=64 대 r=16 (2.1B base)", ["X-base-r64"], ["A2-kanana-base"], "r=64 나음(0.05), 8B 간격엔 못 미침"),
     ("F1 같은 본문 양: R3 대 R1", ["F1-R3-s382"], ["F1-R1-s686"], "R3 나음(약 0.09)"),
     ("F3 자료 100% 대 50% (8B, 시드 2)", ["A2-kanana8b", "F3-8b-d100-s2"], ["F3-8b-d50", "F3-8b-d50-s2"], "100% 나음"),
     ("F3 자료 100% 대 50% (2.1B, 시드 2)", ["A2-kanana-base", "F3-21b-d100-s2"], ["F3-21b-d50", "F3-21b-d50-s2"], "100% 나음"),
     ("F7 학습률 1e-4 대 2e-4 (8B, 시드 2)", ["F7-8b-lr1e4-s2"], ["F3-8b-d100-s2"], "나음(-0.025)"),
     ("F7 학습률 1e-4 대 2e-4 (2.1B, 시드 1·2)", ["F7-21b-lr1e4-s1", "F7-21b-lr1e4-s2"], ["A2-kanana-base", "F3-21b-d100-s2"], "기준 안"),
     ("F10 학습률 1e-4 대 2e-4 (8B, 시드 3)", ["F10-8b-lr1e4-s1", "F7-8b-lr1e4-s2", "F10-8b-lr1e4-s3"], ["A2-kanana8b", "F3-8b-d100-s2", "A4-top2-s3"], "F10 판정 대기"),
     ("F10 학습률 5e-5 대 1e-4 (8B, 시드 2)", ["F10-8b-lr5e5-s2"], ["F7-8b-lr1e4-s2"], "F10 판정 대기"),
     ("F7 학습률 4e-4 대 2e-4 (8B)", ["F7-8b-lr4e4-s2"], ["F3-8b-d100-s2"], "나쁨"),
     ("F7 학습률 4e-4 대 2e-4 (2.1B)", ["F7-21b-lr4e4-s2"], ["F3-21b-d100-s2"], "나쁨"),
     ("F8 6회분 대 4회분 (2.1B, 1e-4, 시드 1·2)", ["F8-21b-lr1e4-p6-s1", "F8-21b-lr1e4-p6-s2"], ["F7-21b-lr1e4-s1", "F7-21b-lr1e4-s2"], "기준 안"),
     ("F9 바깥 글 1배 (2.1B)", ["F9-21b-ext1-s2"], ["F3-21b-d100-s2"], "기준 안"),
     ("F9 바깥 글 3배 (2.1B)", ["F9-21b-ext3-s2"], ["F3-21b-d100-s2"], "기준 안"),
     ("F9 바깥 글 1배 (8B)", ["F9-8b-ext1-s2"], ["F3-8b-d100-s2"], "기준 안")]

# §38 (12-31): new questions and the earlier screening verdicts again with three seeds (seeds paired by position: 1, 2, 3)
R8 = ["A2-kanana8b", "F3-8b-d100-s2", "A4-top2-s3"]; R21 = ["A2-kanana-base", "F3-21b-d100-s2", "A4old-top2-s3"]; I21 = ["A1-R3", "R-21i-R3-s2", "R-21i-R3-s3"]
C += [("F14 2회분 대 4회분 (8B)", ["F14-8b-p2-s1", "F14-8b-p2-s2", "F14-8b-p2-s3"], R8, "§38 새 질문"),
      ("F19 2회분 1e-4 대 2회분 2e-4 (8B)", ["F19-8b-p2-lr1e4-s1", "F19-8b-p2-lr1e4-s2", "F19-8b-p2-lr1e4-s3"], ["F14-8b-p2-s1", "F14-8b-p2-s2", "F14-8b-p2-s3"], "01-02 새 질문"),
      ("F19 2회분 대 4회분 (8B, 1e-4)", ["F19-8b-p2-lr1e4-s1", "F19-8b-p2-lr1e4-s2", "F19-8b-p2-lr1e4-s3"], ["F10-8b-lr1e4-s1", "F7-8b-lr1e4-s2", "F10-8b-lr1e4-s3"], "01-02 새 질문"),
      ("F15 LoRA 주의층만 대 모든 층 (8B)", ["F15-8b-attn-s1", "F15-8b-attn-s2", "F15-8b-attn-s3"], R8, "§38 새 질문"),
      ("F17 학습 길이 1024 대 512 (8B)", ["F17-8b-seq1024-s1", "F17-8b-seq1024-s2", "F17-8b-seq1024-s3"], R8, "§38 새 질문"),
      ("R 표현: R3 대 R1 (2.1B instruct, 시드 3)", I21, ["A1-R1", "R-21i-R1-s2", "R-21i-R1-s3"], "R3 나음(선별용)"),
      ("R 바탕: 8B 대 2.1B instruct (시드 3)", R8, I21, "8B 나음(선별용)"),
      ("R 바탕: 2.1B base 대 instruct (시드 3)", R21, I21, "기준 안(선별용)"),
      ("R 용량: r=64 대 r=16 (2.1B base, 시드 3)", ["X-base-r64", "R-21b-r64-s2", "R-21b-r64-s3"], R21, "선별용"),
      ("R F1 같은 본문 양: R3 대 R1 (시드 3)", ["F1-R3-s382", "R-F1-R3-s2", "R-F1-R3-s3"], ["F1-R1-s686", "R-F1-R1-s2", "R-F1-R1-s3"], "R3 나음(선별용)"),
      ("R 학습률 4e-4 대 2e-4 (8B, 시드 3)", ["R-8b-lr4e4-s1", "F7-8b-lr4e4-s2", "R-8b-lr4e4-s3"], R8, "나쁨(선별용)"),
      ("R 학습률 4e-4 대 2e-4 (2.1B, 시드 3)", ["R-21b-lr4e4-s1", "F7-21b-lr4e4-s2", "R-21b-lr4e4-s3"], R21, "나쁨(선별용)"),
      ("R 학습률 1e-4 대 2e-4 (2.1B, 시드 3)", ["F7-21b-lr1e4-s1", "F7-21b-lr1e4-s2", "R-21b-lr1e4-s3"], R21, "기준 안(선별용)"),
      ("R 6회분 대 4회분 (2.1B, 1e-4, 시드 3)", ["F8-21b-lr1e4-p6-s1", "F8-21b-lr1e4-p6-s2", "R-21b-lr1e4-p6-s3"], ["F7-21b-lr1e4-s1", "F7-21b-lr1e4-s2", "R-21b-lr1e4-s3"], "기준 안(선별용)"),
      ("R 학습률 5e-5 대 1e-4 (8B, 시드 3)", ["R-8b-lr5e5-s1", "F10-8b-lr5e5-s2", "R-8b-lr5e5-s3"], ["F10-8b-lr1e4-s1", "F7-8b-lr1e4-s2", "F10-8b-lr1e4-s3"], "선별용"),
      ("R 자료 100% 대 50% (8B, 시드 3)", R8, ["F3-8b-d50", "F3-8b-d50-s2", "R-8b-d50-s3"], "100% 나음"),
      ("R 자료 100% 대 50% (2.1B, 시드 3)", R21, ["F3-21b-d50", "F3-21b-d50-s2", "R-21b-d50-s3"], "100% 나음"),
      ("R 바깥 글 1배 (2.1B, 시드 3)", ["R-21b-ext1-s1", "F9-21b-ext1-s2", "R-21b-ext1-s3"], R21, "기준 안(선별용)"),
      ("R 바깥 글 3배 (2.1B, 시드 3)", ["R-21b-ext3-s1", "F9-21b-ext3-s2", "R-21b-ext3-s3"], R21, "기준 안(선별용)"),
      ("R 바깥 글 1배 (8B, 시드 3)", ["R-8b-ext1-s1", "F9-8b-ext1-s2", "R-8b-ext1-s3"], R8, "기준 안(선별용)")]


def per_book(keys):
    books = rows[keys[0]]["books"]; assert all(rows[k]["books"] == books for k in keys), keys
    return books, np.mean([rows[k]["bpc"] for k in keys], 0)


def judge(a, b):
    ba, va = per_book(a); bb, vb = per_book(b); assert ba == bb; d = va - vb; n = min(len(a), len(b))
    gap = float(np.mean([rows[k]["bpc_mean"] for k in a]) - np.mean([rows[k]["bpc_mean"] for k in b]))
    rng = np.random.default_rng(0); boot = d[rng.integers(0, len(d), (B, len(d)))].mean(1); lo, hi = np.percentile(boot, [2.5, 97.5])
    T = max(BAR, 2 * SD * math.sqrt(2 / n)); pairs = [rows[x]["bpc_mean"] - rows[y]["bpc_mean"] for x, y in zip(a, b)]
    same = all(p < 0 for p in pairs) or all(p > 0 for p in pairs)
    ok = abs(gap) >= T and (hi < 0 or lo > 0) and same
    v = ("A 나음" if gap < 0 else "A 나쁨") if ok else "비김"
    return dict(gap=round(gap, 4), ci=[round(float(lo), 4), round(float(hi), 4)], T=round(T, 4), n=n, seed_pairs=[round(p, 4) for p in pairs], same_sign=same,
                books_a_better=int((d < 0).sum()), books=len(d), old_rule=("A 나음" if gap < -BAR else "A 나쁨" if gap > BAR else "비김"), verdict=v, screening=n < 3)


res = dict(seed_sd=round(SD, 4), seed_sd_df=df, rule="gap >= max(0.02, 2*SD*sqrt(2/n)) and book bootstrap 95% CI excludes 0 and seed pairs agree", items=[])
lines = [f"BPC 판정 다시 보기 (책 단위 짝 부트스트랩 {B}회, 시드 SD {SD:.4f}, 자유도 {df})", ""]
for name, a, b, old in C:
    if not all(k in rows for k in a + b): lines.append(f"- {name}: 실행 없음"); continue
    j = judge(a, b); j.update(name=name, a=a, b=b, earlier=old); res["items"].append(j)
    lines.append(f"- {name}: 차 {j['gap']:+.4f}, 95% 구간 [{j['ci'][0]:+.4f}, {j['ci'][1]:+.4f}], 기준 {j['T']:.3f} (시드 {j['n']}), A가 나은 책 {j['books_a_better']}/{j['books']}"
                 f" -> 새 규칙 {j['verdict']}{' (선별용)' if j['screening'] else ''} / 옛 규칙 {j['old_rule']} / 그때 판정: {old}")
# F11 (§32): lr 1e-4 against 2e-4 over the folds. Pairs (same fold, same seed); books resampled within each fold, the pair gaps averaged.
F11 = [("F10-8b-lr1e4-s1", "A2-kanana8b"), ("F7-8b-lr1e4-s2", "F3-8b-d100-s2"), ("F10-8b-lr1e4-s3", "A4-top2-s3"), ("F11-8b-lr1e4-f1-s1", "B-f1-s1"),
       ("F11-8b-lr1e4-f2-s1", "B-f2-s1"), ("F11-8b-lr1e4-f3-s1", "F11-8b-f3-s1"), ("F11-8b-lr1e4-f4-s1", "F11-8b-f4-s1")]
have = [(a, b) for a, b in F11 if a in rows and b in rows]
if len(have) > 3:
    rng = np.random.default_rng(0); d = [np.array(rows[a]["bpc"]) - np.array(rows[b]["bpc"]) for a, b in have]
    gaps = [rows[a]["bpc_mean"] - rows[b]["bpc_mean"] for a, b in have]; gap = float(np.mean(gaps)); n = len(have)
    boot = np.mean([x[rng.integers(0, len(x), (B, len(x)))].mean(1) for x in d], 0); lo, hi = np.percentile(boot, [2.5, 97.5])
    T = max(BAR, 2 * SD * math.sqrt(2 / n)); same = all(g < 0 for g in gaps) or all(g > 0 for g in gaps); ok = abs(gap) >= T and (hi < 0 or lo > 0) and same
    v = ("1e-4 나음" if gap < 0 else "1e-4 나쁨") if ok else "비김"
    res["F11"] = dict(pairs=[[a, b, round(g, 4)] for (a, b), g in zip(have, gaps)], gap=round(gap, 4), ci=[round(float(lo), 4), round(float(hi), 4)], T=round(T, 4), n=n, same_sign=same, verdict=v,
                      release="F10-8b-lr1e4-s3로 바꿈" if v == "1e-4 나음" and n == len(F11) else "유지")
    lines += ["", f"F11 학습률 1e-4 대 2e-4, 겹을 가로질러 (짝 {n}개): 평균 차 {gap:+.4f}, 95% 구간 [{lo:+.4f}, {hi:+.4f}], 기준 {T:.3f}, 같은 방향 {same} -> {v}; 공개 모델 {res['F11']['release']}"]
    lines += [f"  - {a} 대 {b}: {g:+.4f}" for (a, b), g in zip(have, gaps)]
# F18 (01-02): two passes at 2e-4 (F14 arm) against the release setting (1e-4, four passes), over folds 0-4; same rule as F11
F18 = [("F14-8b-p2-s1", "F10-8b-lr1e4-s1"), ("F14-8b-p2-s2", "F7-8b-lr1e4-s2"), ("F14-8b-p2-s3", "F10-8b-lr1e4-s3")] + [(f"F18-8b-p2-f{f}-s1", f"F11-8b-lr1e4-f{f}-s1") for f in (1, 2, 3, 4)]
have = [(a, b) for a, b in F18 if a in rows and b in rows]
if len(have) == len(F18):
    rng = np.random.default_rng(0); d = [np.array(rows[a]["bpc"]) - np.array(rows[b]["bpc"]) for a, b in have]
    gaps = [rows[a]["bpc_mean"] - rows[b]["bpc_mean"] for a, b in have]; gap = float(np.mean(gaps)); n = len(have)
    boot = np.mean([x[rng.integers(0, len(x), (B, len(x)))].mean(1) for x in d], 0); lo, hi = np.percentile(boot, [2.5, 97.5])
    T = max(BAR, 2 * SD * math.sqrt(2 / n)); same = all(g < 0 for g in gaps) or all(g > 0 for g in gaps); ok = abs(gap) >= T and (hi < 0 or lo > 0) and same
    v = ("2회분·2e-4 나음" if gap < 0 else "2회분·2e-4 나쁨") if ok else "비김"
    res["F18"] = dict(pairs=[[a, b, round(g, 4)] for (a, b), g in zip(have, gaps)], gap=round(gap, 4), ci=[round(float(lo), 4), round(float(hi), 4)], T=round(T, 4), n=n, same_sign=same, verdict=v)
    lines += ["", f"F18 2회분·2e-4 대 배포 설정(4회분·1e-4), 겹을 가로질러 (짝 {n}개): 평균 차 {gap:+.4f}, 95% 구간 [{lo:+.4f}, {hi:+.4f}], 기준 {T:.3f}, 같은 방향 {same} -> {v}"]
    lines += [f"  - {a} 대 {b}: {g:+.4f}" for (a, b), g in zip(have, gaps)]
rel = [k for k in ("A2-kanana8b", "B-f1-s1", "B-f2-s1", "F11-8b-f3-s1", "F11-8b-f4-s1") if k in rows]
if len(rel) > 3:
    v = [rows[k]["bpc_mean"] for k in rel]; res["folds"] = dict(runs=rel, bpc=v, mean=round(float(np.mean(v)), 4), sd=round(float(np.std(v, ddof=1)), 4))
    lines += ["", f"공개 설정(8B, 2e-4, 시드 1)의 겹별 시험 BPC: " + ", ".join(f"{k} {x}" for k, x in zip(rel, v)) + f" -> 평균 {res['folds']['mean']}, SD {res['folds']['sd']}"]
# F12/F13 (§37): the release setting's seed SD on folds 3 and 4, and the 8B - 2.1B gap on every fold (seed 1)
sd = {f: [rows[k]["bpc_mean"] for k in (f"F11-8b-f{f}-s1", f"F12-8b-f{f}-s2", f"F12-8b-f{f}-s3") if k in rows] for f in (3, 4)}
sd = {f: v for f, v in sd.items() if len(v) == 3}
if sd:
    res["F12"] = {f"fold{f}": dict(bpc=v, sd=round(float(np.std(v, ddof=1)), 4)) for f, v in sd.items()}
    lines += ["", "F12 배포 설정의 시드 SD: " + ", ".join(f"{f}겹 {res['F12'][f]['sd']}" for f in res["F12"]) + f" (§31 합동 SD {SD:.4f})"]
pairs13 = [(f, a, b) for f, a, b in [(0, "A2-kanana8b", "A2-kanana-base"), (1, "B-f1-s1", "F13-21b-f1-s1"), (2, "B-f2-s1", "F13-21b-f2-s1"), (3, "F11-8b-f3-s1", "F13-21b-f3-s1"), (4, "F11-8b-f4-s1", "F13-21b-f4-s1")] if a in rows and b in rows]
if len(pairs13) == 5:
    g = [rows[a]["bpc_mean"] - rows[b]["bpc_mean"] for _, a, b in pairs13]; d = np.concatenate([np.array(rows[a]["bpc"]) - np.array(rows[b]["bpc"]) for _, a, b in pairs13])
    res["F13"] = dict(fold_gaps=[round(x, 4) for x in g], mean=round(float(np.mean(g)), 4), books=len(d), books_8b_better=int((d < 0).sum()), book_gap_q=[round(float(x), 3) for x in np.percentile(d, [5, 25, 50, 75, 95])])
    lines += ["", f"F13 8B - 2.1B 겹별 차: {res['F13']['fold_gaps']} -> 평균 {res['F13']['mean']}; 8B가 나은 책 {res['F13']['books_8b_better']}/{len(d)}, 책별 차 분위 {res['F13']['book_gap_q']}"]
(OUT / "rejudge.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); (OUT / "rejudge.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
