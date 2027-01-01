"""Study ⑪ §43 S2 (01-01, pre-registered): the false discovery rate over all the BPC verdicts.

Each verdict of data/slm/rejudge.json (and F11, over the folds) gets a two-sided p value from the same paired book bootstrap:
the per-book BPC gaps (seed means first) resampled 20,000 times, p = 2 * min(share of means <= 0, share >= 0), floored at 1/B.
F11 resamples books within each fold and averages the seven pair gaps, as §32 did. The p values then go through Benjamini-Hochberg
(1995) at q = 0.05. A verdict of 'A 나음' or 'A 나쁨' whose adjusted p is above 0.05 is marked '보정 뒤 약함'; no verdict is changed.
Writes data/slm/fdr.json and fdr.txt. CPU, under a minute. Run from the repository root."""
import json
from pathlib import Path
import numpy as np

OUT = Path("data/slm"); B = 20000; Q = .05
rows = {r["key"]: r for r in map(json.loads, open(OUT / "select.jsonl", encoding="utf-8")) if r.get("status") == "done" and not r.get("smoke")}
rj = json.loads((OUT / "rejudge.json").read_text(encoding="utf-8"))


def book_gaps(a, b):
    va = np.mean([rows[k]["bpc"] for k in a], 0); vb = np.mean([rows[k]["bpc"] for k in b], 0); return va - vb


def p_two(boot):
    return max(2 * min(float((boot <= 0).mean()), float((boot >= 0).mean())), 1 / B)


rng = np.random.default_rng(43); tests = []
for it in rj["items"]:
    d = book_gaps(it["a"], it["b"]); boot = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    tests.append(dict(name=it["name"], gap=it["gap"], verdict=it["verdict"], screening=it["screening"], p=p_two(boot)))
F11 = [("F10-8b-lr1e4-s1", "A2-kanana8b"), ("F7-8b-lr1e4-s2", "F3-8b-d100-s2"), ("F10-8b-lr1e4-s3", "A4-top2-s3"), ("F11-8b-lr1e4-f1-s1", "B-f1-s1"),
       ("F11-8b-lr1e4-f2-s1", "B-f2-s1"), ("F11-8b-lr1e4-f3-s1", "F11-8b-f3-s1"), ("F11-8b-lr1e4-f4-s1", "F11-8b-f4-s1")]
if all(a in rows and b in rows for a, b in F11):
    boot = np.mean([(lambda d: d[rng.integers(0, len(d), (B, len(d)))].mean(1))(book_gaps([a], [b])) for a, b in F11], 0)
    f = rj.get("F11", {}); tests.append(dict(name="F11 학습률 1e-4 대 2e-4 (겹을 가로질러, 짝 7개)", gap=f.get("gap"), verdict=f.get("verdict", ""), screening=False, p=p_two(boot)))

m = len(tests); order = np.argsort([t["p"] for t in tests]); adj = np.empty(m); run = 1.0
for rank, i in reversed(list(enumerate(order, 1))):           # BH step-up: adjusted p = min over higher ranks of p * m / rank
    run = min(run, tests[i]["p"] * m / rank); adj[i] = run
for t, a in zip(tests, adj):
    t["p_bh"] = round(float(a), 5); t["p"] = round(t["p"], 5)
    decided = "나음" in t["verdict"] or "나쁨" in t["verdict"]
    t["after"] = ("보정 뒤 약함" if a > Q else "보정 뒤에도 유의") if decided else ("보정 뒤 유의(판정은 비김)" if a <= Q else "")
weak = [t["name"] for t in tests if t["after"] == "보정 뒤 약함"]
res = dict(method="paired book bootstrap p (two-sided), Benjamini-Hochberg 1995", q=Q, B=B, m=m, tests=tests, weak=weak)
(OUT / "fdr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
L = [f"§43 S2 거짓 발견률 보정 (판정 {m}개, BH q={Q}, 책 부트스트랩 {B}회)", ""]
L += [f"- {t['name']}: 차 {t['gap']}, p {t['p']}, 보정 p {t['p_bh']} | 판정 {t['verdict']}{' (선별용)' if t['screening'] else ''} {('-> ' + t['after']) if t['after'] else ''}" for t in tests]
L += ["", "보정 뒤 약함: " + (", ".join(weak) if weak else "없음")]
(OUT / "fdr.txt").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
