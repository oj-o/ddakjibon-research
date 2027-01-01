"""Study ⑪ F13 (EXPERIMENT_SLM.md §37): the size gain (2.1B BPC - 8B BPC) book by book over all 303 books.
Both sizes in the release setting with seed 1 on all five folds, so every book is a test book exactly once:
  8B   (lr 1e-4): F10-8b-lr1e4-s1 (fold 0), F11-8b-lr1e4-f1..f4-s1
  2.1B (its A-stage setting): A2-kanana-base (fold 0), F13-21b-f1..f4-s1
Reported (no verdict fixed beforehand, §37 says "report"): the mean gain with a book bootstrap CI, the gain by type, and the rank
correlation of the gain with the G1 measures (rep8, reuse12) and the old-Hangul share, read with the G1 bar (|rho| >= 0.3, CI away from 0).
Writes data/slm/f13.json.   PYTHONPATH=. .venv-dh/bin/python scripts/slm_f13.py"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts"); OUT = Path("data/slm/f13.json")
BIG = ["F10-8b-lr1e4-s1"] + [f"F11-8b-lr1e4-f{k}-s1" for k in range(1, 5)]
SMALL = ["A2-kanana-base"] + [f"F13-21b-f{k}-s1" for k in range(1, 5)]


def main():
    from scipy.stats import spearmanr, rankdata
    import slm_common as sc
    rows = {json.loads(l)["key"]: json.loads(l) for l in open("data/slm/select.jsonl", encoding="utf-8")}
    def per(keys):
        out = {}
        for k in keys: out.update(dict(zip(rows[k]["books"], rows[k]["bpc"])))
        return out
    big, small = per(BIG), per(SMALL); ds = sorted(set(big) & set(small))
    docs, texts, _, _ = sc.load_data(0); idx = {d["id"]: i for i, d in enumerate(docs)}
    owner = {}
    for d, t in ((docs[i]["id"], texts[i]) for i in range(len(docs))):
        for a in range(0, len(t) - 12):
            g = t[a:a + 12]; o = owner.get(g)
            if o is None: owner[g] = d
            elif o != d: owner[g] = "*"
    F = {}
    for d in ds:
        w = texts[idx[d]][:12000]; c8 = Counter(w[a:a + 8] for a in range(len(w) - 8)); n8 = sum(c8.values()); g12 = [w[a:a + 12] for a in range(len(w) - 12)]
        F[d] = dict(gain=small[d] - big[d], big=big[d], small=small[d], type=docs[idx[d]]["type"], rep8=sum(v for v in c8.values() if v > 1) / max(1, n8),
                    reuse12=sum(owner.get(g) == "*" for g in g12) / max(1, len(g12)), pua=float(np.mean([sc.is_pua(c) for c in w])))
    del owner
    g = np.array([F[d]["gain"] for d in ds]); rng = np.random.default_rng(0)
    bs = [g[rng.integers(0, len(g), len(g))].mean() for _ in range(10000)]
    res = dict(books=len(ds), big_runs=BIG, small_runs=SMALL, big_bpc=round(float(np.mean([F[d]["big"] for d in ds])), 4), small_bpc=round(float(np.mean([F[d]["small"] for d in ds])), 4),
               gain=round(float(g.mean()), 4), gain_ci=[round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])], gain_sd=round(float(g.std(ddof=1)), 4),
               gain_positive=int((g > 0).sum()), gain_q=[round(float(x), 3) for x in np.percentile(g, [10, 50, 90])])
    by = {}
    for d in ds: by.setdefault(F[d]["type"], []).append(F[d]["gain"])
    res["by_type"] = {}
    for t, v in sorted(by.items(), key=lambda x: -np.mean(x[1])):
        v = np.array(v); b = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)]
        res["by_type"][t] = dict(books=len(v), gain=round(float(v.mean()), 3), ci=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])])
    p = np.array([F[d]["pua"] for d in ds]); rp = rankdata(p)
    resid = lambda v, r: rankdata(v) - np.polyval(np.polyfit(r, rankdata(v), 1), r)
    res["corr"] = {}
    for f in ("rep8", "reuse12", "pua", "big"):
        x = np.array([F[d][f] for d in ds]); rho = float(spearmanr(x, g).correlation)
        part = None if f == "pua" else float(np.corrcoef(resid(x, rp), resid(g, rp))[0, 1]); b = []
        for _ in range(3000):
            k = rng.integers(0, len(ds), len(ds))
            if f == "pua": b.append(spearmanr(x[k], g[k]).correlation)
            else: r2 = rankdata(p[k]); b.append(np.corrcoef(resid(x[k], r2), resid(g[k], r2))[0, 1])
        lo, hi = np.percentile(b, [2.5, 97.5]); v = rho if part is None else part
        res["corr"][f] = dict(spearman=round(rho, 3), partial_pua=None if part is None else round(part, 3), ci=[round(float(lo), 3), round(float(hi), 3)],
                              reading="관계 있음" if abs(v) >= .3 and (lo > 0 or hi < 0) else "기준 안")
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
