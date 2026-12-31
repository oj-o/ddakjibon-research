"""Study ⑪ G1 (EXPERIMENT_SLM.md §37): are formulaic books easier for the model? After Wu et al. 2024 / Bizzoni et al. 2024 (popular
vs canonical predictability), on Korean historical popular fiction, with the old-Hangul share held out. CPU only.
  BPC:  each book's test BPC from the five folds of the release setting, seed 1 (A2-kanana8b, B-f1-s1, B-f2-s1, F11-8b-f3-s1, F11-8b-f4-s1):
        every book is a test book exactly once
  Formulaicity (first 12,000 characters, the BPC window, spaces and punctuation kept as printed):
        rep8   share of 8-character strings that occur again in the same window (repetition inside the book)
        reuse12 share of 12-character strings of the window that also occur in another book (stock phrases, text reuse)
  Test: Spearman of each measure with BPC, and the partial rank correlation with the old-Hangul share (PUA characters) removed;
        books resampled 5000 times. Verdict fixed before the run: |partial rho| >= 0.3 and its interval excludes 0 -> related.
Writes data/slm/formula.json."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts"); OUT = Path("data/slm/formula.json"); RUNS = ["A2-kanana8b", "B-f1-s1", "B-f2-s1", "F11-8b-f3-s1", "F11-8b-f4-s1"]


def main():
    from scipy.stats import spearmanr, rankdata
    import slm_common as sc
    docs, texts, _, _ = sc.load_data(0); idx = {d["id"]: i for i, d in enumerate(docs)}
    rows = {json.loads(l)["key"]: json.loads(l) for l in open("data/slm/select.jsonl", encoding="utf-8")}
    have = [k for k in RUNS if k in rows]; bpc = {}
    for k in have: bpc.update(dict(zip(rows[k]["books"], rows[k]["bpc"])))
    W = {d: texts[idx[d]][:12000] for d in bpc}
    owner = {}
    for d, t in ((docs[i]["id"], texts[i]) for i in range(len(docs))):
        for a in range(0, len(t) - 12):
            g = t[a:a + 12]; o = owner.get(g)
            if o is None: owner[g] = d
            elif o != d: owner[g] = "*"                      # in two or more books
    feats = {}
    for d, w in W.items():
        c8 = Counter(w[a:a + 8] for a in range(len(w) - 8)); n8 = sum(c8.values())
        g12 = [w[a:a + 12] for a in range(len(w) - 12)]
        feats[d] = dict(rep8=sum(v for v in c8.values() if v > 1) / max(1, n8), reuse12=sum(owner.get(g) == "*" for g in g12) / max(1, len(g12)),
                        pua=float(np.mean([sc.is_pua(c) for c in w])), type=docs[idx[d]]["type"], bpc=bpc[d])
    ds = sorted(feats); y = np.array([feats[d]["bpc"] for d in ds]); p = np.array([feats[d]["pua"] for d in ds]); res = dict(runs=have, books=len(ds))
    rp = rankdata(p); resid = lambda v: rankdata(v) - np.polyval(np.polyfit(rp, rankdata(v), 1), rp)
    rng = np.random.default_rng(0)
    for f in ("rep8", "reuse12"):
        x = np.array([feats[d][f] for d in ds]); rho = spearmanr(x, y).correlation; part = float(np.corrcoef(resid(x), resid(y))[0, 1]); bs = []
        for _ in range(5000):
            k = rng.integers(0, len(ds), len(ds)); xr, yr, pr = x[k], y[k], p[k]; rpr = rankdata(pr)
            ex = rankdata(xr) - np.polyval(np.polyfit(rpr, rankdata(xr), 1), rpr); ey = rankdata(yr) - np.polyval(np.polyfit(rpr, rankdata(yr), 1), rpr)
            bs.append(np.corrcoef(ex, ey)[0, 1])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        res[f] = dict(mean=round(float(x.mean()), 4), spearman_bpc=round(float(rho), 3), partial_pua=round(part, 3), partial_ci=[round(float(lo), 3), round(float(hi), 3)],
                      verdict="정형성이 예측 가능성과 관계 있음" if abs(part) >= .3 and (lo > 0 or hi < 0) else "관계 기준 안")
    res["pua_spearman_bpc"] = round(float(spearmanr(p, y).correlation), 3)
    by = {}
    for d in ds: by.setdefault(feats[d]["type"], []).append(feats[d])
    res["by_type"] = {t: dict(books=len(v), bpc=round(float(np.mean([z["bpc"] for z in v])), 3), rep8=round(float(np.mean([z["rep8"] for z in v])), 4),
                              reuse12=round(float(np.mean([z["reuse12"] for z in v])), 4), pua=round(float(np.mean([z["pua"] for z in v])), 4)) for t, v in sorted(by.items())}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
