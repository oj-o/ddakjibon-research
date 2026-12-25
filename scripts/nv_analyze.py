"""Part 1 of EXPERIMENT_NARRATIVE.md on data/nv/models.jsonl: genre and period gains (in and out of the category), book individuality and overfitting, surprise curves.
Statistics: each test book once per seed; values averaged over seeds per book; 95% intervals and sign-flip p-values by leakage group; Holm over the 12 types and over the 4 periods."""
import collections, json
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from dh_data import documents

OUT = Path("data/nv"); B = 4000; RNG = np.random.default_rng(11)
PERIODS = {"1913년까지": (0, 1913), "1914~16": (1914, 1916), "1917~19": (1917, 1919), "1920년부터": (1920, 2000)}
period = lambda d: next((k for k, (a, b) in PERIODS.items() if d["year"] and a <= d["year"] <= b), None)


def group_stats(vals, groups):
    """Mean, 95% interval and two-sided sign-flip p over groups (vals per book)."""
    v, g = np.asarray(vals, float), np.asarray(groups); u = sorted(set(g)); idx = [np.where(g == x)[0] for x in u]; gm = np.array([v[i].sum() for i in idx]); gn = np.array([len(i) for i in idx])
    m = v.mean(); boot = []
    for _ in range(B):
        k = RNG.integers(0, len(u), len(u)); boot.append(gm[k].sum() / gn[k].sum())
    flips = RNG.choice([-1, 1], (B, len(u))); null = (flips * gm).sum(1) / gn.sum()
    return dict(mean=round(float(m), 4), ci=[round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)], p=round(float((np.abs(null) >= abs(m)).mean() + 1 / B), 4), books=len(v), groups=len(u))


def holm(d):
    keys = sorted(d, key=lambda k: d[k]["p"]); m = len(keys); run = 0
    for i, k in enumerate(keys): run = max(run, min(1, d[k]["p"] * (m - i))); d[k]["p_holm"] = round(run, 4)
    return d


def main():
    docs = {d["id"]: d for d in documents()}
    for d in docs.values(): d["period"] = period(d)
    R = [json.loads(l) for l in open(OUT / "models.jsonl", encoding="utf-8")]
    arms = {tuple(r["key"]): r for r in R if r["key"][0] in ("type", "period")}
    out = dict(rows=len(R))
    # ---- genre and period gains, per book (in / out of the category), averaged over seeds
    for field in ("type", "period"):
        names = sorted({k[1] for k in arms if k[0] == field}); res = {}; curves = {}
        for name in names:
            per = collections.defaultdict(lambda: collections.defaultdict(list))   # (in/out) -> book -> [gains at main step]
            curve = collections.defaultdict(lambda: collections.defaultdict(list))  # step -> in/out -> list of run means
            for (f, n, arm, fold, seed), r in arms.items():
                if f != field or n != name or arm != "own" or (f, n, "control", fold, seed) not in arms: continue
                c = arms[(f, n, "control", fold, seed)]
                for i, own in r["books"].items():
                    if i in c["books"] and i in docs: per["in" if docs[i][field] == name else "out"][i].append(float(c["books"][i]) - float(own))
                for step in r["curve"]:
                    a, b = r["curve"][step], c["curve"][step]
                    for side in ("in", "out"):
                        v = [b[i] - a[i] for i in a if i in b and i in docs and (docs[i][field] == name) == (side == "in")]
                        if v: curve[int(step)][side].append(float(np.mean(v)))
            res[name] = {side: group_stats([np.mean(v) for v in per[side].values()], [docs[i]["group"] for i in per[side]]) for side in ("in", "out") if per[side]}
            curves[name] = {str(s): {side: round(float(np.mean(v)), 4) for side, v in curve[s].items()} for s in sorted(curve)}
        holm({k: v["in"] for k, v in res.items() if "in" in v})
        out[field] = dict(gains=res, curves=curves)
        print(field, {k: (v["in"]["mean"], v["in"]["ci"], v["in"]["p_holm"], v["out"]["mean"]) for k, v in res.items()}, flush=True)
    # ---- book individuality and overfitting (late 40% of the book)
    bk = collections.defaultdict(list)
    for r in R:
        if r["key"][0] == "book": bk[r["key"][1]].append(r)
    steps = ["10", "20", "40", "80", "160"]; rows = []
    for i, rs in bk.items():
        if i not in docs: continue
        own = np.mean([[float(r["own_curve"][s]) for s in steps] for r in rs], 0); mate = np.mean([[float(r["mate_curve"][s]) for s in steps] for r in rs], 0); ref = np.mean([r["ref"] for r in rs])
        rows.append(dict(id=i, type=docs[i]["type"], group=docs[i]["group"], size=rs[0]["size"], ref=ref, own=own, mate=mate))
    books = {}
    books["own_vs_ref"] = {s: group_stats([b["ref"] - b["own"][k] for b in rows], [b["group"] for b in rows]) for k, s in enumerate(steps)}
    books["individuality"] = {s: group_stats([b["mate"][k] - b["own"][k] for b in rows], [b["group"] for b in rows]) for k, s in enumerate(steps)}
    books["mate_vs_ref"] = {s: group_stats([b["ref"] - b["mate"][k] for b in rows], [b["group"] for b in rows]) for k, s in enumerate(steps)}
    best = collections.Counter(steps[int(np.argmin(b["own"]))] if min(b["own"]) < b["ref"] else "0" for b in rows); books["best_step_own"] = dict(best)
    books["by_type"] = {}
    for t in sorted({b["type"] for b in rows}):
        sel = [b for b in rows if b["type"] == t]
        books["by_type"][t] = dict(n=len(sel), individuality_40=group_stats([b["mate"][2] - b["own"][2] for b in sel], [b["group"] for b in sel]), own_vs_ref_20=round(float(np.mean([b["ref"] - b["own"][1] for b in sel])), 4), own_vs_ref_160=round(float(np.mean([b["ref"] - b["own"][4] for b in sel])), 4))
    books["size_vs_individuality"] = round(float(spearmanr([b["size"] for b in rows], [b["mate"][2] - b["own"][2] for b in rows])[0]), 3)
    books["size_vs_overfit"] = round(float(spearmanr([b["size"] for b in rows], [b["own"][4] - b["ref"] for b in rows])[0]), 3)
    out["books"] = books; print("books", books["own_vs_ref"]["20"], books["own_vs_ref"]["160"], books["individuality"]["40"], books["best_step_own"], flush=True)
    # ---- reference model: distance from the ddakjibon average, domain gain over the outside model, surprise curves
    ref = collections.defaultdict(list)
    for r in R:
        if r["key"][0] == "ref":
            for i, b in r["books"].items(): ref[i].append(b)
    per = []
    for i, bs in ref.items():
        if i not in docs: continue
        cv = np.mean([b["curve"] for b in bs], 0); per.append(dict(id=i, type=docs[i]["type"], series=docs[i]["series"], group=docs[i]["group"], bpc=np.mean([b["bpc"] for b in bs]), outside=np.mean([b["outside"] for b in bs]), curve=cv - cv.mean()))
    out["reference"] = {t: dict(n=len(s), bpc=round(float(np.mean([p["bpc"] for p in s])), 3), domain_gain=round(float(np.mean([p["outside"] - p["bpc"] for p in s])), 3), curve=[round(float(x), 3) for x in np.mean([p["curve"] for p in s], 0)])
                        for t in sorted({p["type"] for p in per}) for s in [[p for p in per if p["type"] == t]]}
    # curve shape: is the type mean curve further from flat than with the 20 parts shuffled inside each book?
    shape = {}
    for t in out["reference"]:
        cs = np.array([p["curve"] for p in per if p["type"] == t]); obs = float((cs.mean(0) ** 2).sum()); null = []
        for _ in range(1000): null.append(float((np.array([RNG.permutation(c) for c in cs]).mean(0) ** 2).sum()))
        shape[t] = dict(strength=round(obs, 4), p=round(float((np.array(null) >= obs).mean() + 1 / 1000), 4), opening=round(float(cs[:, 0].mean()), 3), ending=round(float(cs[:, -1].mean()), 3))
    out["curve_shape"] = holm(shape)
    for s in ("고대", "신"):
        sel = [p for p in per if p["series"] == s]; out.setdefault("opening_by_series", {})[s] = group_stats([p["curve"][0] for p in sel], [p["group"] for p in sel])
    out["opening_difference"] = round(out["opening_by_series"]["신"]["mean"] - out["opening_by_series"]["고대"]["mean"], 4)
    print("shape", {k: (v["opening"], v["p_holm"]) for k, v in shape.items()}, out["opening_by_series"], flush=True)
    json.dump(out, open(OUT / "analysis_models.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__": main()
