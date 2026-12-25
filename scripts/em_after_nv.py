"""E5 (evaluation length), E6 (seed spread), M3 (early judgement from learning curves) on data/nv/models.jsonl. Waits until nv_models has finished."""
import collections, json, subprocess, sys, time
import numpy as np
from pathlib import Path
from scipy.stats import kendalltau, spearmanr
from dh_data import documents
from em_eval import progress

OUT = Path("data/em"); ROWS = Path("data/nv/models.jsonl"); TOTAL = 1404


def rows():
    return [json.loads(l) for l in ROWS.open(encoding="utf-8")]


def e5(R, typ):
    ref = [r for r in R if r["key"][0] == "ref"]; out = {}
    for k in (10000, 30000, 60000):
        full, part, by_type = [], [], collections.defaultdict(lambda: [[], []])
        for r in ref:
            for i, b in r["books"].items():
                n = int(k / 500); f = b["fine"]
                if len(f) <= n: continue           # short books are measured whole either way
                full.append(b["bpc"]); part.append(float(np.mean(f[:n]))); by_type[typ[i]][0].append(b["bpc"]); by_type[typ[i]][1].append(part[-1])
        ta = [np.mean(v[0]) for v in by_type.values()]; tb = [np.mean(v[1]) for v in by_type.values()]
        # sign of the difference between two seeds' reference models on the same book
        pair = collections.defaultdict(dict)
        for r in ref:
            for i, b in r["books"].items():
                if len(b["fine"]) > k / 500: pair[(r["key"][1], i)][r["key"][2]] = (b["bpc"], float(np.mean(b["fine"][:int(k / 500)])))
        same = [np.sign(v[1][0] - v[2][0]) == np.sign(v[1][1] - v[2][1]) for v in pair.values() if 1 in v and 2 in v]
        out[str(k)] = dict(books=len(full), spearman=round(float(spearmanr(full, part)[0]), 3), mean_gap=round(float(np.mean(np.array(part) - np.array(full))), 3), type_rank_tau=round(float(kendalltau(ta, tb)[0]), 3), seed_sign_same=round(float(np.mean(same)), 3) if same else None, pairs=len(same))
    print("E5", out, flush=True); return out


def gains(R, cat=None):
    """(field, name, fold, seed) -> {step: mean over common test books of control - own}.
    cat (book id -> {field: value}): only the test books of that category (the gain the protocol defines); without it all test books (the first, mixed version)."""
    arms = {}
    for r in R:
        if r["key"][0] in ("type", "period"): arms[tuple(r["key"])] = r
    out = {}
    for (field, name, arm, f, s), r in arms.items():
        if arm != "own" or (field, name, "control", f, s) not in arms: continue
        c = arms[(field, name, "control", f, s)]; g = {}
        for step in r["curve"]:
            a, b = r["curve"][step], c["curve"][step]; common = [i for i in a if i in b and (cat is None or cat.get(i, {}).get(field) == name)]
            if common: g[int(step)] = float(np.mean([b[i] - a[i] for i in common]))
        out[(field, name, f, s)] = g
    return out


def e6(G):
    cond = collections.defaultdict(list)
    for (field, name, f, s), g in G.items():
        if 400 in g: cond[(field, name)].append((s, f, g[400]))
    out = {}
    for (field, name), v in cond.items():
        per = {s: float(np.mean([x for s2, f, x in v if s2 == s])) for s in {x[0] for x in v}}; fold = {f: float(np.mean([x for s, f2, x in v if f2 == f])) for f in {x[1] for x in v}}
        vals = np.array(list(per.values())); m = float(np.mean([x for _, _, x in v]))
        out[f"{field}|{name}"] = dict(seeds={str(k): round(x, 4) for k, x in sorted(per.items())}, mean=round(m, 4), sd=round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else None,
                                       seed_flips=int(sum(np.sign(vals) != np.sign(m))), fold_flips=int(sum(np.sign(x) != np.sign(m) for x in fold.values())), single_runs_flip=round(float(np.mean([np.sign(x) != np.sign(m) for _, _, x in v])), 3))
    sds = [x["sd"] for x in out.values() if x["sd"] is not None]
    summary = dict(conditions=len(out), with_seed_flip=sum(x["seed_flips"] > 0 for x in out.values()), median_seed_sd=round(float(np.median(sds)), 4) if sds else None,
                   median_abs_gain=round(float(np.median([abs(x["mean"]) for x in out.values()])), 4), single_run_flip_rate=round(float(np.mean([x["single_runs_flip"] for x in out.values()])), 3))
    print("E6", summary, flush=True); return dict(conditions=out, summary=summary)


def m3(G, R):
    cond = collections.defaultdict(lambda: collections.defaultdict(list))
    for (field, name, f, s), g in G.items():
        for step, v in g.items(): cond[(field, name)][step].append(v)
    steps = sorted({s for c in cond.values() for s in c}); final = max(steps); mean = {k: {s: float(np.mean(v)) for s, v in c.items()} for k, c in cond.items()}
    out = dict(conditions={}, books={})
    for s in steps:
        ks = [k for k in mean if s in mean[k] and final in mean[k]]
        if not ks: continue
        a, b = [mean[k][s] for k in ks], [mean[k][final] for k in ks]; c4 = [k for k in ks if 400 in mean[k]]
        out["conditions"][str(s)] = dict(n=len(ks), sign_same_as_final=round(float(np.mean(np.sign(a) == np.sign(b))), 3), spearman_final=round(float(spearmanr(a, b)[0]), 3),
                                         sign_same_as_400=round(float(np.mean([np.sign(mean[k][s]) == np.sign(mean[k][400]) for k in c4])), 3) if c4 else None, mean_gain=round(float(np.mean(a)), 4))
    bk = [r for r in R if r["key"][0] == "book"]; steps_b = sorted({int(k) for r in bk for k in r["own_curve"]}); fb = max(steps_b) if steps_b else None
    for s in steps_b:
        v = [(float(r["mate_curve"][str(s)]) - float(r["own_curve"][str(s)]), float(r["mate_curve"][str(fb)]) - float(r["own_curve"][str(fb)])) for r in bk if str(s) in r["own_curve"] and str(fb) in r["own_curve"]]
        if v: a, b = zip(*v); out["books"][str(s)] = dict(n=len(v), mean_gain=round(float(np.mean(a)), 4), positive=round(float(np.mean(np.array(a) > 0)), 3), sign_same_as_final=round(float(np.mean(np.sign(a) == np.sign(b))), 3), spearman_final=round(float(spearmanr(a, b)[0]), 3))
    best = collections.Counter(max(r["own_curve"], key=lambda k: float(r["mate_curve"][k]) - float(r["own_curve"][k])) for r in bk)
    out["books_best_step"] = dict(best)
    print("M3", out["conditions"], out["books"], flush=True); return out


def main():
    t = "3. 서사 모델 뒤: 평가 길이·시드·조기 판정"; progress("3-after", t, 0, 3)
    while len(rows()) < TOTAL: time.sleep(300)
    R = rows(); typ = {d["id"]: d["type"] for d in documents()}; out = dict(started=time.strftime("%F %T"), rows=len(R))
    docs = documents(); cat = {d["id"]: dict(type=d["type"], period=next((k for k, (a, b) in {"1913년까지": (0, 1913), "1914~16": (1914, 1916), "1917~19": (1917, 1919), "1920년부터": (1920, 2000)}.items() if d["year"] and a <= d["year"] <= b), None)) for d in docs}
    out["E5"] = e5(R, typ); progress("3-after", t, 1, 3); G = gains(R, cat); out["E6_mixed"] = e6(gains(R))["summary"]
    out["E6"] = e6(G); progress("3-after", t, 2, 3)
    out["M3"] = m3(G, R); out["finished"] = time.strftime("%F %T")
    json.dump(out, open(OUT / "after_nv.json", "w"), ensure_ascii=False, indent=1); progress("3-after", t, 3, 3, "done")


if __name__ == "__main__": main()
