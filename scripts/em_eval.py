"""Evaluation methods (EXPERIMENT_EVAL_MONITOR.md, E1-E4): splits and leakage, test size, label source, judge reliability."""
import collections, json, re, subprocess, sys, time, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from pathlib import Path
from dh_data import documents
warnings.filterwarnings("ignore")
OUT = Path("data/em"); OUT.mkdir(exist_ok=True); SESSION = "평가·모니터링 연구"; REP = 5


def progress(name, title, done, total, state="running", unit="단계"):
    subprocess.run(["python3", "scripts/job_progress.py", "em-" + name, "--session", SESSION, "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)


def lr(): return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)
def macro(y, p): return float(f1_score(y, p, average="macro"))


def predict(x, y, splits):
    p = np.empty(len(y), dtype=object); p[:] = None
    for a, b in splits:
        if len(set(y[a])) < 2: continue
        p[b] = lr().fit(x[a], y[a]).predict(x[b])
    return p


def designs(y, g, pub, year, seed):
    idx = np.arange(len(y)); k = 5
    out = {"무작위": list(StratifiedKFold(k, shuffle=True, random_state=seed).split(idx, y)),
           "누출 묶음": list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(idx, y, g)),
           "발행처": list(GroupKFold(k).split(idx, y, pub))}
    known = np.array([v is not None for v in year]); yr = np.array([v or 0 for v in year])
    early, late = idx[known & (yr <= 1915)], idx[known & (yr >= 1916)]
    out["시기 앞→뒤"] = [(early, late)]; out["시기 뒤→앞"] = [(late, early)]
    return out


def e1(docs, feats):
    res = {}
    keep = np.array([d["series"] in ("고대", "신") for d in docs])
    tasks = {"총서 구분": (np.array([d["series"] for d in docs]), keep), "12유형": (np.array([d["type"] for d in docs]), np.ones(len(docs), bool))}
    g = np.array([d["group"] for d in docs]); pub = np.array([d["publisher"] for d in docs]); year = [d["year"] for d in docs]
    for t, (y, m) in tasks.items():
        for f in ("어휘", "모두"):
            x = feats[f][m]; yy, gg, pp, ye = y[m], g[m], pub[m], [v for v, k in zip(year, m) if k]; row = collections.defaultdict(list)
            for seed in range(REP):
                for name, sp in designs(yy, gg, pp, ye, seed).items():
                    if name.startswith("시기") and seed: continue
                    p = predict(x, yy, sp); ok = np.array([v is not None for v in p]); row[name].append(macro(yy[ok], p[ok].astype(str)))
            res[f"{t}|{f}"] = {k: dict(f1=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for k, v in row.items()}
            print("E1", t, f, {k: v["f1"] for k, v in res[f"{t}|{f}"].items()}, flush=True)
    # passages
    rng = np.random.default_rng(0); texts, own, yb, gb = [], [], [], []
    for i, d in enumerate(docs):
        if d["series"] not in ("고대", "신"): continue
        k = d["key"].replace(" ", ""); starts = list(range(0, max(1, len(k) - 2000), 2000)); starts = sorted(rng.choice(starts, min(12, len(starts)), replace=False))
        for s in starts: texts.append(k[s:s + 2000]); own.append(i); yb.append(d["series"]); gb.append(d["group"])
    x = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=10, max_features=60000, sublinear_tf=True, dtype=np.float32).fit_transform(texts); yb, own, gb = np.array(yb), np.array(own), np.array(gb); idx = np.arange(len(yb)); row = collections.defaultdict(list)
    for seed in range(REP):
        for name, sp in {"대목 무작위": StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, yb), "책 단위": StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(idx, yb, own), "누출 묶음": StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(idx, yb, gb)}.items():
            p = predict(x, yb, list(sp)); row[name].append(macro(yb, p.astype(str)))
    res["대목|총서 구분"] = {k: dict(f1=round(float(np.mean(v)), 3), sd=round(float(np.std(v)), 3)) for k, v in row.items()}; res["대목 수"] = len(texts)
    print("E1 passages", res["대목|총서 구분"], flush=True)
    return res


def oof(x, y, g, seed=0): return predict(x, y, list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(x, y, g)))


def e2(docs, feats):
    y = np.array([d["type"] for d in docs]); g = np.array([d["group"] for d in docs]); pa, pb = oof(feats["모두"], y, g).astype(str), oof(feats["어휘"], y, g).astype(str)
    groups = sorted(set(g)); members = {k: np.where(g == k)[0] for k in groups}; rng = np.random.default_rng(1); out = {}
    for n in (20, 40, 80, 150, len(docs)):
        fa, diff, sig = [], [], 0
        for _ in range(1000):
            take = []; order = rng.permutation(groups) if n < len(docs) else rng.choice(groups, len(groups))
            for k in order:
                take.extend(members[k])
                if len(take) >= n: break
            take = np.array(take); fa.append(macro(y[take], pa[take])); diff.append(macro(y[take], pa[take]) - macro(y[take], pb[take]))
        fa, diff = np.array(fa), np.array(diff); lo, hi = np.percentile(fa, [2.5, 97.5])
        out[str(n)] = dict(ci_width=round(float(hi - lo), 3), mean=round(float(fa.mean()), 3), diff_mean=round(float(diff.mean()), 3), diff_sd=round(float(diff.std()), 3), same_sign=round(float(np.mean(np.sign(diff) == np.sign(diff.mean()))), 3))
        print("E2", n, out[str(n)], flush=True)
    full = dict(모두=macro(y, pa), 어휘=macro(y, pb))
    # books needed so that a 0.05 difference has a 95% interval excluding 0: sd scales ~ 1/sqrt(n); from the n=150 sd
    sd150 = out["150"]["diff_sd"]; need = int(np.ceil(150 * (1.96 * sd150 / .05) ** 2))
    return dict(by_n=out, full={k: round(v, 3) for k, v in full.items()}, books_for_005=need)


def norm(s): return re.sub(r"[^가-힣]", "", s or "")


def answers():
    out = collections.defaultdict(dict)
    for l in open("data/genres/results.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("status") == "ok" and not r["module"].startswith("check-") and isinstance(r.get("output"), dict): out[(r["model"], r["module"])][r["doc"]] = r["output"]
    return out


def e3(docs, feats, ans):
    from dh_data import TYPES
    short = {"영웅군담": "H", "역사연의": "W", "판소리계": "P", "고전애정혼사": "L", "고전가정가문": "F", "환상몽유신마": "S", "설화교훈모음": "E", "신소설가정": "N", "신소설애정혼사": "M", "계몽사회세태": "C", "근대연애비극": "R", "추리범죄모험": "D"}
    names = {k: TYPES[v] for k, v in short.items()}   # the models' option names (genre_models DEFS) -> the 12 types; '기록' is not a story type
    src = {"Claude": {d["id"]: d["type"] for d in docs}}
    for m, n in (("qwen", "Qwen"), ("gemma", "Gemma")): src[n] = {k: names.get(norm(v.get("main_type"))) for k, v in ans[(m, "base")].items()}
    src["두 모델 일치"] = {k: v for k, v in src["Qwen"].items() if v and v == src["Gemma"].get(k)}
    ids = [d["id"] for d in docs]; g = np.array([d["group"] for d in docs]); x = feats["모두"]; res = dict(score={}, kappa={}, n={})
    for a, la in src.items():
        m = np.array([bool(la.get(i)) for i in ids]); y = np.array([la.get(i) or "" for i in ids]); res["n"][a] = int(m.sum())
        p = oof(x[m], y[m], g[m]).astype(str); pid = np.array(ids)[m]
        for b, lb in src.items():
            k = np.array([bool(lb.get(i)) for i in pid])
            res["score"][f"{a}→{b}"] = round(macro(np.array([lb.get(i) for i in pid])[k].astype(str), p[k]), 3)
        for b, lb in src.items():
            common = [i for i in ids if la.get(i) and lb.get(i)]
            if a < b and len(common) > 30: res["kappa"][f"{a}|{b}"] = dict(k=round(float(cohen_kappa_score([la[i] for i in common], [lb[i] for i in common])), 3), n=len(common))
    print("E3", res, flush=True); return res


def flat(o):
    out = {}
    for k, v in o.items():
        if isinstance(v, (str, bool)) and not k.endswith("quote") and not (isinstance(v, str) and len(v) > 30): out[k] = str(v)
        elif isinstance(v, dict) and "present" in v: out[k] = str(bool(v["present"]))
    return out


def kap(a, b, k):
    """Cohen's kappa for int-coded labels (vectorised; 1.0 when only one label is used)."""
    n = len(a); c = np.bincount(a * k + b, minlength=k * k).reshape(k, k) / n; po = np.trace(c); pe = c.sum(0) @ c.sum(1)
    return 1.0 if pe >= 1 - 1e-12 else (po - pe) / (1 - pe)


def e4(docs, ans):
    group = {d["id"]: d["group"] for d in docs}; rng = np.random.default_rng(2); res = dict(fields={}, by_n={}, check={})
    for mod in sorted({m for _, m in ans}):
        q, gm = ans.get(("qwen", mod), {}), ans.get(("gemma", mod), {}); common = sorted(set(q) & set(gm) & set(group))
        if len(common) < 20: continue
        fq, fg = {i: flat(q[i]) for i in common}, {i: flat(gm[i]) for i in common}
        for field in sorted(set.intersection(*[set(fq[i]) & set(fg[i]) for i in common]) if common else []):
            a, b = [fq[i][field] for i in common], [fg[i][field] for i in common]
            if len(set(a + b)) < 2: continue
            codes = {v: j for j, v in enumerate(sorted(set(a + b)))}; a, b = np.array([codes[x] for x in a]), np.array([codes[x] for x in b]); K = len(codes)
            k = kap(a, b, K); gs = sorted({group[i] for i in common}); gi = np.array([gs.index(group[i]) for i in common]); mem = [np.where(gi == x)[0] for x in range(len(gs))]; boot = []
            for _ in range(1000):
                t = np.concatenate([mem[x] for x in rng.integers(0, len(gs), len(gs))]); boot.append(kap(a[t], b[t], K))
            widths = {}
            for n in (20, 40, 80):
                if n >= len(common): continue
                w = []
                for _ in range(200):
                    t = rng.choice(len(common), n, replace=False); inner = [kap(a[s2], b[s2], K) for s2 in (rng.choice(t, n) for _ in range(200))]
                    w.append(np.percentile(inner, 97.5) - np.percentile(inner, 2.5))
                widths[str(n)] = round(float(np.mean(w)), 3)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            res["fields"][f"{mod}.{field}"] = dict(kappa=round(float(k), 3), ci=[round(float(lo), 3), round(float(hi), 3)], n=len(common), agree=round(float(np.mean(a == b)), 3), width_by_n=widths)
    chk = collections.defaultdict(list)
    for l in open("data/genres/results.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r.get("status") == "ok" and r["module"].startswith("check-") and isinstance(r.get("output"), list):
            for c in r["output"]: chk[(r["model"], r.get("of"), c.get("key"), min(4, int((c.get("at") or 0) * 5)))].append(bool(c.get("shown")))
    by = lambda f: {str(k): dict(n=len(v), shown=round(float(np.mean(v)), 3)) for k, v in sorted(((kk, sum((chk[x] for x in chk if f(x) == kk), [])) for kk in {f(x) for x in chk}), key=lambda z: str(z[0]))}
    res["check"] = dict(by_judge=by(lambda x: f"{x[0]}가 {x[1]}를"), by_place=by(lambda x: f"{x[3] * 20}~{x[3] * 20 + 20}%"), by_key=by(lambda x: x[2]))
    print("E4", len(res["fields"]), res["check"]["by_judge"], flush=True); return res


def main():
    t = "1. 평가 방법: 분할·표본·정답 출처·판정 신뢰도"; progress("1-eval", t, 0, 4)
    docs = documents(); f = np.load("data/dh/features.npz", allow_pickle=True); order = {k: i for i, k in enumerate(f["ids"])}; sel = [order[d["id"]] for d in docs]
    feats = {"어휘": f["lex"][sel], "모두": f["all"][sel]}; ans = answers(); out = dict(started=time.strftime("%F %T"))
    out["E1"] = e1(docs, feats); progress("1-eval", t, 1, 4)
    out["E2"] = e2(docs, feats); progress("1-eval", t, 2, 4)
    out["E3"] = e3(docs, feats, ans); progress("1-eval", t, 3, 4)
    out["E4"] = e4(docs, ans); out["finished"] = time.strftime("%F %T")
    json.dump(out, open(OUT / "eval.json", "w"), ensure_ascii=False, indent=1); progress("1-eval", t, 4, 4, "done")


if __name__ == "__main__": main()
