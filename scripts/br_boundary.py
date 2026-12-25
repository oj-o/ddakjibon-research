"""Boundary between the library's old-novel and new-novel series (EXPERIMENT_BOUNDARY_REUSE.md, part A). CPU only.
  br_boundary.py all   |  br_boundary.py story   (A6 again, when the open models have answered more)"""
import collections, json, re, subprocess, sys, warnings
import numpy as np
from joblib import Parallel, delayed
from pathlib import Path
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from dh_data import documents
from dh_learn import cv, folds, lr, macro
warnings.filterwarnings("ignore")
OUT = Path("data/br"); NEW, OLD = "신", "고대"; BOOT = 2000


def progress(name, title, done, total, state="running", unit="단계"):
    subprocess.run(["python3", "scripts/job_progress.py", "br-" + name, "--session", "경계와 본문 재사용", "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)


def ci(v): return [round(float(q), 3) for q in np.percentile(v, [2.5, 97.5])]


def groups_of(g): return [np.flatnonzero(g == i) for i in np.unique(g)]


def scaled(x):
    """One factor so that the mean squared distance from the mean is 100, as in dh_learn.rotate."""
    m = np.asarray(x.mean(0)).ravel(); return x * float(np.sqrt(100 / (1 - (m ** 2).sum())))


def fit(x, y, w=None): return LogisticRegression(C=1.0, class_weight="balanced", max_iter=400).fit(x, y, w)


def oof(make, x, y, g, repeats): return np.array(Parallel(16)(delayed(cv)(make, x, y, g, r) for r in range(repeats)))[:, :, 1]      # classes sort as 고대, 신


def f1ci(y, p, g, rng):
    wh = groups_of(g); b = []
    for _ in range(BOOT):
        k = np.concatenate([wh[i] for i in rng.integers(len(wh), size=len(wh))]); b.append(macro(y[k], p[k]))
    return dict(f1=round(float(macro(y, p)), 3), ci=ci(b), n=len(y))


def concordance(score, y, g, ok, rng):
    """Share of (old, new) pairs allowed by ok(i, j) in which the new one scores higher; groups resampled."""
    a, b = np.flatnonzero(y == OLD), np.flatnonzero(y == NEW); m = np.array([[bool(ok(i, j)) and g[i] != g[j] for j in b] for i in a]); win = (score[b][None] > score[a][:, None]) + .5 * (score[b][None] == score[a][:, None])
    ids = np.unique(g); ga, gb = np.searchsorted(ids, g[a]), np.searchsorted(ids, g[b]); v = []
    for _ in range(BOOT):
        c = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids)); w = c[ga][:, None] * c[gb][None] * m
        if w.sum(): v.append((w * win).sum() / w.sum())
    return dict(pairs=int(m.sum()), old=int(m.any(1).sum()), new=int(m.any(0).sum()), share=round(float((m * win).sum() / m.sum()), 3), ci=ci(v))


def erase(x, y, g, counts, seed):
    out = {k: np.empty(len(y), object) for k in counts}
    for a, b in folds(y, g, seed):
        m = fit(x[a], y[a]); sd = np.sqrt(np.asarray(x[a].multiply(x[a]).mean(0)).ravel() - np.asarray(x[a].mean(0)).ravel() ** 2); order = np.argsort(-np.abs(m.coef_[0]) * sd)
        for k in counts:
            keep = np.ones(x.shape[1], bool); keep[order[:k]] = False; out[k][b] = fit(x[a][:, keep], y[a]).predict(x[b][:, keep])
    return {k: macro(y, v.astype(str)) for k, v in out.items()}


def cuts(text, size, n, rng): return [text[s:s + size] for s in rng.integers(0, max(1, len(text) - size), size=n)]


def passage(keys, y, g, size, seed):
    """Trained on random passages of this length, tested on passages of unseen books."""
    rng = np.random.default_rng(seed); n = 8; x = [c for k in keys for c in cuts(k, size, n, rng)]; yy, gg = np.repeat(y, n), np.repeat(g, n); hit = np.empty(len(yy), object)
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 4) if size < 1000 else (2, 4), min_df=5, max_features=150000, sublinear_tf=True, dtype=np.float32)
    for a, b in folds(y, g, seed):
        a, b = (np.concatenate([np.arange(i * n, i * n + n) for i in q]) for q in (a, b)); ta = v.fit_transform([x[i] for i in a]); tb = v.transform([x[i] for i in b]); m = np.asarray(ta.mean(0)).ravel(); c = float(np.sqrt(100 / (1 - (m ** 2).sum()))); hit[b] = fit(ta * c, yy[a]).predict(tb * c)
    return macro(yy, hit.astype(str))


def windows(keys, y, g, seed, size=2000):
    """Every window of every book scored by a model that saw neither the book nor its group."""
    w = [[k[i:i + size] for i in range(0, max(1, len(k) - size // 2), size)] for k in keys]; own = np.concatenate([[i] * len(v) for i, v in enumerate(w)]); flat = [t for v in w for t in v]; out = np.zeros(len(flat))
    wt = 1 / np.bincount(own)[own]; wt *= len(wt) / wt.sum(); v = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=10, max_features=150000, sublinear_tf=True, dtype=np.float32)
    for a, b in folds(y, g, seed):
        a, b = np.flatnonzero(np.isin(own, a)), np.flatnonzero(np.isin(own, b)); ta = v.fit_transform([flat[i] for i in a]); tb = v.transform([flat[i] for i in b]); m = np.asarray(ta.mean(0)).ravel(); c = float(np.sqrt(100 / (1 - (m ** 2).sum()))); out[b] = fit(ta * c, y[own[a]], wt[a]).predict_proba(tb * c)[:, 1]
    return own, out


def marks(x, y, g, seed):
    rng = np.random.default_rng(seed); wh = groups_of(g); k = np.concatenate([wh[i] for i in rng.integers(len(wh), size=len(wh))]); return fit(x[k], y[k]).coef_[0].astype(np.float32)


def settings():
    got = collections.defaultdict(dict)
    for l in open("data/genres/results.jsonl"):
        r = json.loads(l)
        if r["module"] == "base" and r["status"] == "ok": got[r["doc"]][r["model"]] = r["output"]["setting"]
    side = {"옛 중국": "옛", "옛 한국": "옛", "상상 세계": "옛", "개화기 이후 한국": "새", "근대 외국": "새"}
    return {d: (side[v["qwen"]] if len({side.get(s) for s in v.values()}) == 1 and v.get("qwen") in side else None, len(v)) for d, v in got.items()}


def story(docs, style, y, g, rng):
    """Speech (style score, trained on the series) against story (the setting the two open models gave; a rule, not trained)."""
    s = settings(); side = np.array([s.get(d["id"], (None, 0))[0] or "" for d in docs]); speech = np.where(style > .5, "새", "옛"); cell = collections.defaultdict(list)
    for i, d in enumerate(docs):
        if side[i]: cell[f"{side[i]} 이야기·{speech[i]} 말씨"].append(i)
    types = np.array([d["type"] for d in docs]); use = np.flatnonzero(side != ""); ids = np.unique(g); odd = (side == "옛") & (speech == "새"); old = np.flatnonzero(side == "옛"); w = 1 / np.array([(g[old] == g[i]).sum() for i in old]); tests = {}
    for t in np.unique(types[old]):
        z = (types[old] == t); real = (w * z * odd[old]).sum() / (w * z).sum(); gt = {}; [gt.setdefault(g[i], []).append(k) for k, i in enumerate(old)]; blocks = list(gt.values()); null = []
        for _ in range(2000):
            q = np.zeros(len(old), bool); o = odd[old]; perm = rng.permutation(len(blocks)); val = np.array([o[b].mean() for b in blocks])[perm]; tt = np.array([z[b].any() for b in blocks]); null.append(val[tt].mean())
        real = np.mean([odd[old][b].mean() for b in blocks if z[b].any()]); tests[t] = dict(groups=int(sum(z[b].any() for b in blocks)), share=round(float(real), 3), expected=round(float(np.mean(null)), 3), p=round((1 + sum(v >= real - 1e-9 for v in null)) / 2001, 4))
    agree = {k: round(float(np.mean((a == "새") == (y[use] == NEW))), 3) for k, a in (("이야기와 총서", side[use]), ("말씨와 총서", speech[use]))}
    return dict(answered=int(len(use)), both_models=sum(v[1] == 2 for k, v in s.items()), agree=agree, speech_story=round(float((side[use] == speech[use]).mean()), 3), types=tests,
                cells={k: [dict(id=docs[i]["id"][-5:], title=docs[i]["title"], series=y[i], type=docs[i]["type"], year=docs[i]["year"], score=round(float(style[i]), 3)) for i in sorted(v, key=lambda i: -abs(style[i] - .5))] for k, v in cell.items()})


def main():
    rng = np.random.default_rng(0); T = "경계: 시기·발행처 통제, 지우기, 길이, 섞임"; everything = documents(); docs = [d for d in everything if d["series"] in (OLD, NEW)]; f = np.load("data/dh/features.npz"); at = {i: k for k, i in enumerate(f["ids"])}; pick = [at[d["id"]] for d in docs]; full, style = f["all"][pick], f["style"][pick]
    y = np.array([d["series"] for d in docs]); g = np.array([d["group"] for d in docs]); year = np.array([d["year"] or 0 for d in docs]); pub = np.array([re.sub(r"\W", "", d["publisher"].split(":")[0]) for d in docs]); pub[[p.startswith("發行者") or p.startswith("発") or "不明" in p for p in pub]] = ""
    keys = [d["key"].replace(" ", "") for d in docs]; styl = oof(lr, style, y, g, 5).mean(0)
    if sys.argv[1] == "story":
        out = json.load(open(OUT / "boundary.json")); out["a6"] = story(docs, styl, y, g, rng); json.dump(out, open(OUT / "boundary.json", "w"), ensure_ascii=False, indent=1); print(out["a6"]["agree"], out["a6"]["types"]); return
    step = [0]
    def tick(k, v): step[0] += 1; out[k] = v; json.dump(out, open(OUT / "boundary.json", "w"), ensure_ascii=False, indent=1); progress("1-boundary", "1. " + T, step[0], 8, "done" if step[0] == 8 else "running"); print(k, json.dumps(v, ensure_ascii=False)[:1500], flush=True)
    out = dict(n=len(docs), groups=len(set(g))); progress("1-boundary", "1. " + T, 0, 8)
    runs = oof(lr, full, y, g, 50); s = runs[:5].mean(0); names = np.array([OLD, NEW]); side = lambda p: names[(p > .5).astype(int)]
    near = lambda i, j: year[i] > 0 and year[j] > 0 and abs(year[i] - year[j]) <= 1; same = lambda i, j: pub[i] and pub[i] == pub[j]; a1 = {"모든 짝": concordance(s, y, g, lambda i, j: True, rng), "발행년 1년 안": concordance(s, y, g, near, rng), "같은 발행처": concordance(s, y, g, same, rng), "둘 다": concordance(s, y, g, lambda i, j: near(i, j) and same(i, j), rng),
          "발행년 1년 안 (발행년 점수만)": concordance(year.astype(float), y, g, near, rng)}
    def held(test, train=None):
        tr = np.flatnonzero(~test & ~np.isin(g, g[test]) if train is None else train & ~np.isin(g, g[test])); return lr().fit(full[tr], y[tr]).predict(full[test]), len(tr)
    big = [p for p, n in collections.Counter(pub).items() if p and n >= 8]; pr = np.empty(len(y), object)
    for p in big: pr[pub == p] = held(pub == p)[0]
    m = np.isin(pub, big); a1["발행처 빼고 배우기"] = {**f1ci(y[m], pr[m].astype(str), g[m], rng), "publishers": {p: [int((pub == p).sum()), round(float((pr[pub == p] == y[pub == p]).mean()), 2)] for p in big}}
    early, late = (year > 0) & (year <= 1915), year >= 1916
    for k, te, tr in (("1915년까지로 1916년부터", late, early), ("1916년부터로 1915년까지", early, late)): q, n = held(te, tr); a1[k] = {**f1ci(y[te], q, g[te], rng), "train": n}
    tick("a1", a1)
    mid = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, max_df=.9, max_features=150000, sublinear_tf=True, dtype=np.float32); whole = scaled(mid.fit_transform(keys)); grams = mid.get_feature_names_out()
    centre = scaled(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, max_df=.9, max_features=150000, sublinear_tf=True, dtype=np.float32).fit_transform([k[len(k) // 5:len(k) * 4 // 5] for k in keys])); ks = [0, 100, 300, 1000, 3000, 10000, 30000, 100000]; er = Parallel(5)(delayed(erase)(whole, y, g, ks, r) for r in range(5))
    sid = oof(lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=400), centre, y, g, 5)
    tick("a2", {"가운데만": round(float(np.mean([macro(y, side(p)) for p in sid])), 3), "features": whole.shape[1], "지운 수": {k: [round(float(np.mean([e[k] for e in er])), 3), round(float(np.std([e[k] for e in er])), 3)] for k in ks}})
    sizes = [100, 300, 1000, 3000, 10000]; v = Parallel(5)(delayed(passage)(keys, y, g, z, r) for z in sizes for r in range(3)); tick("a3", {z: [round(float(np.mean(v[i * 3:i * 3 + 3])), 3), round(float(np.std(v[i * 3:i * 3 + 3])), 3)] for i, z in enumerate(sizes)})
    w = Parallel(5)(delayed(windows)(keys, y, g, r) for r in range(5)); own = w[0][0]; score = np.mean([b for _, b in w], 0); books = []
    for i, d in enumerate(docs):
        p = score[own == i]; hi = p > .5; turns = int((hi[1:] != hi[:-1]).sum()); null = [int((q[1:] != q[:-1]).sum()) for q in (rng.permutation(hi) for _ in range(1000))]; books.append(dict(id=d["id"][-5:], title=d["title"], series=y[i], type=d["type"], year=d["year"], share=round(float(hi.mean()), 3), n=len(p), turns=turns, p_blocks=round((1 + sum(q <= turns for q in null)) / 1001, 4), windows=[round(float(q), 2) for q in p]))
    mixed = [b for b in books if .2 <= b["share"] <= .8]; ps = sorted(b["p_blocks"] for b in mixed); ok = max([p for k, p in enumerate(ps, 1) if p <= .05 * k / len(ps)], default=0); tick("a4", dict(size=2000, mixed=len(mixed), in_blocks=sum(b["p_blocks"] <= ok for b in mixed), by_type={t: [sum(b["type"] == t for b in mixed), sum(b["type"] == t for b in books)] for t in sorted({b["type"] for b in books})}, window_f1=round(float(macro(y[own], side(score))), 3), books=books))
    other = {"선형 SVM": LinearSVC(C=.01, class_weight="balanced"), "최근접 이웃": KNeighborsClassifier(5), "랜덤 포레스트": RandomForestClassifier(500, class_weight="balanced_subsample", n_jobs=1, random_state=0)}; votes = {k: side(oof(lambda m=m: __import__("sklearn.base", fromlist=["clone"]).clone(m), full, y, g, 5).mean(0)) for k, m in other.items()}; nn = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open("data/dh/neural.jsonl"):
        r = json.loads(l)
        if r["key"][:2] == ["분류", "총서 구분"]:
            for i, p in zip(r["ids"], r["prob"]): nn[r["key"][2]][i].append(p[r["names"].index(NEW)])
    full_id = {d["id"][-5:]: d["id"] for d in docs}
    for k, v in nn.items(): get = {str(i)[-5:]: np.mean(p) for i, p in v.items()}; votes["신경망 " + k] = np.array([names[int(get[d["id"][-5:]] > .5)] if d["id"][-5:] in get else "" for d in docs])
    away = (np.array([side(r) for r in runs]) != y).mean(0); tell = []
    for i, d in enumerate(docs):
        n = sum(v[i] != y[i] and v[i] != "" for v in votes.values())
        if away[i] >= .5 or n >= 4: tell.append(dict(id=d["id"][-5:], title=d["title"], series=y[i], type=d["type"], year=d["year"], publisher=d["publisher"], away=round(float(away[i]), 2), methods=n, score=round(float(runs[:, i].mean()), 3), windows=books[i]["share"], sure=bool(away[i] >= .95 and n >= 5)))
    tick("a5", dict(methods=list(votes), each={k: round(float(macro(y, v)), 3) for k, v in votes.items() if (v != "").all()}, sure=sum(t["sure"] for t in tell), books=sorted(tell, key=lambda t: (-t["sure"], t["series"], -t["away"]))))
    tick("a6", story(docs, styl, y, g, rng))
    a7 = {}
    for name, q in (("모두", s), ("문체", styl)):
        for z in (OLD, NEW):
            k = np.flatnonzero((y == z) & (year > 0) & (year <= 1926)); wh = groups_of(g[k]); b = [spearmanr(year[k][j], q[k][j])[0] for j in (np.concatenate([wh[i] for i in rng.integers(len(wh), size=len(wh))]) for _ in range(BOOT))]; a7[f"{name}·{z}"] = dict(n=len(k), rho=round(float(spearmanr(year[k], q[k])[0]), 3), ci=ci(b), by_year={int(t): [int((year[k] == t).sum()), round(float(q[k][year[k] == t].mean()), 3)] for t in np.unique(year[k])})
    tick("a7", a7)
    c = np.array(Parallel(16)(delayed(marks)(whole, y, g, r) for r in range(200))); firm = np.abs(np.sign(c).mean(0)) >= .95; mean = c.mean(0) * np.sqrt(np.asarray(whole.multiply(whole).mean(0)).ravel()); words = collections.defaultdict(collections.Counter)
    from genre_reuse import flat
    vocab = collections.Counter(q for d in docs for q in d["plain"].split() if 2 <= len(q) <= 9); keyed = [(flat(q, ready=True), q, n) for q, n in vocab.most_common(60000)]; a8 = {}
    for z, sg in ((OLD, -1), (NEW, 1)):
        chosen = []
        for i in np.argsort(-sg * mean):
            if firm[i] and not any(grams[i] in q or q in grams[i] for q in chosen): chosen.append(grams[i])
            if len(chosen) == 40: break
        rate = lambda q, t: round(float(np.mean([k.count(q) / len(k) * 1e4 for k, u in zip(keys, y) if u == t])), 2); a8[z] = [dict(gram=q, per10k={t: rate(q, t) for t in (OLD, NEW)}, words=[b for a, b, n in sorted((t for t in keyed if q in t[0]), key=lambda t: -t[2])[:4]]) for q in chosen]
    tick("a8", dict(firm=int(firm.sum()), features=len(grams), marks=a8))


if __name__ == "__main__": main()
