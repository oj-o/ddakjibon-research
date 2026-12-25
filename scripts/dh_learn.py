"""Supervised learning with grouped cross-validation: library series, 12 types, publisher, publication year."""
import collections, json, re, sys, warnings
import numpy as np, scipy.sparse as sp
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from dh_data import OUT, documents, progress, unknown
warnings.filterwarnings("ignore")
REPEATS, FOLDS, SHUFFLES, BOOT = 5, 5, 200, 2000
FEATURES = ["문체", "표기", "어휘", "의미", "모두"]


def rotate(x):
    """The same geometry in at most n dimensions: linear models on it equal those on x. Centred; mean squared norm 100 (fixed beforehand)."""
    k = (x @ x.T).toarray() if sp.issparse(x) else x @ x.T
    n = len(k); h = np.eye(n) - 1 / n; k = h @ k @ h
    w, v = np.linalg.eigh(k); keep = w > w.max() * 1e-9
    z = v[:, keep] * np.sqrt(w[keep])
    return z[:, ::-1] * np.sqrt(100 / (z ** 2).sum(1).mean())


def features(docs):
    """No label is used. Word weights see all books (test books without labels included)."""
    keys, kept = [d["key"] for d in docs], [d["kept"] for d in docs]
    c = CountVectorizer(analyzer="char", ngram_range=(1, 3), min_df=.5).fit(keys); m = c.transform(keys)
    ok = np.array([" " not in g for g in c.get_feature_names_out()]); m = m[:, ok]
    top = np.argsort(-np.asarray(m.sum(0)).ravel())[:300]
    style = m[:, top].toarray() / np.array([len(k) for k in keys])[:, None]
    style = (style - style.mean(0)) / style.std(0)
    ends = np.array([[len(re.findall(p, d["plain"])) / len(d["key"]) * 1e4 for p in ("더라", "[이니]라", "[가-힣]다[ .。]", "소셔", "하오", "지라", "노라", "는고")] for d in docs])
    ends = (ends - ends.mean(0)) / (ends.std(0) + 1e-9)
    style = np.hstack([style, ends * 2])
    tf = lambda n: TfidfVectorizer(analyzer="char", ngram_range=n, min_df=5, max_df=.9, max_features=150000, sublinear_tf=True, dtype=np.float32)
    spell = tf((1, 3)).fit_transform(kept)
    lex = tf((2, 4)); words = lex.fit_transform(keys)
    sem = np.load(OUT / "kure.npz"); order = {i: k for k, i in enumerate(sem["ids"])}
    mean = sem["x"][[order[d["id"]] for d in docs]].mean(1)
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    f = {"문체": rotate(style), "표기": rotate(spell), "어휘": rotate(words), "의미": rotate(mean)}
    f["모두"] = np.hstack([f[k] / 2 for k in ("문체", "표기", "어휘", "의미")])
    return f, words, lex, CountVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, max_df=.9, max_features=150000).fit_transform(keys)


def lr(): return LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000)


def folds(y, g, seed): return list(StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed).split(y, y, g))


def cv(make, x, y, g, seed):
    """Out-of-fold class scores (n x classes), or predictions as one-hot for models without probabilities."""
    names = np.unique(y); out = np.zeros((len(y), len(names)))
    for a, b in folds(y, g, seed):
        m = make().fit(x[a], y[a])
        p = m.predict_proba(x[b]) if hasattr(m, "predict_proba") else (m.predict(x[b])[:, None] == m.classes_).astype(float)
        out[np.ix_(b, np.searchsorted(names, m.classes_))] = p
    return out


def macro(y, p): return f1_score(y, p, average="macro")


def evaluate(scores, y, g, rng):
    names = np.unique(y); preds = [names[p.argmax(1)] for p in scores]; mean = np.mean(scores, 0)
    ids = np.unique(g); where = [np.flatnonzero(g == i) for i in ids]; boot = []
    for _ in range(BOOT):
        k = np.concatenate([where[i] for i in rng.integers(len(ids), size=len(ids))])
        if len(np.unique(y[k])) == len(names): boot.append(np.mean([macro(y[k], p[k]) for p in preds]))
    second = np.argsort(-mean, 1)[:, :2]
    return dict(f1=round(float(np.mean([macro(y, p) for p in preds])), 4), ci=[round(float(q), 4) for q in np.percentile(boot, [2.5, 97.5])],
                accuracy=round(float(np.mean([(y == p).mean() for p in preds])), 4), top2=round(float(np.mean([y[i] in names[second[i]] for i in range(len(y))])), 4)), boot


def difference(a, b, y, g, seed=7):
    """Paired group bootstrap of macro F1 (a - b)."""
    rng = np.random.default_rng(seed); names = np.unique(y); ids = np.unique(g); where = [np.flatnonzero(g == i) for i in ids]
    pa, pb = ([names[p.argmax(1)] for p in s] for s in (a, b)); d = []
    f = lambda p, k: np.mean([macro(y[k], q[k]) for q in p])
    for _ in range(BOOT):
        k = np.concatenate([where[i] for i in rng.integers(len(ids), size=len(ids))])
        if len(np.unique(y[k])) == len(names): d.append(f(pa, k) - f(pb, k))
    al = np.arange(len(y))
    return dict(diff=round(float(f(pa, al) - f(pb, al)), 4), ci=[round(float(q), 4) for q in np.percentile(d, [2.5, 97.5])])


def shuffled(x, y, g, seed):
    """Labels moved between groups of equal size; within-group patterns are kept."""
    rng = np.random.default_rng(1000 + seed); z = y.copy(); by = collections.defaultdict(list)
    for i in np.unique(g): by[(g == i).sum()].append(np.flatnonzero(g == i))
    for same in by.values():
        for a, b in zip(same, rng.permutation(len(same))): z[a] = y[same[b]]
    p = cv(lr, x, z, g, 0); return macro(z, np.unique(z)[p.argmax(1)])


def main():
    docs = documents(); f, words, lex, counts = features(docs); rng = np.random.default_rng(0)
    g = np.array([d["group"] for d in docs]); out = dict(n=len(docs), groups=len(set(g)), tasks={}, features={k: v.shape[1] for k, v in f.items()})
    year = np.array([d["year"] or 0 for d in docs]); pub = np.array([d["publisher"].split(":")[0].strip() for d in docs])
    years = np.where(year > 0, year, np.median(year[year > 0]))[:, None]; top = [p for p, n in collections.Counter(pub).most_common() if n >= 3]
    meta = np.hstack([(years - years.mean()) / years.std() * 3, 3. * (pub[:, None] == np.array(top))])
    size = np.log([[len(d["key"])] for d in docs]); size = (size - size.mean()) / size.std()
    named = collections.Counter(p for p in pub if not unknown(p)); pubs = {p for p, n in named.items() if n >= 9}
    tasks = {"총서 구분": (np.array([d["series"] for d in docs]), np.array([d["series"] in ("고대", "신") for d in docs])),
             "12유형": (np.array([d["type"] for d in docs]), np.ones(len(docs), bool)), "발행처": (pub, np.array([p in pubs for p in pub]))}
    jobs = len(tasks) * (len(FEATURES) + 7) + 1; done = 0
    kinds = np.array([d["type"] for d in docs]); known = np.hstack([meta[:, :1], 3. * (kinds[:, None] == np.unique(kinds))])
    oof = {}
    for task, (label, use) in tasks.items():
        y, gg = label[use], g[use]; res = {}; keep = {}
        plans = [("최다 범주", None, None), ("책 길이", lr, size)] + ([("유형·발행년", lr, known)] if task == "발행처" else [("서지(발행년·발행처)", lr, meta)])
        plans += [(k, lr, f[k]) for k in FEATURES]
        plans += [("선형 SVM·모두", lambda: LinearSVC(C=.01, class_weight="balanced"), f["모두"]), ("최근접 이웃·모두", lambda: KNeighborsClassifier(5), f["모두"]),
                  ("랜덤 포레스트·모두", lambda: RandomForestClassifier(500, class_weight="balanced_subsample", n_jobs=4, random_state=0), f["모두"]), ("나이브 베이즈·어휘", lambda: ComplementNB(), counts)]
        for name, make, x in plans:
            if make is None:
                big = collections.Counter(y).most_common(1)[0]; res[name] = dict(f1=round(float(macro(y, np.full(len(y), big[0]))), 4), accuracy=round(big[1] / len(y), 4))
            else:
                scores = Parallel(5)(delayed(cv)(make, x[use], y, gg, r) for r in range(REPEATS))
                res[name], _ = evaluate(scores, y, gg, rng); keep[name] = scores
            done += 1; progress("2-learn", "2. 분류 학습과 교차검증", done, jobs); print(task, name, res[name], flush=True)
        null = Parallel(16)(delayed(shuffled)(f["모두"][use], y, gg, i) for i in range(SHUFFLES))
        real = res["모두"]["f1"]; info = dict(n=int(use.sum()), classes=dict(collections.Counter(y.tolist())), results=res, shuffled=dict(mean=round(float(np.mean(null)), 4), max=round(float(max(null)), 4), p=round((1 + sum(v >= real for v in null)) / (SHUFFLES + 1), 4)))
        pairs = {"총서 구분": [("모두", "서지(발행년·발행처)"), ("모두", "책 길이")], "12유형": [("어휘", "문체"), ("의미", "문체"), ("모두", "어휘"), ("모두", "의미"), ("모두", "서지(발행년·발행처)")], "발행처": [("표기", "어휘"), ("모두", "유형·발행년")]}[task]
        info["compare"] = {f"{a} − {b}": difference(keep[a], keep[b], y, gg) for a, b in pairs}
        names = np.unique(y); mean = np.mean(keep["모두"], 0); pred = names[mean.argmax(1)]
        info["names"] = names.tolist(); info["confusion"] = confusion_matrix(y, pred, labels=names).tolist(); info["per_class"] = {n: round(float(v), 3) for n, v in zip(names, f1_score(y, pred, average=None, labels=names))}
        votes = {k: names[np.mean(keep[k], 0).argmax(1)] for k in FEATURES}; idx = np.flatnonzero(use)
        info["books"] = [dict(id=docs[i]["id"], title=docs[i]["title"], label=str(y[j]), predicted=str(pred[j]), p_label=round(float(mean[j, list(names).index(y[j])]), 3), p=round(float(mean[j].max()), 3),
                              second=str(names[np.argsort(-mean[j])[1]]), votes={k: str(v[j]) for k, v in votes.items()}) for j, i in enumerate(idx)]
        out["tasks"][task] = info; oof[task] = mean
        print(task, info["shuffled"], info["compare"], info["per_class"], flush=True)
    # what separates the classes: coefficients of the vocabulary model fitted on all books, in word space
    grams = lex.get_feature_names_out(); x = words.toarray() if False else words
    marks = {}
    for task in ("총서 구분", "12유형"):
        y, use = tasks[task]; m = LogisticRegression(C=100, class_weight="balanced", max_iter=1000).fit(x[use], y[use])
        co = m.coef_ if len(m.classes_) > 2 else np.vstack([-m.coef_[0], m.coef_[0]])
        marks[task] = {str(c): [grams[i] for i in np.argsort(-w)[:60] if " " not in grams[i]][:40] for c, w in zip(m.classes_, co)}
    out["marks"] = marks
    # year
    ok = (year > 0) & (year <= 1926); y = year[ok].astype(float); gg = g[ok]; series = np.array([d["series"] for d in docs])[ok]; res = {}
    cls = lambda z: (z[:, None] == np.unique(z)).astype(float)
    mats = {"중앙값": None, "총서 구분만": cls(series), "유형만": cls(kinds[ok]), "발행처만": meta[ok][:, 1:], **{k: f[k][ok] for k in FEATURES}}; predy = {}
    for name, x in mats.items():
        ps = []
        for r in range(REPEATS):
            p = np.zeros(len(y))
            for a, b in GroupKFold(FOLDS, shuffle=True, random_state=r).split(y, y, gg):
                if x is None: p[b] = np.median(y[a])
                else:
                    mu = y[a].mean(); p[b] = mu + Ridge(alpha=100 if x.shape[1] > 60 else 1).fit(x[a], y[a] - mu).predict(x[b])
            ps.append(p)
        p = np.mean(ps, 0); predy[name] = p
        ids = np.unique(gg); wh = [np.flatnonzero(gg == i) for i in ids]; e = np.abs(p - y); bt = [np.mean(e[np.concatenate([wh[i] for i in rng.integers(len(ids), size=len(ids))])]) for _ in range(BOOT)]
        res[name] = dict(mae=round(float(e.mean()), 3), ci=[round(float(q), 3) for q in np.percentile(bt, [2.5, 97.5])], r=round(float(np.corrcoef(p, y)[0, 1]), 3) if p.std() > 1e-6 else None)
        print("발행년", name, res[name], flush=True)
    idx = np.flatnonzero(ok); p = predy["모두"]
    out["year"] = dict(n=len(y), results=res, books=sorted([dict(id=docs[i]["id"], title=docs[i]["title"], year=int(y[j]), predicted=round(float(p[j]), 1)) for j, i in enumerate(idx)], key=lambda b: b["predicted"] - b["year"]))
    json.dump(out, open(OUT / "learn.json", "w"), ensure_ascii=False, indent=1)
    np.savez(OUT / "features.npz", ids=[d["id"] for d in docs], **{{"문체": "style", "표기": "spell", "어휘": "lex", "의미": "sem", "모두": "all"}[k]: v for k, v in f.items()})
    progress("2-learn", "2. 분류 학습과 교차검증", jobs, jobs, "done")


if __name__ == "__main__":
    main()
