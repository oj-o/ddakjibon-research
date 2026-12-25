"""R4-c of the Rust study (EXPERIMENT_RUST.md): multiverse / specification curve for two conclusions of the type-and-boundary
studies. CPU only, 8 workers. Writes data/rs/methods_multiverse.json.

Conclusion 1 (boundary, dh_learn task 총서 구분): macro F1 of 고대 vs 신 under grouped folds is above what shuffled labels reach.
Conclusion 2 (12 types): vocabulary (char n-gram TF-IDF) beats style (frequent short n-gram rates and sentence endings).

Choices varied (all crossed):
- vocabulary features: n-gram range (1,2) (1,3) (2,3) (2,4) (1,4) (3,5); max features 5k 20k 50k 150k; sublinear tf yes/no; min_df 2/5.
- style features: top 100/300/1000 frequent n-grams; n-grams (1,2)/(1,3); with/without the 8 sentence endings.
- model: logistic regression, C 0.01 0.1 1 10 (class_weight balanced as in dh_learn).
- folds: StratifiedGroupKFold(5) on leakage groups, seeds 0-9 (boundary) / 0-4 (types).
Every feature matrix is rotated as dh_learn.rotate (same Gram matrix, so the L2 logistic regression is the same model; this is
what makes thousands of fits cheap: 303 dense dimensions instead of up to 150,000 sparse ones).
Null: labels moved between leakage groups of equal size (dh_learn.shuffled), 100 shuffles for 4 specifications per task."""
import collections, itertools, json, re, sys, time, warnings
import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
sys.path.insert(0, "scripts")
from dh_data import documents
from dh_learn import rotate
warnings.filterwarnings("ignore")
ENDS = ("더라", "[이니]라", "[가-힣]다[ .。]", "소셔", "하오", "지라", "노라", "는고")


def lex(keys, ng, mf, sub, mindf):
    return rotate(TfidfVectorizer(analyzer="char", ngram_range=ng, min_df=mindf, max_df=.9, max_features=mf, sublinear_tf=sub, dtype=np.float32).fit_transform(keys))


def style(docs, top, ng, ends):
    keys = [d["key"] for d in docs]; c = CountVectorizer(analyzer="char", ngram_range=ng, min_df=.5).fit(keys); m = c.transform(keys)
    ok = np.array([" " not in g for g in c.get_feature_names_out()]); m = m[:, ok]; t = np.argsort(-np.asarray(m.sum(0)).ravel())[:top]
    s = m[:, t].toarray() / np.array([len(k) for k in keys])[:, None]; s = (s - s.mean(0)) / (s.std(0) + 1e-12)
    if ends:
        e = np.array([[len(re.findall(p, d["plain"])) / len(d["key"]) * 1e4 for p in ENDS] for d in docs]); e = (e - e.mean(0)) / (e.std(0) + 1e-9); s = np.hstack([s, e * 2])
    return rotate(s)


def run(x, y, g, C, seed):
    """Macro F1 of out-of-fold predictions (dh_learn.cv + macro, one seed)."""
    pred = np.empty(len(y), object)
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, g):
        pred[b] = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(x[a], y[a]).predict(x[b])
    return float(f1_score(y, pred.astype(str), average="macro"))


def shuffled(x, y, g, seed, C=1.0):
    rng = np.random.default_rng(1000 + seed); z = y.copy(); by = collections.defaultdict(list)
    for i in np.unique(g): by[(g == i).sum()].append(np.flatnonzero(g == i))
    for same in by.values():
        for a, b in zip(same, rng.permutation(len(same))): z[a] = y[same[b]]
    return run(x, z, g, C, 0)


def main():
    t_all = time.perf_counter(); docs = documents(); keys = [d["key"] for d in docs]; g_all = np.array([d["group"] for d in docs])
    LEX = list(itertools.product([(1, 2), (1, 3), (2, 3), (2, 4), (1, 4), (3, 5)], [5000, 20000, 50000, 150000], [True, False], [2, 5]))
    STY = list(itertools.product([100, 300, 1000], [(1, 2), (1, 3)], [True, False]))
    t0 = time.perf_counter()
    FL = dict(zip(LEX, Parallel(8)(delayed(lex)(keys, *s) for s in LEX))); FS = {s: style(docs, *s) for s in STY}; t_feat = time.perf_counter() - t0
    CS = [0.01, 0.1, 1.0, 10.0]
    use = np.array([d["series"] in ("고대", "신") for d in docs]); ys, gs = np.array([d["series"] for d in docs])[use], g_all[use]
    yt, gt = np.array([d["type"] for d in docs]), g_all
    out = dict(n_series=int(use.sum()), n_types=len(docs), lex_specs=len(LEX), style_specs=len(STY), C=CS)
    # ---- task 1: series, every specification
    jobs = [("lex", s, C, r) for s in LEX for C in CS for r in range(10)] + [("style", s, C, r) for s in STY for C in CS for r in range(10)]
    t0 = time.perf_counter()
    f1 = Parallel(8, batch_size=16)(delayed(run)((FL if k == "lex" else FS)[s][use], ys, gs, C, r) for k, s, C, r in jobs)
    t_series = time.perf_counter() - t0
    out["series"] = [dict(kind=k, spec=list(map(str, s)), C=C, seed=r, f1=round(v, 4)) for (k, s, C, r), v in zip(jobs, f1)]
    print("series", len(jobs), round(t_series, 1), np.percentile(f1, [0, 5, 50, 95, 100]), flush=True)
    # null for series: 4 specifications x 100 shuffles
    nspec = [("lex", ((2, 4), 150000, True, 5), 1.0), ("lex", ((1, 2), 5000, False, 2), 10.0), ("style", (300, (1, 3), True), 1.0), ("style", (100, (1, 2), False), 0.1)]
    t0 = time.perf_counter(); null = {}
    for k, s, C in nspec:
        x = (FL if k == "lex" else FS)[s][use]; null[f"{k}|{s}|C={C}"] = Parallel(8)(delayed(shuffled)(x, ys, gs, i, C) for i in range(100))
    out["series_null"] = {k: dict(mean=round(float(np.mean(v)), 4), max=round(float(np.max(v)), 4), q95=round(float(np.percentile(v, 95)), 4)) for k, v in null.items()}
    t_null = time.perf_counter() - t0; print(out["series_null"], flush=True)
    # ---- task 2: 12 types (seeds 0-4)
    jobs2 = [("lex", s, C, r) for s in LEX for C in CS for r in range(5)] + [("style", s, C, r) for s in STY for C in CS for r in range(5)]
    t0 = time.perf_counter()
    f2 = Parallel(8, batch_size=8)(delayed(run)((FL if k == "lex" else FS)[s], yt, gt, C, r) for k, s, C, r in jobs2)
    t_types = time.perf_counter() - t0
    out["types"] = [dict(kind=k, spec=list(map(str, s)), C=C, seed=r, f1=round(v, 4)) for (k, s, C, r), v in zip(jobs2, f2)]
    print("types", len(jobs2), round(t_types, 1), flush=True)
    t0 = time.perf_counter(); null2 = {}
    for k, s, C in nspec[:2]:
        null2[f"{k}|{s}|C={C}"] = Parallel(8)(delayed(shuffled)(FL[s], yt, gt, i, C) for i in range(100))
    out["types_null"] = {k: dict(mean=round(float(np.mean(v)), 4), max=round(float(np.max(v)), 4), q95=round(float(np.percentile(v, 95)), 4)) for k, v in null2.items()}
    t_null2 = time.perf_counter() - t0
    out["times"] = dict(features=round(t_feat, 1), series_fits=round(t_series, 1), series_null=round(t_null, 1), types_fits=round(t_types, 1), types_null=round(t_null2, 1), total=round(time.perf_counter() - t_all, 1), workers=8)
    json.dump(out, open("data/rs/methods_multiverse.json", "w"), ensure_ascii=False)
    print(out["times"], out["types_null"])


if __name__ == "__main__":
    main()
