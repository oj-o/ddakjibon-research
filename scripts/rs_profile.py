"""Rust study, step 2: cProfile of the CPU analyses on real data, single process (RESULTS_RUST.md). rs_profile.py [docs|reuse|stemma|claims|boundary]...
Writes data/rs/profile_<part>.json. Parallel pools are replaced by a serial map on a fixed subset, so times are one core."""
import cProfile, io, json, os, pstats, sys, time
sys.path.insert(0, "scripts"); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from pathlib import Path


def top(pr, n=15):
    s = pstats.Stats(pr); tot = s.total_tt; rows = []
    for (f, line, name), (cc, nc, tt, ct, _) in sorted(s.stats.items(), key=lambda kv: -kv[1][2])[:n]:
        rows.append(dict(fn=f"{Path(f).name}:{line}:{name}", calls=nc, tottime=round(tt, 3), cumtime=round(ct, 3), share=round(tt / tot, 3)))
    return dict(total=round(tot, 2), top=rows)


def run(fn):
    pr = cProfile.Profile(); t = time.perf_counter(); pr.enable(); r = fn(); pr.disable(); wall = time.perf_counter() - t; d = top(pr); d["wall"] = round(wall, 2); return d, r


def part_docs():
    import dh_data
    d, docs = run(lambda: dh_data.documents(False)); d["books"] = len(docs); d["syllables"] = sum(len(x["key"]) for x in docs); return d


def part_reuse():
    import numpy as np, re, collections, br_reuse as R
    from dh_data import documents
    from genre_catalog import load
    docs = documents(False); raw = {r["id"]: r["text"] for r in load()}; texts = []
    for d in docs: t = R.flat(re.sub(r"^\s*\d{8}\s*$", "", raw[d["id"]], flags=re.M)); c = int(len(t) * .03); texts.append(t[c:len(t) - c])
    X = [R.codes(t) for t in texts]; g = np.array([d["group"] for d in docs])
    def prep():
        H = [np.unique(R.seeds(x)) for x in X]; allh = np.concatenate(H); owner = np.repeat(g, [len(h) for h in H]); u = np.unique(np.stack([allh, owner]), axis=1)[0]; v, n = np.unique(u, return_counts=True); return H, v[n >= R.COMMON]
    out = {}; out["seed_index"], (H, banned) = run(prep)
    R.edits(X[0][:10], X[1][:10])          # numba compile outside the profile
    jobs = [(z, r, k) for z in [50, 100, 300, 1000] for r in [0, .05, .1, .2, .3, .4] for k in range(5)]
    out["b1_trials_120"], _ = run(lambda: [R.trial(X, g, z, r, k, banned) for z, r, k in jobs])
    where = collections.defaultdict(list); bs = set(banned.tolist())
    for k, h in enumerate(H):
        for q in h.tolist():
            if q not in bs: where[q].append(k)
    shared = collections.Counter()
    for ks in where.values():
        if len(ks) > 1: shared.update(__import__("itertools").combinations(ks, 2))
    todo = [p for p, c in shared.items() if c >= 10]; out["b3_pairs_total"] = len(todo); sub = todo[::max(1, len(todo) // 150)][:150]
    out["b3_detect_150_pairs"], _ = run(lambda: [R.detect(X[a], X[b], banned) for a, b in sub]); return out


def part_stemma():
    import numpy as np, br_stemma as S, json as j
    from dh_data import documents
    from genre_catalog import load
    S.spread = lambda fn, jobs: [fn(*a) for a in jobs]
    docs = {d["id"][-5:]: d for d in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}; fams = S.witnesses(); out = {}
    for ids in fams:
        ids = sorted(ids, key=lambda i: -len(raw[i]))[:S.MAXW]
        if len(ids) == 6:              # the family with informative sites (춘향전, 6 witnesses, 945 trees)
            texts = [S.Text(docs[i], raw[i]) for i in ids]
            out["collate_matrix"], (sub, acc, who) = run(lambda: S.matrix(texts))
            m = S.bits(sub, who); T = S.trees(len(who)); cols = m.shape[1]
            out["bootstrap_20_of_300"], _ = run(lambda: [S.best_tree(m[:, np.random.default_rng(r).integers(cols, size=cols)], T)[0] for r in range(20)])
            out["sites"] = int(cols); out["trees"] = len(T)
    return out


def part_claims():
    import runpy
    sys.argv = ["nv_claims.py"]; d, _ = run(lambda: runpy.run_path("scripts/nv_claims.py", run_name="__main__")); return d


def part_boundary():
    import numpy as np, br_boundary as B
    from dh_data import documents
    from sklearn.feature_extraction.text import TfidfVectorizer
    docs = [d for d in documents() if d["series"] in (B.OLD, B.NEW)]; f = np.load("data/dh/features.npz"); at = {i: k for k, i in enumerate(f["ids"])}; full = f["all"][[at[d["id"]] for d in docs]]
    y = np.array([d["series"] for d in docs]); g = np.array([d["group"] for d in docs]); keys = [d["key"].replace(" ", "") for d in docs]; out = {}
    out["dense_lr_cv_1_repeat"], _ = run(lambda: B.cv(B.lr, full, y, g, 0))
    out["tfidf_150k"], whole = run(lambda: B.scaled(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, max_df=.9, max_features=150000, sublinear_tf=True, dtype=np.float32).fit_transform(keys)))
    out["sparse_lr_5fold_1_repeat"], _ = run(lambda: [B.fit(whole[a], y[a]) for a, b in B.folds(y, g, 0)])
    out["n_old_new"] = len(y); out["features"] = whole.shape[1]; return out


if __name__ == "__main__":
    for p in sys.argv[1:]:
        t = time.time(); r = globals()["part_" + p](); r["_seconds"] = round(time.time() - t, 1); o = Path(f"data/rs/profile_{p}.json"); o.write_text(json.dumps(r, ensure_ascii=False, indent=1)); print(p, json.dumps(r, ensure_ascii=False)[:3000], flush=True)
