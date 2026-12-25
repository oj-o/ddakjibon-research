"""Rust study, step 3 (RESULTS_RUST.md): the same inputs through the Python original, a vectorised numpy (or numba) version and the Rust port
(rust_study/kernels, bin rsbench); outputs checked for equality, times as the median of REPS runs. CPU only, at most 8 threads.

  rs_bench.py [flat ngram seeds detect fitch gboot logreg]...   -> data/rs/bench_<kernel>.json
Inputs and the Python reference outputs go to rust_study/target/bench/<kernel>/ (not kept in git); scripts/rs_compiler.py reuses them."""
import json, os, statistics, subprocess, sys, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "scripts")
import numpy as np
from pathlib import Path

REPS = 5; THREADS = 8
WORK = Path("rust_study/target/bench"); BIN = Path(os.environ.get("RS_BIN", "rust_study/target/release/rsbench")); OUT = Path("data/rs")


def med(f, reps=REPS):
    t = []; r = None
    for _ in range(reps): a = time.perf_counter(); r = f(); t.append(time.perf_counter() - a)
    return r, dict(median=round(statistics.median(t), 5), min=round(min(t), 5), runs=len(t))


def put(p, a): np.ascontiguousarray(a).tofile(p)


def put_ragged(d, name, arrs, dtype):
    off = np.zeros(len(arrs) + 1, np.int64); off[1:] = np.cumsum([len(a) for a in arrs]); put(d / f"{name}.off", off)
    put(d / f"{name}.dat", np.concatenate([np.asarray(a, dtype) for a in arrs]) if len(arrs) else np.zeros(0, dtype))


def get_ragged(d, name, dtype):
    off = np.fromfile(d / f"{name}.off", np.int64); dat = np.fromfile(d / f"{name}.dat", dtype); return [dat[off[k]:off[k + 1]] for k in range(len(off) - 1)]


def put_texts(d, name, texts): put_ragged(d, name, [np.frombuffer(t.encode("utf-8"), np.uint8) for t in texts], np.uint8)


def rust(kernel, d, threads=1, reps=REPS, args=(), binary=None):
    a = time.perf_counter(); r = subprocess.run([str(binary or BIN), kernel, str(d), str(reps), str(threads), *map(str, args)], capture_output=True, text=True, check=True); wall = time.perf_counter() - a
    t = json.loads(r.stdout.strip().splitlines()[-1])["times"]; return dict(median=round(statistics.median(t), 5), min=round(min(t), 5), runs=len(t), process_wall=round(wall, 3))


def ratio(base, other): return round(base["median"] / other["median"], 2)


def workdir(k): d = WORK / k; d.mkdir(parents=True, exist_ok=True); return d


# ---------------------------------------------------------------- K1 flat
def lut():
    import genre_reuse as G
    return np.array([ord(G.flat(chr(0xAC00 + o), ready=True)) - 0xAC00 for o in range(11172)], np.uint16)


def flat_numpy(t, L):
    u = np.frombuffer(t.encode("utf-32-le"), np.uint32).astype(np.int64) - 0xAC00; ok = (u >= 0) & (u < 11172)
    return (L[u[ok]].astype(np.uint32) + 0xAC00).tobytes().decode("utf-32-le"), np.flatnonzero(ok)


def flat_numba_make():
    import numba
    @numba.njit(cache=True)
    def go(u, L):
        out = np.empty(len(u), np.uint32); pl = np.empty(len(u), np.int64); n = 0
        for k in range(len(u)):
            o = u[k] - 0xAC00
            if 0 <= o < 11172: out[n] = L[o] + 0xAC00; pl[n] = k; n += 1
        return out[:n], pl[:n]
    return go


def k_flat():
    import openai_study as s, re
    from genre_catalog import load
    from genre_reuse import flat
    d = workdir("flat"); texts = [s.readable(re.sub(r"^\s*\d{8}\s*$", "", r["text"], flags=re.M)) for r in load()]; put_texts(d, "texts", texts); L = lut()
    ref, t_py = med(lambda: [flat(t, places=True, ready=True) for t in texts], 3)
    np_out, t_np = med(lambda: [flat_numpy(t, L) for t in texts])
    go = flat_numba_make(); arrs = [np.frombuffer(t.encode("utf-32-le"), np.uint32).astype(np.int64) for t in texts]; go(arrs[0][:10], L)
    nb_out, t_nb = med(lambda: [go(u, L) for u in arrs])
    same_np = all(a[0] == b[0] and list(a[1]) == b[1].tolist() for a, b in zip(ref, np_out)); same_nb = all(a[0] == (b[0]).tobytes().decode("utf-32-le") and list(a[1]) == b[1].tolist() for a, b in zip(ref, nb_out))
    put_ragged(d, "ref_flat", [np.array([ord(c) - 0xAC00 for c in a[0]], np.uint16) for a in ref], np.uint16); put_ragged(d, "ref_places", [np.array(a[1], np.uint32) for a in ref], np.uint32)
    res = dict(books=len(texts), chars=sum(map(len, texts)), syllables_out=sum(len(a[0]) for a in ref), python=t_py, numpy_lut=t_np, numba=t_nb,
               rust_1=rust("flat", d), rust_8=rust("flat", d, THREADS), rust_nolut_1=rust("flat_nolut", d), equal=dict(numpy=same_np, numba=same_nb, rust=check("flat", d)))
    return res


def check_flat(d):
    return all((a == b).all() for a, b in zip(get_ragged(d, "ref_flat", np.uint16), get_ragged(d, "out_flat", np.uint16))) and all((a == b).all() for a, b in zip(get_ragged(d, "ref_places", np.uint32), get_ragged(d, "out_places", np.uint32)))


# ---------------------------------------------------------------- K2 char n-gram counting (CountVectorizer, the expensive part of the TF-IDF features)
NG = (2, 4, 5, .9)


def ngram_numpy(keys, lo, hi, min_df, max_df):
    B = np.int64(11173); per = []           # Hangul syllables only (the keys are flattened): offset + 1, absent = 0; 11173^4 < 2^63
    for k in keys:
        c = np.frombuffer(k.encode("utf-32-le"), np.uint32).astype(np.int64) - 0xAC00 + 1; assert c.min() >= 1 and c.max() <= 11172; codes = []
        for n in range(lo, hi + 1):
            if len(c) < n: continue
            h = np.zeros(len(c) - n + 1, np.int64)
            for j in range(4): h = h * B + (c[j:len(c) - n + 1 + j] if j < n else 0)
            codes.append(h)
        u, cnt = np.unique(np.concatenate(codes), return_counts=True); per.append((u, cnt))
    allc = np.concatenate([u for u, _ in per]); v, df = np.unique(allc, return_counts=True); vocab = v[(df >= min_df) & (df <= max_df * len(keys))]
    indptr = [0]; ind, dat = [], []
    for u, cnt in per:
        p = np.searchsorted(vocab, u); p = np.minimum(p, len(vocab) - 1); ok = vocab[p] == u; ind.append(p[ok]); dat.append(cnt[ok]); indptr.append(indptr[-1] + int(ok.sum()))
    return vocab, np.array(indptr), np.concatenate(ind), np.concatenate(dat)


def k_ngram():
    from sklearn.feature_extraction.text import CountVectorizer
    from dh_data import documents
    import br_boundary as Bd
    d = workdir("ngram"); keys = [x["key"].replace(" ", "") for x in documents() if x["series"] in (Bd.OLD, Bd.NEW)]; put_texts(d, "texts", keys); lo, hi, mn, mx = NG
    (cv, m), t_py = med(lambda: (lambda c: (c, c.fit_transform(keys)))(CountVectorizer(analyzer="char", ngram_range=(lo, hi), min_df=mn, max_df=mx)), 3)
    names = cv.get_feature_names_out().tolist(); m.sort_indices()
    put_texts(d, "ref_vocab", names); put(d / "ref_indptr.bin", m.indptr.astype(np.int64)); put(d / "ref_indices.bin", m.indices.astype(np.int32)); put(d / "ref_data.bin", m.data.astype(np.int64))
    nv, t_np = med(lambda: ngram_numpy(keys, lo, hi, mn, mx), 3)
    back = ["".join(chr(0xAC00 + int(q // 11173 ** (3 - j) % 11173) - 1) for j in range(4) if q // 11173 ** (3 - j) % 11173) for q in nv[0].tolist()]
    same_np = back == names and (nv[1] == m.indptr).all() and (nv[2] == m.indices).all() and (nv[3] == m.data).all()
    return dict(books=len(keys), syllables=sum(map(len, keys)), features=len(names), nnz=int(m.nnz), python_sklearn=t_py, numpy=t_np, rust_1=rust("ngram", d, args=NG), rust_8=rust("ngram", d, THREADS, args=NG),
                equal=dict(numpy=bool(same_np), rust=check("ngram", d)))


def k_ngram64():
    """The tuned port on the inputs of k_ngram (run k_ngram first): u64 keys as the numpy version, parallel sort, merge instead of binary search."""
    d = workdir("ngram"); prev = json.loads((OUT / "bench_ngram.json").read_text())
    r1 = rust("ngram64", d, args=NG); r8 = rust("ngram64", d, THREADS, args=NG); ok = check("ngram", d)
    prev.update(rust64_1=r1, rust64_8=r8); prev["equal"]["rust64"] = ok; (OUT / "bench_ngram.json").write_text(json.dumps(prev, ensure_ascii=False, indent=1)); return dict(rust64_1=r1, rust64_8=r8, equal=ok)


def check_ngram(d):
    return [bytes(x).decode() for x in get_ragged(d, "out_vocab", np.uint8)] == [bytes(x).decode() for x in get_ragged(d, "ref_vocab", np.uint8)] and all(
        (np.fromfile(d / f"out_{n}.bin", t) == np.fromfile(d / f"ref_{n}.bin", t)).all() for n, t in (("indptr", np.int64), ("indices", np.int32), ("data", np.int64)))


# ---------------------------------------------------------------- K3 text reuse (br_reuse)
def reuse_inputs():
    import re, collections, itertools, br_reuse as R
    from dh_data import documents
    from genre_catalog import load
    docs = documents(False); raw = {r["id"]: r["text"] for r in load()}; texts = []
    for x in docs: t = R.flat(re.sub(r"^\s*\d{8}\s*$", "", raw[x["id"]], flags=re.M)); c = int(len(t) * .03); texts.append(t[c:len(t) - c])
    X = [R.codes(t) for t in texts]; g = np.array([x["group"] for x in docs]); H = [np.unique(R.seeds(x)) for x in X]; allh = np.concatenate(H); owner = np.repeat(g, [len(h) for h in H]); u = np.unique(np.stack([allh, owner]), axis=1)[0]; v, n = np.unique(u, return_counts=True); banned = v[n >= R.COMMON]
    where = collections.defaultdict(list); bs = set(banned.tolist())
    for k, h in enumerate(H):
        for q in h.tolist():
            if q not in bs: where[q].append(k)
    shared = collections.Counter()
    for ks in where.values():
        if len(ks) > 1: shared.update(itertools.combinations(ks, 2))
    todo = [p for p, c in shared.items() if c >= 10]; return R, X, banned, todo


def k_seeds():
    R, X, banned, todo = reuse_inputs(); d = workdir("seeds"); put_ragged(d, "X", X, np.int64)
    ref, t_py = med(lambda: [np.unique(R.seeds(x)) for x in X]); put_ragged(d, "ref_seeds", ref, np.int64)
    return dict(books=len(X), syllables=int(sum(map(len, X))), python_numpy=t_py, rust_1=rust("seeds", d), rust_8=rust("seeds", d, THREADS), equal=dict(rust=check("seeds", d)), note="원본이 이미 numpy(정렬이 C)")


def check_seeds(d): return all((a == b).all() for a, b in zip(get_ragged(d, "ref_seeds", np.int64), get_ragged(d, "out_seeds", np.int64)))


def _pool_detect(args):
    a, b = args; return _R.detect(_X[a], _X[b], _BAN)


def k_detect():
    global _R, _X, _BAN
    R, X, banned, todo = reuse_inputs(); d = workdir("detect"); sub = todo[::max(1, len(todo) // 300)][:300]
    put_ragged(d, "X", X, np.int64); put(d / "banned.bin", np.sort(banned).astype(np.int64)); put(d / "pairs.bin", np.array(sub, np.int64).ravel())
    R.edits(X[0][:10], X[1][:10])
    ref, t_py = med(lambda: [R.detect(X[a], X[b], banned) for a, b in sub])
    put_ragged(d, "ref_blocks", [np.array([q for b in bl for q in b], np.float64) for bl in ref], np.float64)
    import multiprocessing
    _R, _X, _BAN = R, X, banned
    with multiprocessing.get_context("fork").Pool(THREADS) as pool:
        _, t_pool = med(lambda: pool.map(_pool_detect, sub, chunksize=4))
    return dict(pairs=len(sub), pairs_in_study=len(todo), blocks=sum(map(len, ref)), python_numpy_numba=t_py, python_pool_8=t_pool, rust_1=rust("detect", d), rust_8=rust("detect", d, THREADS),
                equal=dict(rust=check("detect", d)), note="원본: 씨앗·정렬은 numpy, LCS는 numba, 사슬 잇기는 순수 Python")


def check_detect(d):
    a, b = get_ragged(d, "ref_blocks", np.float64), get_ragged(d, "out_blocks", np.float64)
    return all(len(x) == len(y) and (len(x) == 0 or (np.abs(x - y) <= 1e-9).all()) for x, y in zip(a, b))


# ---------------------------------------------------------------- K4 maximum parsimony with bootstrap (br_stemma)
def fitch_weighted_numpy(S, m, T, boots):
    C = np.stack([S.fitch(t, m) for t in T]).astype(np.int64); W = np.stack([np.bincount(b, minlength=m.shape[1]) for b in boots]); L = W @ C.T; return np.argmin(L, 1)


def k_fitch():
    import br_stemma as S
    from dh_data import documents
    from genre_catalog import load
    docs = {x["id"][-5:]: x for x in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}; fam = None
    for ids in S.witnesses():
        ids = sorted(ids, key=lambda i: -len(raw[i]))[:S.MAXW]; texts = [S.Text(docs[i], raw[i]) for i in ids]; sub, acc, who = S.matrix(texts); m = S.bits(sub, who)
        if m.shape[1]: fam = (ids, m, who)
    ids, m, who = fam; n, cols = m.shape; T = S.trees(n); boots = [np.random.default_rng(r).integers(cols, size=cols) for r in range(S.BOOT)]
    d = workdir("fitch"); put(d / "meta.bin", np.array([n, cols], np.int64)); put(d / "m.bin", m.astype(np.uint32)); put_ragged(d, "trees", [np.array(t, np.int64).ravel() for t in T], np.int64); put(d / "boot.bin", np.stack(boots).astype(np.uint32))
    def orig(): real = S.best_tree(m, T); return real, [S.best_tree(m[:, b], T)[0] for b in boots]
    (real, tops), t_py = med(orig, 3); put(d / "ref_fitch.bin", np.array([*real, *tops], np.int64))
    nw, t_np = med(lambda: (S.best_tree(m, T), fitch_weighted_numpy(S, m, T, boots)))
    res = dict(witnesses=n, sites=cols, trees=len(T), boot=len(boots), python=t_py, numpy_weighted=t_np, rust_direct_1=rust("fitch_direct", d), rust_direct_8=rust("fitch_direct", d, THREADS),
               rust_weighted_1=rust("fitch_weighted", d), rust_weighted_8=rust("fitch_weighted", d, THREADS), equal=dict(numpy_weighted=bool((nw[1] == np.array(tops)).all()), rust=None))
    rust("fitch_direct", d, reps=1); a = check("fitch", d); rust("fitch_weighted", d, reps=1); res["equal"]["rust"] = dict(direct=a, weighted=check("fitch", d))
    # 8 witnesses (10,395 trees): the same matrix with two witnesses copied and lightly changed, to see the exhaustive limit MAXW = 8
    rng = np.random.default_rng(5); extra = m[[0, 1]].copy(); flip = rng.random(extra.shape) < .1; extra[flip] = m[[2, 3]][flip]; m8 = np.vstack([m, extra]); T8 = S.trees(8); b8 = boots[:20]
    d8 = workdir("fitch8"); put(d8 / "meta.bin", np.array([8, cols], np.int64)); put(d8 / "m.bin", m8.astype(np.uint32)); put_ragged(d8, "trees", [np.array(t, np.int64).ravel() for t in T8], np.int64); put(d8 / "boot.bin", np.stack(b8).astype(np.uint32))
    (r8, tops8), t8 = med(lambda: (S.best_tree(m8, T8), [S.best_tree(m8[:, b], T8)[0] for b in b8]), 1); put(d8 / "ref_fitch.bin", np.array([*r8, *tops8], np.int64))
    res["eight_witnesses"] = dict(trees=len(T8), boot=len(b8), python=t8, rust_direct_1=rust("fitch_direct", d8, reps=3), rust_weighted_1=rust("fitch_weighted", d8, reps=3), rust_weighted_8=rust("fitch_weighted", d8, THREADS, reps=3), note="합성: 실제 6개 증인에 2개를 조금 바꿔 복사. 부트스트랩 20회만")
    rust("fitch_direct", d8, reps=1); a = check("fitch", d8); rust("fitch_weighted", d8, reps=1); res["eight_witnesses"]["equal_rust"] = dict(direct=a, weighted=check("fitch", d8)); return res


def check_fitch(d): return bool((np.fromfile(d / "out_fitch.bin", np.int64) == np.fromfile(d / "ref_fitch.bin", np.int64)).all())


# ---------------------------------------------------------------- K5 group bootstrap (nv_claims.gboot), with the resamples fixed
def k_gboot():
    from collections import defaultdict
    import nv_claims as C
    D, B = C.D, C.B; d = workdir("gboot")
    ids3 = [x for x in D if D[x]["series"] in ("고대", "신") and C.agreed(x, "tell", "opening")]
    bd = {b["id"]: float(np.mean(b["windows"])) for b in json.load(open("data/br/boundary.json"))["a4"]["books"]}
    late = [x for x in D if x[-5:] in bd and D[x]["year"] and D[x]["year"] >= 1920]; early = [x for x in D if x[-5:] in bd and D[x]["year"] and D[x]["year"] < 1920]; ids6 = late + early
    share = lambda b, s: np.mean([C.agreed(x, "tell", "opening") in C.SCENE for x in b if D[x]["series"] == s]); stat3 = lambda b: share(b, "신") - share(b, "고대")
    sl, se = set(late), set(early); stat6 = lambda b: np.std([bd[x[-5:]] for x in b if x in sl]) / np.std([bd[x[-5:]] for x in b if x in se])
    def groups(ids):
        g = defaultdict(list)
        for i in ids: g[D[i]["group"]].append(i)
        return g
    g3, g6 = groups(ids3), groups(ids6); k3, k6 = list(g3), list(g6); rng = np.random.default_rng(0)
    p3 = [rng.integers(len(k3), size=len(k3)) for _ in range(B)]; p6 = [rng.integers(len(k6), size=len(k6)) for _ in range(B)]
    def orig(): return np.array([stat3([i for k in p for i in g3[k3[k]]]) for p in p3]), np.array([stat6([i for k in p for i in g6[k6[k]]]) for p in p6])
    (r3, r6), t_py = med(orig, 3)
    def orig_rng():          # what nv_claims runs (resamples drawn inside)
        C.rng = np.random.default_rng(0); return C.gboot(ids3, stat3), C.gboot(ids6, stat6)
    _, t_orig = med(orig_rng, 3)
    # numpy: per-group sums, resample counts as a matrix
    pos3 = {x: k for k, x in enumerate(ids3)}; sc = np.array([C.agreed(x, "tell", "opening") in C.SCENE for x in ids3], np.float64); nw = np.array([D[x]["series"] == "신" for x in ids3])
    gi3 = np.array([k3.index(D[x]["group"]) for x in ids3]); x6 = np.array([bd[x[-5:]] for x in ids6]); lt = np.array([x in sl for x in ids6]); gi6 = np.array([k6.index(D[x]["group"]) for x in ids6])
    def vec():
        W3 = np.stack([np.bincount(p, minlength=len(k3)) for p in p3]).astype(np.float64); f = lambda v: W3 @ np.bincount(gi3, v, len(k3))
        a = f(sc * nw) / f(nw.astype(float)) - f(sc * ~nw) / f((~nw).astype(float))
        W6 = np.stack([np.bincount(p, minlength=len(k6)) for p in p6]).astype(np.float64); h = lambda v: W6 @ np.bincount(gi6, v, len(k6))
        def sd(mask): n = h(mask.astype(float)); s1 = h(x6 * mask); s2 = h(x6 * x6 * mask); return np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))
        return a, sd(lt) / sd(~lt)
    (v3, v6), t_np = med(vec)
    put_ragged(d, "members3", [[pos3[i] for i in g3[k]] for k in k3], np.uint32); put(d / "scene.bin", sc.astype(np.uint8)); put(d / "new.bin", nw.astype(np.uint8)); put_ragged(d, "picks3", p3, np.uint32)
    pos6 = {x: k for k, x in enumerate(ids6)}; put_ragged(d, "members6", [[pos6[i] for i in g6[k]] for k in k6], np.uint32); put(d / "x.bin", x6); put(d / "late.bin", lt.astype(np.uint8)); put_ragged(d, "picks6", p6, np.uint32)
    put(d / "ref_g3.bin", r3); put(d / "ref_g6.bin", r6)
    res = dict(B=B, books=[len(ids3), len(ids6)], groups=[len(k3), len(k6)], python_original_with_rng=t_orig, python_fixed_resamples=t_py, numpy=t_np, rust_1=rust("gboot", d), rust_8=rust("gboot", d, THREADS),
               max_abs_diff=dict(numpy=[float(np.max(np.abs(v3 - r3))), float(np.max(np.abs(v6 - r6)))]), equal=dict(rust=check("gboot", d)))
    res["max_abs_diff"]["rust"] = [float(np.max(np.abs(np.fromfile(d / f"out_g{k}.bin") - np.fromfile(d / f"ref_g{k}.bin")))) for k in (3, 6)]
    q = lambda a: [round(float(np.quantile(a, .025)), 3), round(float(np.quantile(a, .975)), 3)]; res["ci_same_after_rounding"] = dict(numpy=q(v3) == q(r3) and q(v6) == q(r6), rust=q(np.fromfile(d / "out_g3.bin")) == q(r3) and q(np.fromfile(d / "out_g6.bin")) == q(r6))
    return res


def check_gboot(d): return all(np.max(np.abs(np.fromfile(d / f"out_g{k}.bin") - np.fromfile(d / f"ref_g{k}.bin"))) <= 1e-12 for k in (3, 6))


# ---------------------------------------------------------------- K6 logistic regression (br_boundary / dh_learn): sklearn against a hand-written Rust L-BFGS, same objective and folds
def k_logreg():
    import scipy.sparse as sp, br_boundary as Bd
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import f1_score
    from dh_data import documents
    docs = [x for x in documents() if x["series"] in (Bd.OLD, Bd.NEW)]; f = np.load("data/dh/features.npz"); at = {i: k for k, i in enumerate(f["ids"])}; full = f["all"][[at[x["id"]] for x in docs]]
    y = np.array([x["series"] for x in docs]); g = np.array([x["group"] for x in docs]); y01 = (y == Bd.NEW).astype(np.uint8); folds = Bd.folds(y, g, 0); keys = [x["key"].replace(" ", "") for x in docs]
    whole = Bd.scaled(TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=5, max_df=.9, max_features=150000, sublinear_tf=True, dtype=np.float32).fit_transform(keys)).astype(np.float64).tocsr()
    out = {}
    for name, X, iters in (("dense_1208", full, 3000), ("sparse_tfidf_150k", whole, 400)):
        d = workdir("logreg_" + name); Xs = sp.csr_matrix(X); Xs.sort_indices()
        put(d / "meta.bin", np.array(Xs.shape, np.int64)); put(d / "indptr.bin", Xs.indptr.astype(np.int64)); put(d / "indices.bin", Xs.indices.astype(np.int32)); put(d / "data.bin", Xs.data.astype(np.float64)); put(d / "y.bin", y01)
        put_ragged(d, "train", [a for a, b in folds], np.int64); put_ragged(d, "test", [b for a, b in folds], np.int64)
        def sk(tol, mi):
            o = np.zeros(len(y))
            for a, b in folds: o[b] = LogisticRegression(C=1.0, class_weight="balanced", max_iter=mi, tol=tol).fit(X[a], y[a]).decision_function(X[b])
            return o
        ref, t_sk = med(lambda: sk(1e-4, iters)); tight, t_tight = med(lambda: sk(1e-10, 20000), 3)
        r1 = rust("logreg", d, args=(1.0, 1e-6)); r8 = rust("logreg", d, THREADS, args=(1.0, 1e-6)); rs = np.fromfile(d / "out_decision.bin")
        f1 = lambda dv: round(float(f1_score(y01, (dv > 0).astype(int), average="macro")), 4)
        out[name] = dict(shape=list(X.shape), sklearn_default=t_sk, sklearn_tight=t_tight, rust_1=r1, rust_8=r8, rust_iters=np.fromfile(d / "out_iters.bin", np.int64).tolist(),
                         f1=dict(sklearn_default=f1(ref), sklearn_tight=f1(tight), rust=f1(rs)), labels_same=dict(rust_vs_default=int(((rs > 0) == (ref > 0)).sum()), rust_vs_tight=int(((rs > 0) == (tight > 0)).sum()), n=len(y)),
                         max_abs_decision_diff=dict(rust_vs_tight=float(np.max(np.abs(rs - tight))), rust_vs_default=float(np.max(np.abs(rs - ref))), default_vs_tight=float(np.max(np.abs(ref - tight)))))
        np.save(d / "ref_tight.npy", tight)
    return out


def check_logreg(d): return float(np.max(np.abs(np.fromfile(d / "out_decision.bin") - np.load(d / "ref_tight.npy")))) < 1e-4


# ---------------------------------------------------------------- P1 method prototype: exact alignment with affine gaps (Gotoh) for the variant families
def gotoh_py(a, b):
    M, X, O, E, NEG = 2, -1, -3, -1, -(1 << 30); n = len(b); h = [0] + [O + (j - 1) * E for j in range(1, n + 1)]; f = [NEG] * (n + 1)
    for i, ai in enumerate(a):
        diag = h[0]; h[0] = O + i * E; e = NEG
        for j in range(1, n + 1):
            e = max(e + E, h[j - 1] + O); f[j] = max(f[j] + E, h[j] + O); s = diag + (M if ai == b[j - 1] else X); diag = h[j]; h[j] = max(s, e, f[j])
    return h[n]


def gotoh_numba_make():
    import numba
    @numba.njit(cache=True)
    def go(a, b):
        M, X, O, E, NEG = 2, -1, -3, -1, -(1 << 30); n = len(b); h = np.empty(n + 1, np.int32); f = np.full(n + 1, NEG, np.int32); h[0] = 0
        for j in range(1, n + 1): h[j] = O + (j - 1) * E
        for i in range(len(a)):
            diag = h[0]; h[0] = O + i * E; e = NEG; ai = a[i]
            for j in range(1, n + 1):
                e = max(e + E, h[j - 1] + O); f[j] = max(f[j] + E, h[j] + O); s = diag + (M if ai == b[j - 1] else X); diag = h[j]; h[j] = max(s, max(e, f[j]))
        return h[n]
    return go


def k_align():
    import br_stemma as S
    from dh_data import documents
    from genre_catalog import load
    docs = {x["id"][-5:]: x for x in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}; st = json.load(open("data/br/stemma.json"))
    fams = [[S.Text(docs[i], raw[i]).key for i in f["ids"]] for f in st["families"]]; code = lambda t: np.array([ord(c) - 0xAC00 for c in t], np.uint16)
    chun = fams[1]; L = 20000; seqs = [code(chun[0][:L]), code(chun[1][:L]), code(chun[2][:L])]; pairs = [(0, 1), (0, 2)]
    d = workdir("align"); put_ragged(d, "S", seqs, np.uint16); put(d / "pairs.bin", np.array(pairs, np.int64).ravel())
    go = gotoh_numba_make(); go(seqs[0][:5], seqs[1][:5]); ref, t_nb = med(lambda: [int(go(seqs[i], seqs[j])) for i, j in pairs], 3)
    r1 = rust("gotoh", d, reps=3); r8 = rust("gotoh", d, THREADS, reps=3); same = (np.fromfile(d / "out_gotoh.bin", np.int64) == np.array(ref)).all()
    small = 1500; a, b = seqs[0][:small].tolist(), seqs[1][:small].tolist(); py, t_py = med(lambda: gotoh_py(a, b), 3); same_small = py == int(go(seqs[0][:small], seqs[1][:small]))
    cells = len(pairs) * L * L; allcells = sum(len(x) * len(y) for f in fams for k, x in enumerate(f) for y in f[k + 1:])
    ns = lambda t, c: round(t["median"] / c * 1e9, 3)
    res = dict(scoring="match +2, mismatch -1, gap open -3, extend -1; global, score only", pairs=len(pairs), length=L, cells=cells, python_cells=small * small, python_ns_per_cell=ns(t_py, small * small), numba_ns_per_cell=ns(t_nb, cells),
               rust_1_ns_per_cell=ns(r1, cells), rust_8_ns_per_cell=ns(r8, cells), equal=dict(rust_vs_numba=bool(same), python_vs_numba_small=bool(same_small)), python=t_py, numba=t_nb, rust_1=r1, rust_8=r8,
               families=[len(f) for f in fams], all_family_pairs=sum(len(f) * (len(f) - 1) // 2 for f in fams), all_family_cells=allcells)
    for k in ("python", "numba", "rust_1", "rust_8"): res[f"all_families_hours_{k}"] = round(allcells * res[(k + "_ns_per_cell") if k != "rust_1" and k != "rust_8" else k + "_ns_per_cell"] / 1e9 / 3600, 2)
    return res


def check(kernel, d): return bool(globals()["check_" + kernel](d))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for k in sys.argv[1:]:
        t = time.time(); r = globals()["k_" + k](); r["_seconds"] = round(time.time() - t, 1); r["binary"] = str(BIN)
        (OUT / f"bench_{k}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))); print(k, json.dumps(r, ensure_ascii=False, default=str)[:2500], flush=True)
