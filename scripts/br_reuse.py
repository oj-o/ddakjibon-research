"""Text reuse among the books (EXPERIMENT_BOUNDARY_REUSE.md, part B). CPU only.  br_reuse.py [all]"""
import collections, itertools, json, re, subprocess, sys, unicodedata, warnings
import numpy as np, numba
import multiprocessing
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import openai_study as s
from dh_data import documents
from genre_catalog import load
from genre_reuse import flat
warnings.filterwarnings("ignore")
OUT = Path("data/br"); SEED, GAP, DRIFT, LEAST, SAME, COMMON, BASE = 8, 60, 30, 50, .5, 5, 11172


def progress(name, title, done, total, state="running", unit="단계"):
    subprocess.run(["python3", "scripts/job_progress.py", "br-" + name, "--session", "경계와 본문 재사용", "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)


def _go(k): return _F(*_J[k])


def spread(fn, jobs):
    """Workers are forked, so the books are shared and not copied for every job."""
    global _F, _J
    _F, _J = fn, list(jobs)
    with multiprocessing.get_context("fork").Pool(20) as pool: return pool.map(_go, range(len(_J)), chunksize=4)


def codes(t): return np.frombuffer(t.encode("utf-16-le"), dtype=np.uint16).astype(np.int64) - 0xAC00


def seeds(x):
    """Rolling 8-syllable keys, exact (no collisions matter beyond 2^61: hashed)."""
    if len(x) < SEED: return np.zeros(0, np.int64)
    h = np.zeros(len(x) - SEED + 1, np.uint64)
    for k in range(SEED): h = h * np.uint64(1099511628211) + (x[k:len(x) - SEED + 1 + k] + 1).astype(np.uint64)
    return h.view(np.int64)


@numba.njit(cache=True)
def edits(a, b):
    """Longest common subsequence length by full table (blocks are cut into pieces before)."""
    p = np.zeros(len(b) + 1, np.int32)
    for i in range(len(a)):
        d = 0
        for j in range(len(b)):
            t = p[j + 1]; p[j + 1] = d + 1 if a[i] == b[j] else max(p[j], t); d = t
    return p[len(b)]


def likeness(a, b):
    """Share of equal syllables in order; long blocks in proportional pieces of about 400."""
    n = max(1, len(a) // 400); e = sum(edits(a[len(a) * k // n:len(a) * (k + 1) // n], b[len(b) * k // n:len(b) * (k + 1) // n]) for k in range(n)); return e / max(len(a), len(b))


def chain(pa, pb, a, b):
    """Seeds (positions in a and b) -> blocks (a0, a1, b0, b1, likeness)."""
    order = np.argsort(pa, kind="stable"); open_, done = [], []
    for i, j in zip(pa[order].tolist(), pb[order].tolist()):
        best = None; still = []
        for c in open_:
            if i - c[1] > GAP: done.append(c); continue
            still.append(c); dj = j - c[3]
            if 0 < dj + 1 and dj <= GAP and abs((i - c[1]) - dj) <= DRIFT and (best is None or abs((i - c[1]) - dj) < best[0]): best = (abs((i - c[1]) - dj), c)
        open_ = still
        if best: c = best[1]; c[1], c[3], c[4] = i, j, c[4] + 1
        elif len(open_) < 60: open_.append([i, i, j, j, 1])
    out = []
    for c in done + open_:
        a0, a1, b0, b1 = c[0], c[1] + SEED, c[2], c[3] + SEED
        if min(a1 - a0, b1 - b0) >= LEAST: out.append((a0, a1, b0, b1))
    out.sort(key=lambda c: c[0] - c[1]); kept = []
    for c in out:          # a place already explained by a longer block is not counted again
        if all(min(c[1], k[1]) - max(c[0], k[0]) < .5 * (c[1] - c[0]) or min(c[3], k[3]) - max(c[2], k[2]) < .5 * (c[3] - c[2]) for k in kept):
            q = likeness(a[c[0]:c[1]], b[c[2]:c[3]])
            if q >= SAME: kept.append((*c, round(q, 3)))
    return sorted(kept)


def detect(a, b, banned=None):
    ha, hb = seeds(a), seeds(b); 
    if banned is not None and len(banned): ka, kb = ~np.isin(ha, banned), ~np.isin(hb, banned)
    else: ka, kb = np.ones(len(ha), bool), np.ones(len(hb), bool)
    ia, ib = np.flatnonzero(ka), np.flatnonzero(kb); o = ib[np.argsort(hb[ib], kind="stable")]; sb = hb[o]; lo, hi = np.searchsorted(sb, ha[ia], "left"), np.searchsorted(sb, ha[ia], "right"); n = np.minimum(hi - lo, 8); pa = np.repeat(ia, n)
    if not len(pa): return []
    pb = np.concatenate([o[l:l + k] for l, k in zip(lo[n > 0], n[n > 0])]); return chain(pa, pb, a, b)


def damage(x, rate, rng, pool):
    """Each syllable replaced, dropped or doubled with a stranger, a third of `rate` each."""
    r = rng.random(len(x)); out = []
    for c, q in zip(x, r):
        if q < rate / 3: out.append(rng.choice(pool))
        elif q < rate * 2 / 3: pass
        elif q < rate: out += [c, rng.choice(pool)]
        else: out.append(c)
    return np.array(out, np.int64)


def trial(X, g, size, rate, seed, banned):
    rng = np.random.default_rng([size, int(rate * 100), seed]); i, j = rng.integers(len(X), size=2)
    while g[i] == g[j] or len(X[i]) < size * 2: i, j = rng.integers(len(X), size=2)
    at = rng.integers(len(X[i]) - size); piece = damage(X[i][at:at + size], rate, rng, X[j]); host = X[j]; to = rng.integers(len(host)); mixed = np.concatenate([host[:to], piece, host[to:]])
    cover = np.zeros(len(mixed), bool)
    for b in detect(X[i], mixed, banned): 
        if b[0] < at + size and b[1] > at: cover[b[2]:b[3]] = True
    return float(cover[to:to + len(piece)].mean())


def units(blocks, n):
    m = np.zeros(n, bool)
    for a, b in blocks: m[a:b] = True
    return m


def kind(sa, sb, extent):
    """(share of the short one covered, of the long one, extent of the covered range in the long one)"""
    if sa >= .6 and sb >= .6: return "같은 글"
    if sa >= .6: return "떼어 냄" if extent <= .5 else "줄임·늘림"
    return "일부 공유" if sa >= .05 else "스침"


def chunks(t, n=500): return [t[i:i + n] for i in range(0, len(t) - n // 2, n)]


def side(ua, ub, shared):
    """Does the shared text speak like the rest of A or the rest of B? Positive: A. Mean log-odds over its chunks; classifier on 500-syllable chunks."""
    a, b, z = chunks(ua), chunks(ub), chunks(shared)
    if min(len(a), len(b)) < 6 or not z: return None
    v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, sublinear_tf=True, max_features=60000); x = v.fit_transform(a + b); m = np.asarray(x.mean(0)).ravel(); c = float(np.sqrt(100 / max(.05, 1 - (m ** 2).sum())))
    clf = LogisticRegression(C=1., class_weight="balanced", max_iter=300).fit(x * c, [1] * len(a) + [0] * len(b)); return float(clf.decision_function(v.transform(z) * c).mean())


def planted(T, g, seed):
    """Known answer: a run of a book is put into an unrelated book; the run also stays in its own book."""
    rng = np.random.default_rng([7, seed]); i, j = rng.integers(len(T), size=2)
    while g[i] == g[j] or min(len(T[i]), len(T[j])) < 9000: i, j = rng.integers(len(T), size=2)
    n = int(rng.choice([1000, 2000, 4000])); at = rng.integers(len(T[i]) - n); v = side(T[i][:at] + T[i][at + n:], T[j], T[i][at:at + n]); return dict(score=v, n=n, same_type=None, i=int(i), j=int(j))


def neighbour_joining(d):
    """Unrooted tree as the set of its splits (frozensets of leaves) with branch lengths; newick with split names."""
    n = len(d); d = d.astype(float).copy(); nodes = {i: (frozenset([i]), str(i)) for i in range(n)}; D = {(i, j): d[i, j] for i in range(n) for j in range(n)}; splits = {}; nxt = n
    while len(nodes) > 3:
        ks = list(nodes); r = {i: sum(D[i, j] for j in ks if j != i) for i in ks}; i, j = min(itertools.combinations(ks, 2), key=lambda p: (len(ks) - 2) * D[p] - r[p[0]] - r[p[1]]); li = D[i, j] / 2 + (r[i] - r[j]) / (2 * (len(ks) - 2)); lj = D[i, j] - li
        new = nodes[i][0] | nodes[j][0]; nodes[nxt] = (new, f"({nodes[i][1]}:{max(0, li):.4f},{nodes[j][1]}:{max(0, lj):.4f})"); splits[min(new, frozenset(range(n)) - new, key=lambda q: (len(q), sorted(q)))] = 1
        for k in ks:
            if k not in (i, j): D[nxt, k] = D[k, nxt] = (D[i, k] + D[j, k] - D[i, j]) / 2
        D[nxt, nxt] = 0; del nodes[i], nodes[j]; nxt += 1
    ks = list(nodes); ln = [max(0, (D[ks[a], ks[b]] + D[ks[a], ks[c]] - D[ks[b], ks[c]]) / 2) for a, b, c in ((0, 1, 2), (1, 0, 2), (2, 0, 1))] if len(ks) == 3 else [0] * len(ks)
    return set(splits), "(" + ",".join(f"{nodes[k][1]}:{l:.4f}" for k, l in zip(ks, ln)) + ");"


def family(texts, rng):
    """Distance: 1 - mean share of one book's 6-syllable strings that occur in the other, both ways, per 500-syllable window; windows resampled 100 times."""
    sets = [{t[i:i + 6] for i in range(len(t) - 5)} for t in texts]; n = len(texts); w = [[[float(np.mean([c[i:i + 6] in sets[b] for i in range(len(c) - 5)])) for b in range(n)] for c in chunks(t)] for t in texts]; w = [np.array(v) for v in w]
    def dist(pick): 
        m = np.array([w[a][pick[a]].mean(0) for a in range(n)]); top = np.maximum(m, m.T); np.fill_diagonal(top, 1); return 1 - top           # containment of the better covered one: an excerpt is close to its source
    d = dist([slice(None)] * n); real, tree = neighbour_joining(d); hits = collections.Counter()
    for _ in range(100): hits.update(neighbour_joining(dist([rng.integers(len(v), size=len(v)) for v in w]))[0] & real)
    return d.round(3).tolist(), tree, {",".join(map(str, sorted(k))): hits[k] for k in real}


def main():
    rng = np.random.default_rng(0); out = {}; T = "본문 재사용: 찾기, 관계, 방향, 이본 나무"; step = [0]; total = 7
    def tick(k, v):
        out[k] = v; step[0] += 1; json.dump(out, open(OUT / "reuse.json", "w"), ensure_ascii=False); progress("2-reuse", "2. " + T, step[0], total, "done" if step[0] == total else "running"); print(k, json.dumps(v, ensure_ascii=False)[:1800], flush=True)
    progress("2-reuse", "2. " + T, 0, total); docs = documents(False); raw = {r["id"]: r["text"] for r in load()}; texts = []
    for d in docs: t = flat(re.sub(r"^\s*\d{8}\s*$", "", raw[d["id"]], flags=re.M)); c = int(len(t) * .03); texts.append(t[c:len(t) - c])
    X = [codes(t) for t in texts]; g = np.array([d["group"] for d in docs]); H = [np.unique(seeds(x)) for x in X]; seen = collections.defaultdict(set); allh = np.concatenate(H); owner = np.repeat(g, [len(h) for h in H]); u = np.unique(np.stack([allh, owner]), axis=1)[0]; v, n = np.unique(u, return_counts=True); banned = v[n >= COMMON]
    sizes, rates = [50, 100, 300, 1000], [0, .05, .1, .2, .3, .4]; jobs = [(z, r, k) for z in sizes for r in rates for k in range(60)]; res = spread(lambda z, r, k: trial(X, g, z, r, k, banned), jobs); tab = collections.defaultdict(list)
    for (z, r, _), q in zip(jobs, res): tab[f"{z}|{r}"].append(q)
    # false finds: every book against other books with the order of their 4-syllable pieces destroyed
    def noise(k):
        r = np.random.default_rng([3, k]); i, j = r.choice(len(X), 2, replace=False); p = [X[j][a:a + 12] for a in range(0, len(X[j]), 12)]; r.shuffle(p); return len(detect(X[i], np.concatenate(p), banned))
    fake = spread(noise, [(k,) for k in range(2000)]); tick("b1", dict(found={k: [round(float(np.mean([q >= .5 for q in v])), 3), round(float(np.mean(v)), 3)] for k, v in tab.items()}, false_blocks=int(sum(fake)), false_pairs=len(fake), stock=len(banned), kinds_of_seeds=len(v)))
    shared = collections.Counter(); where = collections.defaultdict(list); bs = set(banned.tolist())
    for k, h in enumerate(H):
        for q in h.tolist():
            if q not in bs: where[q].append(k)
    for ks in where.values():
        if len(ks) > 1: shared.update(itertools.combinations(ks, 2))
    todo = [p for p, c in shared.items() if c >= 10]; found = spread(lambda a, b: detect(X[a], X[b], banned), todo); pairs = []
    for (a, b), bl in zip(todo, found):
        if not bl: continue
        if len(X[a]) > len(X[b]): a, b = b, a; bl = [(c[2], c[3], c[0], c[1], c[4]) for c in bl]
        ma, mb = units([c[:2] for c in bl], len(X[a])), units([c[2:4] for c in bl], len(X[b])); on = np.flatnonzero(mb); ext = (on[-1] - on[0] + 1) / len(mb); order = np.array([c[2] for c in sorted(bl)]); up = float((order[1:] > order[:-1]).mean()) if len(order) > 1 else 1.
        da, db = docs[a], docs[b]; pairs.append(dict(a=da["id"][-5:], b=db["id"][-5:], a_title=da["title"], b_title=db["title"], a_year=da["year"], b_year=db["year"], s=round(float(ma.mean()), 3), l=round(float(mb.mean()), 3), extent=round(float(ext), 3), in_order=round(up, 2), same=round(float(np.average([c[4] for c in bl], weights=[c[1] - c[0] for c in bl])), 3), longest=int(max(c[1] - c[0] for c in bl)), syllables=int(ma.sum()), kin=bool(da["kin"] and da["kin"] == db["kin"]), kind=kind(ma.mean(), mb.mean(), ext), blocks=sorted(bl), ia=a, ib=b))
    pairs.sort(key=lambda p: -p["syllables"]); tick("b3", dict(pairs=[{k: v for k, v in p.items() if k not in ("ia", "ib")} for p in pairs], kinds=dict(collections.Counter(p["kind"] for p in pairs)), outside=dict(collections.Counter(p["kind"] for p in pairs if not p["kin"]))))
    cover = []; place = {"kin": np.zeros(20), "other": np.zeros(20)}; stock = np.zeros(20); cnt = 0
    for i, d in enumerate(docs):
        kin, oth = np.zeros(len(X[i]), bool), np.zeros(len(X[i]), bool)
        for p in pairs:
            if i in (p["ia"], p["ib"]):
                for c in p["blocks"]: (kin if p["kin"] else oth)[slice(*(c[:2] if i == p["ia"] else c[2:4]))] = True
        st = np.isin(seeds(X[i]), banned); cover.append(dict(id=d["id"][-5:], title=d["title"], type=d["type"], series=d["series"], year=d["year"], kin=round(float(kin.mean()), 3), other=round(float((oth & ~kin).mean()), 3), stock=round(float(st.mean()), 3)))
        for k, m in (("kin", kin), ("other", oth & ~kin)): place[k] += [q.mean() for q in np.array_split(m, 20)]
        stock += [q.mean() for q in np.array_split(st, 20)]
    tick("b2", dict(books=cover, place={k: (v / len(docs)).round(4).tolist() for k, v in place.items()}, stock=(stock / len(docs)).round(4).tolist(), by_type={t: {k: round(float(np.mean([c[k] for c in cover if c["type"] == t])), 3) for k in ("kin", "other", "stock")} for t in sorted({c["type"] for c in cover})}))
    sim = [r for r in spread(lambda k: planted(texts, g, k), [(k,) for k in range(400)]) if r["score"] is not None]; z = np.array([r["score"] for r in sim]); cut = {str(q): [round(float((z[np.abs(z) >= q] > 0).mean()), 3), round(float((np.abs(z) >= q).mean()), 3)] for q in (0, .25, .5, 1, 1.5, 2)}; level = next((float(q) for q, (acc, _) in cut.items() if acc >= .9), None)
    def direction(p):
        ma, mb = units([c[:2] for c in p["blocks"]], len(X[p["ia"]])), units([c[2:4] for c in p["blocks"]], len(X[p["ib"]])); ta, tb = np.array(list(texts[p["ia"]])), np.array(list(texts[p["ib"]])); return side("".join(ta[~ma]), "".join(tb[~mb]), "".join(ta[ma]))
    able = [p for p in pairs if p["syllables"] >= 500]; dirs = spread(direction, [(p,) for p in able]); rows = []
    for p, q in zip(able, dirs):
        if q is not None: first = None if not (p["a_year"] and p["b_year"]) or p["a_year"] == p["b_year"] else ("a" if p["a_year"] < p["b_year"] else "b"); rows.append(dict(a=p["a"], b=p["b"], a_title=p["a_title"], b_title=p["b_title"], a_year=p["a_year"], b_year=p["b_year"], kin=p["kin"], kind=p["kind"], syllables=p["syllables"], score=round(q, 3), source="a" if q > 0 else "b", firm=bool(level is not None and abs(q) >= level), earlier=first))
    dated = [r for r in rows if r["firm"] and r["earlier"]]; tick("b4", dict(planted=len(sim), accuracy=cut, level=level, pairs=rows, firm=sum(r["firm"] for r in rows), dated=len(dated), agree=sum(r["source"] == r["earlier"] for r in dated)))
    fam = collections.defaultdict(list); [fam[d["kin"]].append(i) for i, d in enumerate(docs) if d["kin"]]; trees = {}
    for k, v in fam.items():
        if len(v) >= 4: d, t, sup = family([texts[i] for i in v], rng); trees[k] = dict(books=[dict(id=docs[i]["id"][-5:], title=docs[i]["title"], year=docs[i]["year"], publisher=docs[i]["publisher"]) for i in v], distance=d, newick=t, support=sup)
    tick("b5", trees)
    # who shares with whom, beyond variants of one work: one vote for each pair of works
    kin = np.array([d["kin"] or d["id"] for d in docs]); link = {tuple(sorted((kin[p["ia"]], kin[p["ib"]]))): (p["ia"], p["ib"]) for p in pairs if not p["kin"] and p["syllables"] >= 200}; E = np.array(list(link.values())); pub = np.array([d["publisher"].split(":")[0].strip() if not re.search("不明|미상", d["publisher"]) else "" for d in docs]); typ = np.array([d["type"] for d in docs]); ser = np.array([d["series"] for d in docs]); yr = np.array([d["year"] or 0 for d in docs])
    f = {"같은 발행처": lambda o: ((pub[o][E[:, 0]] == pub[o][E[:, 1]]) & (pub[o][E[:, 0]] != "")).mean(), "같은 유형": lambda o: (typ[o][E[:, 0]] == typ[o][E[:, 1]]).mean(), "같은 총서": lambda o: (ser[o][E[:, 0]] == ser[o][E[:, 1]]).mean(), "발행년 차이 2년 안": lambda o: ((np.abs(yr[o][E[:, 0]] - yr[o][E[:, 1]]) <= 2) & (yr[o][E] > 0).all(1)).mean()}; me = np.arange(len(docs)); b6 = {"pairs": len(E)}
    for k, q in f.items(): null = np.array([q(rng.permutation(len(docs))) for _ in range(2000)]); b6[k] = dict(share=round(float(q(me)), 3), expected=round(float(null.mean()), 3), p=round(float((1 + (null >= q(me)).sum()) / 2001), 4))
    tick("b6", b6)
    W = json.load(open(OUT / "boundary.json"))["a4"]["books"]; score = {b["id"]: b for b in W}; dif = []          # do the windows that are shared speak the older language?
    for i, d in enumerate(docs):
        b = score.get(d["id"][-5:])
        if not b: continue
        m = np.zeros(len(X[i]), bool)
        for p in pairs:
            if i in (p["ia"], p["ib"]):
                for c in p["blocks"]: m[slice(*(c[:2] if i == p["ia"] else c[2:4]))] = True
        w = np.array(b["windows"]); r = np.array([q.mean() for q in np.array_split(m, len(w))]); hi, lo = r >= .5, r < .1
        if hi.sum() >= 2 and lo.sum() >= 2: dif.append((d["group"], d["series"], float(w[hi].mean() - w[lo].mean()), d["title"]))
    by = collections.defaultdict(list); [by[a].append(c) for a, _, c, _ in dif]; m = np.array([np.mean(v) for v in by.values()]); bt = [float(rng.choice(m, len(m)).mean()) for _ in range(5000)] if len(m) else [0]; tick("b8", dict(books=len(dif), groups=len(m), difference=round(float(m.mean()), 3) if len(m) else None, ci=[round(float(q), 3) for q in np.percentile(bt, [2.5, 97.5])], each=[(t, se, round(c, 2)) for _, se, c, t in sorted(dif, key=lambda q: q[2])]))


if __name__ == "__main__": main()
