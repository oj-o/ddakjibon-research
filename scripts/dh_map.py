"""Learning without labels: nouns found by their particles, topics, clusters, book networks, publishing ties, change over time, narrative curves."""
import collections, json, math, re, sys, warnings
import networkx as nx, numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import NMF, PCA
from sklearn.metrics import adjusted_mutual_info_score as ami, adjusted_rand_score as ari
from dh_data import HANJA_BOOK, OUT, documents, progress, unknown
from genre_features import WORDS
from genre_reuse import flat
warnings.filterwarnings("ignore")
JOSA = [flat(x, ready=True) for x in "이 가 은 는 을 를 의 에 와 과 로 으로 도 에게 에서 이라 이여 이나 만 다려 게".split()]
START = r"(?<![가-힣\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff○])"      # not inside a word and not a particle after Chinese characters
POINT = "^(" + "|".join(flat(x, ready=True) for x in "그 내 이집 이일 이말 이놈 우리 두눈 한것 제집 네집 저의 무삼 엇던 이런 그런 하난".split()) + ")"   # pointing words
PERIODS = [(1900, 1913, "~1913"), (1914, 1916, "1914~16"), (1917, 1919, "1917~19"), (1920, 1940, "1920~")]
period = lambda y: next((n for a, b, n in PERIODS if y and a <= y <= b), None)


def nouns(docs):
    """Strings of 2-4 syllables that stand at a word start with many different particles, in many unrelated books."""
    after, where, shape = collections.defaultdict(collections.Counter), collections.defaultdict(set), collections.defaultdict(collections.Counter)
    josa = sorted(set(JOSA), key=len, reverse=True)
    for d in docs:
        for w in re.findall(START + r"[가-힣]{3,7}", d["plain"]):
            k = flat(w, ready=True)
            for n in (2, 3, 4):
                if k[n:] in josa: after[k[:n]][k[n:]] += 1; where[k[:n]].add(d["group"]); shape[k[:n]][w[:n]] += 1
    good = {}
    for x, c in after.items():
        total = sum(c.values()); h = -sum(v / total * math.log2(v / total) for v in c.values())
        if len(where[x]) >= 8 and len(c) >= 6 and h >= 1.9 and not re.match(POINT, x) and not (len(x) > 2 and x[-1] in josa and x[:-1] in after and sum(after[x[:-1]].values()) > total): good[x] = total
    return good, {x: shape[x].most_common(1)[0][0] for x in good}


def counts(docs, vocab):
    """Longest match inside words: how often each noun begins a word."""
    index = {x: i for i, x in enumerate(vocab)}; m = np.zeros((len(docs), len(vocab)), dtype=np.float32)
    for r, d in enumerate(docs):
        for w in re.findall(START + r"[가-힣]{2,}", d["plain"]):
            k = flat(w, ready=True)
            for n in (4, 3, 2):
                if (i := index.get(k[:n])) is not None: m[r, i] += 1; break
    return m


def one_vote(docs):
    """The longest book of each leakage group."""
    best = {}
    for i, d in enumerate(docs):
        if d["group"] not in best or len(d["key"]) > len(docs[best[d["group"]]]["key"]): best[d["group"]] = i
    return sorted(best.values())


def agreement(a, b, shuffles=500, rng=np.random.default_rng(1)):
    a, b = np.asarray(a), np.asarray(b); real = ari(a, b)
    return dict(ari=round(real, 3), ami=round(ami(a, b), 3), p=round((1 + sum(ari(rng.permutation(a), b) >= real for _ in range(shuffles))) / (shuffles + 1), 4))


def ties(left, right, shuffles=5000, rng=np.random.default_rng(2), least=5):
    """Pairs that occur together more or less often than when one side is shuffled."""
    ln, rn = sorted(set(left)), sorted(set(right)); li, ri = np.array([ln.index(x) for x in left]), np.array([rn.index(x) for x in right])
    tab = lambda r: np.bincount(li * len(rn) + r, minlength=len(ln) * len(rn)).reshape(len(ln), len(rn))
    real = tab(ri); null = np.stack([tab(rng.permutation(ri)) for _ in range(shuffles)]); mean, sd = null.mean(0), null.std(0) + 1e-9; z = (real - mean) / sd
    bound = np.percentile(np.abs((null - mean) / sd).max((1, 2)), 95)          # one bound for all pairs together
    out = [dict(left=ln[i], right=rn[j], n=int(real[i, j]), expected=round(float(mean[i, j]), 2), z=round(float(z[i, j]), 2), clear=bool(abs(z[i, j]) > bound)) for i in range(len(ln)) for j in range(len(rn)) if (real[i, j] >= 3 or mean[i, j] >= least) and abs(z[i, j]) >= 2]
    e = real.sum(1, keepdims=True) * real.sum(0, keepdims=True) / real.sum(); chi = ((real - e) ** 2 / e).sum(); nc = ((null - e) ** 2 / e).sum((1, 2))
    return dict(n=len(left), v=round(float(math.sqrt(chi / real.sum() / (min(real.shape) - 1))), 3), p=round(float((1 + (nc >= chi).sum()) / (shuffles + 1)), 4), bound=round(float(bound), 2), pairs=sorted(out, key=lambda r: -r["z"]))


def curves(docs, bins=10):
    """Share of a word group falling in each tenth of the book; compared with the same book's tenths shuffled."""
    out = {}; rng = np.random.default_rng(3); types = sorted({d["type"] for d in docs})
    for name, words in WORDS.items():
        rows = []
        for d in docs:
            k = d["key"]; step = len(k) / bins; c = np.array([sum(k[int(i * step):int((i + 1) * step)].count(w) for w in words) for i in range(bins)], float)
            rows.append(c / c.sum() if c.sum() >= 10 else None)
        out[name] = {}
        for t in types:
            by = collections.defaultdict(list)
            for d, r in zip(docs, rows):
                if d["type"] == t and r is not None: by[d["group"]].append(r)
            if len(by) < 6: continue
            x = np.array([np.mean(v, 0) for v in by.values()]); m = x.mean(0); real = m.var()
            null = [np.mean([rng.permutation(v) for v in x], 0).var() for _ in range(10000)]
            at = float((x * (np.arange(bins) + .5) / bins).sum(1).mean())
            out[name][t] = dict(books=len(by), curve=[round(float(v) * bins, 2) for v in m], centre=round(at, 3), peak=int(m.argmax()) + 1, p=round((1 + sum(v >= real for v in null)) / 10001, 5))
    return out


def main():
    total = 7; step = lambda n: progress("3-map", "3. 군집, 화제, 관계망, 서사 곡선", n, total, "done" if n == total else "running", "단계")
    every = documents(); keep = [i for i, d in enumerate(every) if d["hanja"] <= HANJA_BOOK]; docs = [every[i] for i in keep]; reps = one_vote(docs); types = [d["type"] for d in docs]; out = dict(books=len(docs), groups=len(reps)); step(0)
    vocab, shape = nouns(docs); names = sorted(vocab, key=lambda x: -vocab[x]); m = counts(docs, names)
    df = np.array([len({docs[i]["group"] for i in np.flatnonzero(m[:, j])}) for j in range(len(names))]); ok = (df >= 10) & (df <= .6 * len(reps)); names = [n for n, o in zip(names, ok) if o]; m = m[:, ok]
    out["nouns"] = dict(found=len(vocab), used=len(names), top=[shape[n] for n in names[:60]]); print(out["nouns"], flush=True); step(1)
    if "nouns" in sys.argv: return
    # topics: fitted on one book per group, then applied to all; stability over 10 starts
    share = m / m.sum(1, keepdims=True); w = np.log1p(m) * np.log(len(docs) / (1 + (m > 0).sum(0))); w /= np.linalg.norm(w, axis=1, keepdims=True)
    best = None
    for k in (16,):
        runs = [NMF(k, init="nndsvda" if s == 0 else "random", random_state=s, max_iter=600).fit(w[reps]) for s in range(10)]
        tops = [[set(np.argsort(-c)[:15]) for c in r.components_] for r in runs]
        stable = [np.mean([max(len(t & u) / len(t | u) for u in other) for other in tops[1:]]) for t in tops[0]]
        best = runs[0]
    load = best.transform(w); load = load / (load.sum(1, keepdims=True) + 1e-12); topics = []
    for k, c in enumerate(best.components_):
        mean = {t: float(np.mean([load[i, k] for i in reps if types[i] == t])) for t in set(types)}
        topics.append(dict(words=[shape[names[j]] for j in np.argsort(-c)[:15]], stability=round(float(stable[k]), 2), types=sorted(((t, round(v, 3)) for t, v in mean.items()), key=lambda x: -x[1])[:4], books=[docs[i]["title"] for i in np.argsort(-load[:, k])[:6]],
                           periods={n: round(float(np.mean([load[i, k] for i in reps if period(docs[i]["year"]) == n])), 3) for *_, n in PERIODS}))
    out["topics"] = topics; [print(t["stability"], t["words"], t["types"], flush=True) for t in topics]; step(2)
    # clusters
    f = np.load(OUT / "features.npz"); assert list(f["ids"]) == [d["id"] for d in every]; f = {k: f[k][keep] for k in f.files if k != "ids"}
    mats = {"문체": f["style"], "표기": f["spell"], "어휘": f["lex"], "의미": f["sem"], "모두": f["all"], "화제": load}
    labels = {"유형": types, "총서": [d["series"] for d in docs], "시기": [period(d["year"]) or "미상" for d in docs], "발행처": [d["publisher"].split(":")[0].strip() for d in docs]}
    out["clusters"] = {}
    for name, x in mats.items():
        x = x[reps]; x = PCA(min(50, x.shape[1]), random_state=0).fit_transform(x)
        for how, k, c in [(how, k, (KMeans(k, n_init=20, random_state=0) if how == "k-평균" else AgglomerativeClustering(k)).fit_predict(x)) for how in ("k-평균", "계층") for k in (2, 12)]:
            row = {l: agreement(c, [v[i] for i in reps]) for l, v in labels.items()}; out["clusters"][f"{name}|{how}|{k}"] = row
            print(name, how, k, {a: (b["ari"], b["ami"], b["p"]) for a, b in row.items()}, flush=True)
            if (name, how, k) == ("모두", "계층", 12): out["twelve"] = [dict(size=int((c == q).sum()), types=collections.Counter(types[i] for i, z in zip(reps, c) if z == q).most_common(4), years=sorted(docs[i]["year"] for i, z in zip(reps, c) if z == q and docs[i]["year"])[::max(1, int((c == q).sum()) // 4)], books=[docs[i]["title"] for i, z in zip(reps, c) if z == q][:8]) for q in range(12)]
    step(3)
    # network of neighbours (one book per group), meaning and vocabulary together
    z = [mats[n][reps] / np.linalg.norm(mats[n][reps], axis=1, keepdims=True) for n in ("의미", "어휘")]; sim = sum(x @ x.T for x in z) / 2; np.fill_diagonal(sim, -9)
    near = np.argsort(-sim, 1)[:, :6]; G = nx.Graph(); G.add_nodes_from(range(len(reps)))
    for a in range(len(reps)):
        for b in near[a]:
            if a in near[b]: G.add_edge(a, int(b), weight=float(max(sim[a, b], .001)))
    part = nx.community.louvain_communities(G, seed=0); member = {n: i for i, c in enumerate(part) for n in c}; rt = [types[i] for i in reps]; nx.set_node_attributes(G, dict(enumerate(rt)), "type"); nx.set_node_attributes(G, {a: docs[i]["series"] for a, i in enumerate(reps)}, "series")
    rng = np.random.default_rng(5); between = nx.betweenness_centrality(G)
    def mix(labels): return np.mean([labels[a] == labels[b] for a, b in G.edges])
    null = [mix(list(rng.permutation(rt))) for _ in range(1000)]
    bridges = []
    for a in G:
        nb = [rt[b] for b in G[a]]
        if len(nb) >= 3:
            c = collections.Counter(nb); own = c.get(rt[a], 0) / len(nb)
            bridges.append(dict(id=docs[reps[a]]["id"], title=docs[reps[a]]["title"], type=rt[a], degree=len(nb), own=round(own, 2), between=round(between[a], 3), neighbours=[docs[reps[b]]["title"] for b in G[a]], neighbour_types=c.most_common(3)))
    cross = collections.Counter(tuple(sorted((rt[a], rt[b]))) for a, b in G.edges if rt[a] != rt[b]); size = collections.Counter(rt)
    out["network"] = dict(nodes=len(G), edges=G.number_of_edges(), alone=sum(d == 0 for _, d in G.degree), same_type=round(float(mix(rt)), 3), same_type_shuffled=round(float(np.mean(null)), 3), assortativity_type=round(nx.attribute_assortativity_coefficient(G, "type"), 3), assortativity_series=round(nx.attribute_assortativity_coefficient(G, "series"), 3),
                          communities=[dict(size=len(c), types=collections.Counter(rt[n] for n in c).most_common(4), books=[docs[reps[n]]["title"] for n in sorted(c, key=lambda n: -G.degree(n))[:8]]) for c in sorted(part, key=len, reverse=True) if len(c) > 2], modularity=round(nx.community.modularity(G, part), 3), community_type=agreement([member[a] for a in G], rt),
                          cross=[dict(pair=p, n=n) for p, n in cross.most_common(15)], bridges=sorted(bridges, key=lambda b: (b["own"], -b["between"])))
    pos = nx.spring_layout(G, seed=2, k=.35, iterations=300)
    out["layout"] = dict(nodes=[dict(id=docs[i]["id"], title=docs[i]["title"], year=docs[i]["year"], code=docs[i]["code"], type=rt[a], x=round(float(pos[a][0]), 4), y=round(float(pos[a][1]), 4), community=member[a]) for a, i in enumerate(reps)], edges=[[int(a), int(b)] for a, b in G.edges])
    print({k: v for k, v in out["network"].items() if k != "bridges"}, *out["network"]["bridges"][:25], sep="\n", flush=True); step(4)
    # publishing ties: one vote per family and publisher
    once = lambda key: list({(d["kin"] or d["id"], key(d), d["type"]): d for d in docs}.values())
    pubs = lambda d: d["publisher"].split(":")[0].strip(); issuer = lambda d: d["issuer"].split(",")[0].strip()
    for name, key in (("발행처", pubs), ("발행자", issuer)):
        rows = [d for d in once(key) if key(d) and not unknown(key(d))]; big = {k for k, n in collections.Counter(map(key, rows)).items() if n >= 5}; rows = [d for d in rows if key(d) in big]
        out["ties_" + name] = ties([key(d) for d in rows], [d["type"] for d in rows]); print(name, out["ties_" + name], flush=True)
    rows = [d for d in {(d["kin"] or d["id"], period(d["year"])): d for d in docs}.values() if period(d["year"])]; out["ties_시기"] = ties([period(d["year"]) for d in rows], [d["type"] for d in rows])
    tab = collections.Counter((period(d["year"]), d["type"]) for d in rows); out["by_period"] = {n: {t: tab[n, t] for t in sorted(set(types))} for *_, n in PERIODS}; print(out["ties_시기"], out["by_period"], flush=True); step(5)
    # words that rise or fall with the year inside the same type (rank correlation, bound from shuffled years)
    from scipy.stats import rankdata
    use = [i for i in reps if docs[i]["year"]]; x = np.log1p(1e4 * share[use]); y = np.array([docs[i]["year"] for i in use], float); t = np.array([types[i] for i in use])
    def inside(v):
        r = np.zeros_like(v, dtype=float)
        for q in set(t):
            k = t == q
            if k.sum() > 1: r[k] = (rankdata(v[k], axis=0) - (k.sum() + 1) / 2) / k.sum()
        return r
    unit = lambda v: v / (np.linalg.norm(v, axis=0) + 1e-9); rx = unit(inside(x)); ry = unit(inside(y)); c = rx.T @ ry; rng = np.random.default_rng(6); nulls = []
    for _ in range(1000):
        p = y.copy()
        for q in set(t): k = np.flatnonzero(t == q); p[k] = y[rng.permutation(k)]
        nulls.append(np.abs(rx.T @ unit(inside(p))).max())
    bound = float(np.percentile(nulls, 95)); o = np.argsort(-c)
    out["change"] = dict(books=len(use), bound=round(bound, 3), rising=[(shape[names[j]], round(float(c[j]), 2)) for j in o[:30]], falling=[(shape[names[j]], round(float(c[j]), 2)) for j in o[::-1][:30]]); print(out["change"], flush=True); step(6)
    out["curves"] = curves(docs)
    for n, v in out["curves"].items(): print(n, {t: (r["books"], r["centre"], r["peak"], r["p"]) for t, r in v.items()}, flush=True)
    json.dump(out, open(OUT / "map.json", "w"), ensure_ascii=False, indent=1); step(7)


if __name__ == "__main__":
    main()
