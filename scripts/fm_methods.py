"""Field methods: one standard method of each field, run beside the study's own method to see whether they agree. CPU only.
  A. Stylometry (boundary study): Burrows's Delta and Cosine Delta on the most frequent character n-grams, nearest centroid,
     the same grouped folds as br_boundary; rolling Delta over the same 2,000-syllable windows, compared with a4.
  B. Phylogenetics (reuse/stemma study): neighbour joining and UPGMA on the substantive and accidental distance matrices
     of the 춘향 family, compared with the maximum-parsimony splits of br_stemma.
  C. Network analysis (types study): k-nearest-neighbour graph of the 1,208 DH features, Louvain communities,
     agreement with the 12 types and the two series (ARI, NMI) against shuffled labels.
Writes data/fm/methods.json."""
import json, sys, warnings
import numpy as np, networkx as nx
from pathlib import Path
from collections import Counter
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
sys.path.insert(0, "scripts")
from dh_data import documents
from dh_learn import folds, macro
warnings.filterwarnings("ignore")
OUT = Path("data/fm"); OUT.mkdir(exist_ok=True); NEW, OLD = "신", "고대"; rng = np.random.default_rng(0)


def grams(text, n):
    c = Counter(text[i:i + n] for i in range(len(text) - n + 1)); return c


def rel(texts, vocab):
    at = {v: k for k, v in enumerate(vocab)}; x = np.zeros((len(texts), len(vocab)), np.float32)
    for r, t in enumerate(texts):
        tot = 0
        for n in (1, 2):
            for g, c in grams(t, n).items():
                tot += c if n == 1 else 0
                if g in at: x[r, at[g]] += c
        x[r] /= max(tot, 1)
    return x


def delta_predict(xa, ya, xb, cosine):
    mu, sd = xa.mean(0), xa.std(0) + 1e-9; za, zb = (xa - mu) / sd, (xb - mu) / sd; out = []
    cent = {c: za[ya == c].mean(0) for c in (OLD, NEW)}
    for z in zb:
        if cosine: d = {c: 1 - z @ v / (np.linalg.norm(z) * np.linalg.norm(v) + 1e-9) for c, v in cent.items()}
        else: d = {c: np.abs(z - v).mean() for c, v in cent.items()}
        out.append((d[OLD] - d[NEW]))            # > 0: nearer to 신
    return np.array(out)


def part_a():
    docs = [d for d in documents() if d["series"] in (OLD, NEW)]; keys = [d["key"] for d in docs]
    y = np.array([d["series"] for d in docs]); g = np.array([d["group"] for d in docs]); res = {}
    total = Counter();
    for k in keys:
        total.update(grams(k, 1)); total.update(grams(k, 2))
    ranked = [w for w, _ in total.most_common(3000)]; full = rel(keys, ranked)
    for mfc in (100, 300, 1000, 3000):
        x = full[:, :mfc]
        for cosine in (False, True):
            f1 = []
            for seed in range(5):
                p = np.empty(len(y), object)
                for a, b in folds(y, g, seed):
                    # the vocabulary is ranked on all books; that leaks nothing about labels, as in classic Delta studies
                    p[b] = np.where(delta_predict(x[a], y[a], x[b], cosine) > 0, NEW, OLD)
                f1.append(macro(y, p.astype(str)))
            res[f"{'코사인 델타' if cosine else '버로스 델타'} {mfc}"] = [round(float(np.mean(f1)), 3), round(float(np.std(f1)), 3)]
        print(mfc, res, flush=True)
    # rolling Cosine Delta, 1,000 MFC, same windows and fold scheme as br_boundary.windows (seed 0)
    size = 2000; w = [[k[i:i + size] for i in range(0, max(1, len(k) - size // 2), size)] for k in keys]
    own = np.concatenate([[i] * len(v) for i, v in enumerate(w)]); flat = [t for v in w for t in v]
    xw = rel(flat, ranked[:1000]); xb = full[:, :1000]; score = np.zeros(len(flat))
    for a, b in folds(y, g, 0):
        bw = np.flatnonzero(np.isin(own, b)); score[bw] = delta_predict(xb[a], y[a], xw[bw], True)
    wf1 = macro(y[own], np.where(score > 0, NEW, OLD))
    a4 = {b["id"]: b for b in json.load(open("data/br/boundary.json"))["a4"]["books"]}; books = []
    for i, d in enumerate(docs):
        hi = score[own == i] > 0; turns = int((hi[1:] != hi[:-1]).sum())
        null = [int((q[1:] != q[:-1]).sum()) for q in (rng.permutation(hi) for _ in range(1000))]
        books.append(dict(id=d["id"][-5:], title=d["title"], series=y[i], share=round(float(hi.mean()), 3), n=int(len(hi)), turns=turns,
                          p_blocks=round((1 + sum(q <= turns for q in null)) / 1001, 4), a4_share=a4.get(d["id"][-5:], {}).get("share")))
    mixed = [b for b in books if .2 <= b["share"] <= .8]; ps = sorted(b["p_blocks"] for b in mixed); ok = max([p for k, p in enumerate(ps, 1) if p <= .05 * k / len(ps)], default=0)
    blocks = [b["title"] for b in mixed if b["p_blocks"] <= ok]
    a4mixed = {b["title"] for b in a4.values() if .2 <= b["share"] <= .8}; a4blocks = ["배비쟝젼", "셩산명경", "화간앵", "진대방젼", "대월셔상긔", "부룡현"]
    both = [b for b in books if b["a4_share"] is not None]; rho = spearmanr([b["share"] for b in both], [b["a4_share"] for b in both])[0]
    # misread books: which side does whole-book Cosine Delta put each book on (5 seeds, majority)
    p_all = np.zeros(len(y))
    for seed in range(5):
        for a, b in folds(y, g, seed): p_all[b] += delta_predict(xb[a], y[a], xb[b], True) > 0
    away = np.where(y == NEW, 5 - p_all, p_all) / 5
    sure = json.load(open("data/br/boundary.json"))["a5"]["books"]; sure_ids = {s["id"] for s in sure if s.get("sure")}
    ids = [d["id"][-5:] for d in docs]; delta_away = {ids[i] for i in range(len(ids)) if away[i] >= .6}
    res["rolling"] = dict(window_f1=round(float(wf1), 3), a4_window_f1=0.866, mixed=len(mixed), a4_mixed=len(a4mixed), mixed_overlap=len({b["title"] for b in mixed} & a4mixed),
                          blocks=blocks, a4_blocks_found=[t for t in a4blocks if any(t in b for b in blocks)], share_rho_with_a4=round(float(rho), 3))
    res["misread"] = dict(delta_away=len(delta_away), sure_a5=len(sure_ids), overlap=len(delta_away & sure_ids),
                          sure_also_by_delta=round(len(delta_away & sure_ids) / max(1, len(sure_ids)), 3))
    return res


def nj(d, names):
    """Neighbour joining; returns the set of splits (as frozensets of leaf names on the side without leaf 0)."""
    d = {(a, b): d[i][j] for i, a in enumerate(names) for j, b in enumerate(names)}; nodes = list(names); edges = []; k = 0
    while len(nodes) > 2:
        n = len(nodes); r = {a: sum(d[a, b] for b in nodes if b != a) for a in nodes}
        a, b = min(((a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]), key=lambda p: (n - 2) * d[p] - r[p[0]] - r[p[1]])
        u = ("u", k); k += 1; edges += [(u, a), (u, b)]
        for c in nodes:
            if c not in (a, b): d[u, c] = d[c, u] = (d[a, c] + d[b, c] - d[a, b]) / 2
        nodes = [c for c in nodes if c not in (a, b)] + [u]
    edges.append(tuple(nodes)); return splits(edges, names)


def upgma(d, names):
    edges = []; leaf = {(n,): n for n in names}; D = {((a,), (b,)): d[i][j] for i, a in enumerate(names) for j, b in enumerate(names) if i != j}; groups = [(n,) for n in names]
    while len(groups) > 1:
        a, b = min(((a, b) for i, a in enumerate(groups) for b in groups[i + 1:]), key=lambda p: D[p])
        m = a + b; edges += [(m, a), (m, b)]
        for c in groups:
            if c not in (a, b): D[m, c] = D[c, m] = (D[a, c] * len(a) + D[b, c] * len(b)) / len(m)
        groups = [c for c in groups if c not in (a, b)] + [m]
    return splits([(leaf.get(u, u), leaf.get(v, v)) for u, v in edges], names)


def splits(edges, names):
    g = nx.Graph(edges); out = set()
    for e in list(g.edges):
        h = g.copy(); h.remove_edge(*e); side = nx.node_connected_component(h, e[0]); leaves = frozenset(n for n in side if n in names)
        if 1 < len(leaves) < len(names) - 1:
            if names[0] in leaves: leaves = frozenset(names) - leaves
            out.add(leaves)
    return out


def part_b():
    fam = [f for f in json.load(open("data/br/stemma.json"))["families"] if len(f["ids"]) == 6][0]; names = [str(i) for i in range(6)]
    def norm(s): return frozenset(s) if "0" not in s else frozenset(names) - frozenset(s)
    pars = {norm(k.split(",")): v for k, v in fam["splits"].items()}; acc = {norm(k.split(",")) for k in fam["accidental_splits"]}; out = {}
    for which, mat, ref in (("실질 이문", fam["d_sub"], set(pars)), ("표기 이문", fam["d_acc"], acc)):
        m = [[0 if i == j else mat[i][j] for j in range(6)] for i in range(6)]
        for meth, f in (("이웃 결합(NJ)", nj), ("UPGMA", upgma)):
            s = f(m, names); out[f"{which} · {meth}"] = dict(splits=sorted(",".join(sorted(x)) for x in s), parsimony=sorted(",".join(sorted(x)) for x in ref),
                                                          shared=len(s & ref), rf=len(s ^ ref), max_rf=len(s) + len(ref))
    out["witnesses"] = [w["title"] for w in fam["witnesses"]]; out["parsimony_support"] = {",".join(sorted(k)): v for k, v in pars.items()}
    return out


def part_c():
    docs = documents(); f = np.load("data/dh/features.npz"); at = {i: k for k, i in enumerate(f["ids"])}; res = {}
    types = np.array([d["type"] for d in docs]); series = np.array([d["series"] for d in docs])
    for block, k in [(b, 10) for b in ("style", "spell", "lex", "sem", "all")] + [("all", 5), ("all", 20)]:
        x = f[block][[at[d["id"]] for d in docs]].astype(float)
        x = (x - x.mean(0)) / (x.std(0) + 1e-9); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9; s = x @ x.T; np.fill_diagonal(s, -1)
        G = nx.Graph()
        for i in range(len(docs)):
            for j in np.argsort(-s[i])[:k]: G.add_edge(i, int(j), weight=float(s[i, j]))
        runs = []
        for seed in range(10):
            com = nx.community.louvain_communities(G, weight="weight", seed=seed); lab = np.empty(len(docs), int)
            for c, members in enumerate(com): lab[list(members)] = c
            runs.append((len(com), ari(types, lab), nmi(types, lab), ari(series, lab), nx.community.modularity(G, com, weight="weight"), lab))
        null = [ari(rng.permutation(types), runs[0][5]) for _ in range(1000)]
        best = max(runs, key=lambda r: r[4]); lab = best[5]
        # how pure each community is: its biggest type and that type's share
        comp = [dict(size=int((lab == c).sum()), top=Counter(types[lab == c]).most_common(2), series=Counter(series[lab == c]).most_common(2)) for c in np.unique(lab)]
        res[f"{block} k={k}"] = dict(communities=[r[0] for r in runs], ari_types=round(float(np.mean([r[1] for r in runs])), 3), nmi_types=round(float(np.mean([r[2] for r in runs])), 3),
                            ari_series=round(float(np.mean([r[3] for r in runs])), 3), modularity=round(float(np.mean([r[4] for r in runs])), 3),
                            ari_null95=round(float(np.percentile(null, 95)), 3), best=[dict(size=c["size"], top=[[t, int(n)] for t, n in c["top"]], series=[[t, int(n)] for t, n in c["series"]]) for c in comp])
        print(block, k, {a: b for a, b in res[f"{block} k={k}"].items() if a != "best"}, flush=True)
    return res


if __name__ == "__main__":
    out = {}
    out = json.load(open(OUT / "methods.json")) if (OUT / "methods.json").exists() else {}
    for name, f in (("B", part_b), ("C", part_c), ("A", part_a)):
        if name in sys.argv[1:] or len(sys.argv) == 1: out[name] = f(); json.dump(out, open(OUT / "methods.json", "w"), ensure_ascii=False, indent=1); print(name, "done", flush=True)
