"""Collation and stemma of the close variants (classical textual criticism, done by machine). CPU only.

Substantive variants (the reading changes when spelling is flattened) and accidental variants (only the spelling differs) are kept apart, as an
editor would. Trees: maximum parsimony on the informative substantive variants (all trees searched for up to 8 witnesses), bootstrap of variant sites.
Accidentals are compared with the printing houses."""
import collections, difflib, itertools, json, re
import numpy as np
from pathlib import Path
import openai_study as s
from dh_data import documents
from genre_catalog import load
from genre_reuse import flat
from br_reuse import codes, detect, progress, spread

OUT = Path("data/br"); MAXW, BOOT = 8, 300


def witnesses():
    """Families: books joined when the shorter is covered 30% or more and 3,000 syllables or more are shared (partial witnesses are missing elsewhere)."""
    pairs = json.load(open(OUT / "reuse.json"))["b3"]["pairs"]; edges = [(p["a"], p["b"]) for p in pairs if p["s"] >= .3 and p["syllables"] >= 3000]; parent = {}
    def root(x):
        while parent.get(x, x) != x: x = parent[x]
        return x
    for a, b in edges: parent[root(a)] = root(b)
    fam = collections.defaultdict(set)
    for a, b in edges: fam[root(a)] |= {a, b}
    return [sorted(v) for v in fam.values() if len(v) >= 3]


def collate(base, other):
    """Readings of `other` against base positions: {(pos, 0): flat reading replacing base[pos]} for substitutions and deletions, {(pos, 1): inserted before pos};
    and the base positions covered. Strings are flat keys; `raw` gives the printed spelling for the accidentals."""
    sub, cov, same = {}, np.zeros(len(base.key), bool), []
    for a0, a1, b0, b1, _ in detect(codes(base.key), codes(other.key)):
        m = difflib.SequenceMatcher(None, base.key[a0:a1], other.key[b0:b1], autojunk=False); cov[a0:a1] = True
        for op, i0, i1, j0, j1 in m.get_opcodes():
            i0, i1, j0, j1 = i0 + a0, i1 + a0, j0 + b0, j1 + b0
            if op == "equal": same.append((i0, i1, j0))
            elif op == "insert": sub[i0, 1] = other.key[j0:j1]
            else:
                for k, i in enumerate(range(i0, i1)): sub[i, 0] = other.key[j0 + k] if op == "replace" and j0 + k < j1 else ""
                if op == "replace" and j1 - j0 > i1 - i0: sub[i1, 1] = other.key[j0 + (i1 - i0):j1]
    return sub, cov, same


class Text:
    def __init__(self, d, raw):
        t = re.sub(r"^\s*\d{8}\s*$", "", raw, flags=re.M); r = s.readable(t); self.key, self.where = flat(r, places=True, ready=True); self.raw = [r[w] for w in self.where]; c = int(len(self.key) * .03); self.key, self.raw = self.key[c:len(self.key) - c], self.raw[c:len(self.raw) - c]; self.d = d


def fitch(tree, m):
    """Parsimony length of each site on an unrooted tree given as edges over leaves 0..n-1 and inner nodes; m: (witness, site) bit masks, 0 = missing."""
    n = m.shape[0]; adj = collections.defaultdict(list)
    for a, b in tree: adj[a].append(b); adj[b].append(a)
    full = np.full(m.shape[1], 0xFFFF, np.uint32); cost = np.zeros(m.shape[1], np.int32)
    def down(v, up):
        if v < n: return np.where(m[v] == 0, full, m[v])
        sets = [down(c, v) for c in adj[v] if c != up]; x = sets[0]
        for y in sets[1:]: both = x & y; cost[:] += both == 0; x = np.where(both == 0, x | y, both)
        return x
    down(n, None); return cost


def trees(n):
    """Every unrooted binary tree on n leaves (inner nodes numbered from n), by stepwise addition."""
    out = [[(0, n), (1, n), (2, n)]]
    for leaf in range(3, n):
        nxt = []
        for t in out:
            inner = n + leaf - 2
            for k, (a, b) in enumerate(t): nxt.append(t[:k] + t[k + 1:] + [(a, inner), (inner, b), (leaf, inner)])
        out = nxt
    return out


def splits(tree, n):
    adj = collections.defaultdict(list)
    for a, b in tree: adj[a].append(b); adj[b].append(a)
    def below(v, up): return {v} if v < n else set().union(*(below(c, v) for c in adj[v] if c != up))
    out = set()
    for a, b in tree:
        if a >= n and b >= n: q = frozenset(below(b, a)); out.add(min(q, frozenset(range(n)) - q, key=lambda z: (len(z), sorted(z))))
    return out


def matrix(texts):
    """Base = the longest witness. Sites where at least two witnesses cover the place and readings differ."""
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i].key)); base = texts[order[0]]; col = {order[0]: ({}, np.ones(len(base.key), bool), [(0, len(base.key), 0)])}
    for i in order[1:]: col[i] = collate(base, texts[i])
    keys = sorted({k for v in col.values() for k in v[0]}); sub_rows, acc = [], collections.Counter()
    for k in keys:
        read = {}
        for i, (sub, cov, _) in col.items():
            if not cov[min(k[0], len(cov) - 1)]: continue
            read[i] = sub.get(k, "" if k[1] else base.key[k[0]] if k[0] < len(base.key) else "")
        if len(read) >= 3 and len(set(read.values())) >= 2: sub_rows.append(read)
    # accidentals: same flat syllable, different printed spelling, at places every covering witness reads the same flat text
    raw_at = {i: {} for i in col}
    for i, (_, _, same) in col.items():
        for i0, i1, j0 in same:
            for k in range(i0, i1): raw_at[i][k] = texts[i].raw[j0 + k - i0] if i != order[0] else base.raw[k]
    count = collections.Counter(k for v in raw_at.values() for k in v); acc_rows = []          # places read alike (flat) by three or more witnesses; the others are missing there
    for k in sorted(q for q, c in count.items() if c >= 3):
        r = {i: raw_at[i][k] for i in raw_at if k in raw_at[i]}
        if len(set(r.values())) >= 2: acc_rows.append(r)
    return sub_rows, acc_rows, list(col)


def bits(rows, who):
    """Informative sites: at least two readings each held by two or more witnesses. Missing = 0."""
    out = []
    for r in rows:
        c = collections.Counter(r.values())
        if sum(v >= 2 for v in c.values()) >= 2:
            ids = {x: 1 << k for k, x in enumerate(sorted(c))}; out.append([ids.get(r.get(i), 0) if i in r else 0 for i in who])
    return np.array(out, np.uint32).T if out else np.zeros((len(who), 0), np.uint32)


def distance(rows, who):
    d = np.zeros((len(who), len(who))); n = np.zeros_like(d)
    for r in rows:
        for a, b in itertools.combinations(range(len(who)), 2):
            if who[a] in r and who[b] in r: n[a, b] += 1; d[a, b] += r[who[a]] != r[who[b]]
    n = n + n.T; d = d + d.T; return np.where(n > 0, d / np.maximum(n, 1), np.nan), n


def best_tree(m, all_trees):
    lens = np.array([fitch(t, m).sum() for t in all_trees]); k = int(np.argmin(lens)); return k, int(lens[k]), int((lens == lens[k]).sum())


def family(ids, docs, raw, rng):
    texts = [Text(docs[i], raw[i]) for i in ids]; sub, acc, who = matrix(texts); m = bits(sub, who); n = len(who); T = trees(n) if n >= 3 else []
    k, length, ties = best_tree(m, T); real = splits(T[k], n); boot = collections.Counter(); cols = m.shape[1]
    tops = spread(lambda r: best_tree(m[:, np.random.default_rng(r).integers(cols, size=cols)], T)[0], [(r,) for r in range(BOOT)]) if cols else []
    for t in tops: boot.update(splits(T[t], n) & real)
    # one tree from the accidentals too, to compare with the printing houses
    ma = bits(acc, who); ka = best_tree(ma, T)[0] if ma.shape[1] else None; ds, ns = distance(sub, who); da, na = distance(acc, who)
    name = lambda j: dict(id=texts[j].d["id"][-5:], title=texts[j].d["title"], year=texts[j].d["year"], publisher=texts[j].d["publisher"], length=len(texts[j].key))
    return dict(witnesses=[name(j) for j in who], substantive=len(sub), accidental=len(acc), informative=int(cols), trees=len(T), length=length, ties=ties,
                splits={",".join(str(who.index(j) if False else j) for j in sorted(q)): boot[q] for q in real}, tree=T[k], accidental_tree=T[ka] if ka is not None else None,
                accidental_splits=[",".join(map(str, sorted(q))) for q in splits(T[ka], n)] if ka is not None else [], d_sub=np.round(ds, 4).tolist(), d_acc=np.round(da, 4).tolist(), shared_sites=ns.astype(int).tolist(),
                examples=[{str(i): v for i, v in r.items()} for r in sub[:: max(1, len(sub) // 25)][:25]])


def main():
    rng = np.random.default_rng(0); docs = {d["id"][-5:]: d for d in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}; fams = witnesses(); out = dict(families=[]); progress("4-stemma", "4. 교감과 계보 (실질 이문·표기 이문)", 0, len(fams))
    for k, ids in enumerate(fams):
        ids = sorted(ids, key=lambda i: -len(raw[i]))[:MAXW]; r = family(ids, docs, raw, rng); r["ids"] = ids; out["families"].append(r); json.dump(out, open(OUT / "stemma.json", "w"), ensure_ascii=False)
        print([w["title"] for w in r["witnesses"]], r["substantive"], r["accidental"], r["informative"], r["length"], r["ties"], r["splits"], r["accidental_splits"], flush=True); progress("4-stemma", "4. 교감과 계보 (실질 이문·표기 이문)", k + 1, len(fams))
    # do the accidentals follow the printing house, the substantives the text? pairs of witnesses within families, permutation of publishers within families
    pub = lambda w: re.sub(r"\W", "", w["publisher"].split(":")[0]); rows = []
    for f, r in enumerate(out["families"]):
        for a, b in itertools.combinations(range(len(r["witnesses"])), 2):
            wa, wb = r["witnesses"][a], r["witnesses"][b]; rows.append((f, pub(wa) == pub(wb) and pub(wa) != "", r["d_acc"][a][b], r["d_sub"][a][b], abs((wa["year"] or 0) - (wb["year"] or 0)) if wa["year"] and wb["year"] else None))
    def gap(rs, col): x = [q[col] for q in rs if q[1] and q[col] == q[col]]; y = [q[col] for q in rs if not q[1] and q[col] == q[col]]; return float(np.mean(x) - np.mean(y)) if x and y else None
    real = {c: gap(rows, i) for c, i in (("표기", 2), ("실질", 3))}; null = {c: [] for c in real}
    for _ in range(5000):
        sh = []
        for f in set(q[0] for q in rows):
            part = [q for q in rows if q[0] == f]; flags = rng.permutation([q[1] for q in part]).tolist(); sh += [(q[0], fl, *q[2:]) for q, fl in zip(part, flags)]
        for c, i in (("표기", 2), ("실질", 3)): v = gap(sh, i); null[c].append(v) if v is not None else None
    out["publisher_test"] = {c: dict(same_minus_other=round(real[c], 4) if real[c] is not None else None, p=round((1 + sum(v <= real[c] for v in null[c])) / (1 + len(null[c])), 4) if real[c] is not None and null[c] else None, pairs_same=sum(q[1] for q in rows), pairs=len(rows)) for c in real}
    json.dump(out, open(OUT / "stemma.json", "w"), ensure_ascii=False); progress("4-stemma", "4. 교감과 계보 (실질 이문·표기 이문)", len(fams), len(fams), "done"); print(out["publisher_test"])


if __name__ == "__main__": main()
