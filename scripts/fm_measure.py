"""Field methods, part 2 (writes D and E into data/fm/methods.json). CPU only.
  D. Generalizability theory (evaluation study): variance components of the in-category genre gain
     for the design (book:category) x seed, the G coefficient for ranking categories, and a D-study over seeds and books.
     Books differ in number per category; the harmonic mean is used (an approximation, stated in the result).
  E. Content analysis (narrative study): Krippendorff's alpha (nominal; interval for the 1-5 narrator scale) between the two
     open models for every tell item, with a bootstrap interval over books."""
import collections, json, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
from dh_data import documents
OUT = Path("data/fm"); rng = np.random.default_rng(5)


def part_d():
    docs = {d["id"]: d for d in documents()}; R = [json.loads(l) for l in open("data/nv/models.jsonl", encoding="utf-8")]
    arms = {tuple(r["key"]): r for r in R if r["key"][0] == "type"}; g = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (f, n, arm, fold, seed), r in arms.items():
        if arm != "own" or (f, n, "control", fold, seed) not in arms: continue
        c = arms[(f, n, "control", fold, seed)]["books"]
        for i, own in r["books"].items():
            if i in c and i in docs and docs[i]["type"] == n: g[n][i][seed] = float(c[i]) - float(own)
    seeds = sorted({s for n in g for i in g[n] for s in g[n][i]}); cats = sorted(g)
    rows = [(n, i, np.array([g[n][i][s] for s in seeds])) for n in cats for i in g[n] if len(g[n][i]) == len(seeds)]
    ns = len(seeds); nb = {n: sum(1 for r in rows if r[0] == n) for n in cats}; nh = len(cats) / sum(1 / nb[n] for n in cats)
    grand = np.mean([r[2].mean() for r in rows])
    cm = {n: np.mean([r[2] for r in rows if r[0] == n]) for n in cats}; sm = np.array([np.mean([r[2][k] for r in rows]) for k in range(ns)])
    csm = {n: np.mean([r[2] for r in rows if r[0] == n], 0) for n in cats}
    N = len(rows)
    ss_c = sum(nb[n] * ns * (cm[n] - grand) ** 2 for n in cats); df_c = len(cats) - 1
    ss_b = sum(ns * (r[2].mean() - cm[r[0]]) ** 2 for r in rows); df_b = N - len(cats)
    ss_s = N * ((sm - grand) ** 2).sum(); df_s = ns - 1
    ss_cs = sum(nb[n] * ((csm[n] - cm[n] - sm + grand) ** 2).sum() for n in cats); df_cs = df_c * df_s
    ss_e = sum(((r[2] - r[2].mean() - csm[r[0]] + cm[r[0]]) ** 2).sum() for r in rows); df_e = (N - len(cats)) * (ns - 1)
    ms = dict(c=ss_c / df_c, b=ss_b / df_b, s=ss_s / df_s, cs=ss_cs / df_cs, e=ss_e / df_e)
    v = dict(e=ms["e"], cs=max(0, (ms["cs"] - ms["e"]) / nh), b=max(0, (ms["b"] - ms["e"]) / ns), s=max(0, (ms["s"] - ms["cs"]) / (nh * len(cats))))
    v["c"] = max(0, (ms["c"] - ms["b"] - ms["cs"] + ms["e"]) / (nh * ns))
    def G(n_b, n_s): return v["c"] / (v["c"] + v["cs"] / n_s + v["b"] / n_b + v["e"] / (n_b * n_s))
    total = sum(v.values())
    d = {f"seeds {s}, books {b}": round(G(b, s), 3) for s in (1, 3, 5, 10) for b in (5, 10, 20, round(nh))}
    need = {s: next((b for b in range(1, 500) if G(b, s) >= .8), None) for s in (1, 3, 5, 10)}
    return dict(categories=len(cats), books=N, seeds=ns, books_harmonic=round(nh, 1),
                components={k: round(float(x), 5) for k, x in v.items()}, share={k: round(float(x / total), 3) for k, x in v.items()},
                labels=dict(c="유형(재려는 차이)", b="유형 안의 책", s="시드", cs="유형×시드", e="책×시드, 나머지"),
                G_now=round(G(nh, ns), 3), d_study=d, books_for_G80=need)


def alpha(pairs, interval=False):
    vals = [x for p in pairs for x in p]; cats = sorted(set(vals), key=str)
    if interval:
        a = np.array(pairs, float); do = np.mean((a[:, 0] - a[:, 1]) ** 2); allv = a.ravel(); de = np.mean((allv[:, None] - allv[None]) ** 2) * len(allv) / (len(allv) - 1)
        return 1 - do / de
    n = 2 * len(pairs); cnt = collections.Counter(vals); do = sum(a != b for a, b in pairs) * 2 / n
    de = (n * n - sum(c * c for c in cnt.values())) / (n * (n - 1)); return 1 - do / de


def part_e():
    out = collections.defaultdict(dict)
    for r in map(json.loads, open("data/nv/read.jsonl", encoding="utf-8")):
        if r["status"] == "ok" and r["module"] == "tell": out[r["doc"]][r["model"]] = r["output"]
    both = [v for v in out.values() if len(v) == 2]; res = {}
    for item in ("opening", "order", "start", "end", "rise", "closer", "value", "narrator"):
        pairs = [(str(v["qwen"].get(item)), str(v["gemma"].get(item))) if item != "narrator" else (v["qwen"].get(item), v["gemma"].get(item)) for v in both]
        if item == "narrator": pairs = [p for p in pairs if all(isinstance(x, (int, float)) for x in p)]
        a = alpha(pairs, item == "narrator"); boot = [alpha([pairs[k] for k in rng.integers(0, len(pairs), len(pairs))], item == "narrator") for _ in range(1000)]
        res[item] = dict(books=len(pairs), alpha=round(float(a), 3), ci=[round(float(q), 3) for q in np.percentile(boot, [2.5, 97.5])], raw_agreement=round(float(np.mean([a == b for a, b in pairs])), 3))
        print(item, res[item], flush=True)
    return res


if __name__ == "__main__":
    out = json.load(open(OUT / "methods.json")); out["D"] = part_d(); print(json.dumps(out["D"], ensure_ascii=False)[:1500]); out["E"] = part_e()
    json.dump(out, open(OUT / "methods.json", "w"), ensure_ascii=False, indent=1)
