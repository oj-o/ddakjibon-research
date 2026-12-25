"""R4-e of the Rust study (EXPERIMENT_RUST.md): branch-and-bound maximum parsimony for more than 8 witnesses.
1. check: on simulated matrices of 6-9 witnesses, branch and bound (Rust) must give the same length and the same first tree as the
   exhaustive search (Rust, whose tree order and lengths equal br_stemma.trees / best_tree, see methods_collate.json).
2. time: simulated matrices of 10-14 witnesses (300 sites, a random tree, 4 readings, change 0.12 per branch, 20% missing).
3. the real 삼국지 work group of 14 books (data/br/reuse.json b5): chain-of-bases collation as rs_m_collate (aligner G), the sites of
   each base with the witnesses that read there; branch and bound where a base has 9 or more witnesses with informative sites.
Writes data/rs/methods_bnb.json. CPU only, 8 threads."""
import json, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
import rs_m_collate as R
import br_stemma as S


def simulate(n, sites, rng, change=.12, missing=.2):
    """Random tree by stepwise addition at random edges; readings evolve from the root (inner node n)."""
    t = [(0, n), (1, n), (2, n)]
    for leaf in range(3, n):
        k = int(rng.integers(len(t))); a, b = t[k]; inner = n + leaf - 2; t = t[:k] + t[k + 1:] + [(a, inner), (inner, b), (leaf, inner)]
    adj = {}
    for a, b in t: adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    state = np.zeros((2 * n - 2, sites), int); seen = {n}; stack = [n]
    while stack:
        v = stack.pop()
        for c in adj[v]:
            if c in seen: continue
            seen.add(c); ch = rng.random(sites) < change; state[c] = np.where(ch, rng.integers(0, 4, sites), state[v]); stack.append(c)
    m = (1 << state[:n]).astype(np.uint32); m[rng.random((n, sites)) < missing] = 0
    keep = [j for j in range(sites) if sum(np.sum(m[:, j] == v) >= 2 for v in (1, 2, 4, 8)) >= 2]
    return m[:, keep], S.splits(t, n)


def main():
    rng = np.random.default_rng(7); out = dict(check=[], timing=[])
    for n in (6, 7, 8, 9):
        for rep in range(3):
            m, _ = simulate(n, 200, rng); e = R.rust_mp(m, boot=0, mode="exh", tag="e"); b = R.rust_mp(m, boot=0, mode="bnb", tag="b")
            out["check"].append(dict(n=n, sites=int(m.shape[1]), exh_length=e["length"], bnb_length=b["length"], same_tree=e["tree"] == b["tree"], exh_seconds=round(e["seconds"], 3), bnb_seconds=round(b["seconds"], 4), ties=e["ties"]))
            print(out["check"][-1], flush=True)
    for n in (10, 11, 12, 13, 14):
        m, truth = simulate(n, 300, rng); b = R.rust_mp(m, boot=0, mode="bnb", tag="b")
        found = set(frozenset(int(x) for x in s.split(",")) for s, _ in b["splits"])
        out["timing"].append(dict(n=n, sites=int(m.shape[1]), length=b["length"], greedy=b.get("greedy_length"), visited=b.get("visited"), seconds=round(b["seconds"], 2), rf_to_true=len(found ^ set(truth))))
        print(out["timing"][-1], flush=True)
        if b["seconds"] > 600: break
    # bootstrap cost at 12 witnesses
    m, truth = simulate(12, 300, rng); b = R.rust_mp(m, boot=100, mode="bnb", tag="b"); out["boot12"] = dict(boot=100, seconds=round(b["seconds"], 1), boot_seconds=round(b.get("boot_seconds", 0), 1), splits=b["splits"])
    print(out["boot12"], flush=True)
    # ---- the real 14-book 삼국지 work group
    docs = {d["id"][-5:]: d for d in R.documents(False)}; raw = {r["id"][-5:]: r["text"] for r in R.load()}
    ids = [b["id"] for b in json.load(open("data/br/reuse.json"))["b5"]["삼국지 계열"]["books"]]; texts = [S.Text(docs[i], raw[i]) for i in ids]
    t0 = time.perf_counter(); rows, who, m, st = R.family_matrix(texts, "M", "G"); tags = st.pop("_tags"); st.pop("_rows")
    st["by_base"] = R.by_base(rows, who, tags, texts, "sg14"); st["seconds"] = round(time.perf_counter() - t0, 1)
    st["witnesses"] = [dict(id=t.d["id"][-5:], title=t.d["title"], length=len(t.key)) for t in texts]
    # every witness's number of readings at informative sites (whole matrix)
    st["reads_at_informative"] = {texts[w].d["id"][-5:]: int((m[k] > 0).sum()) for k, w in enumerate(who)}
    big = [e for e in st["by_base"] if len(e["witnesses"]) >= 9 and e["informative"]]
    st["bnb_possible"] = bool(big); out["sanguo14"] = st
    print({k: v for k, v in st.items() if k != "per_base"}, flush=True)
    json.dump(out, open("data/rs/methods_bnb.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else int(x))


if __name__ == "__main__":
    main()
