"""C5 of study ⑩ (EXPERIMENT_RUST_LANG.md): inputs and Python reference values for the compiled kernels.

1. gboot: rerun scripts/ch_people.main into a scratch folder (data/ch is not touched). Every gdiff call is recorded with
   its inputs and the PCG64 state of numpy's generator at the moment of the call (state, inc, has_uint32, uinteger),
   plus the unrounded Python values (diff, ci, p). The rerun must reproduce data/ch/people.json.
   Book values are per-book shares derived from model readings; leakage-group labels are replaced by their rank (0, 1, ...).
2. fitch: the informative-site matrix of the one stemma family with sites (scripts/br_stemma), Python best_tree and the
   300 bootstrap tops (np.random.default_rng(r), r = 0..299), checked against data/br/stemma.json.
3. flat: genre_reuse.flat over the corpus; only the SHA-256 of the output is kept (no text is written).
Writes data/rl/c5_ref.json (references), data/rl/c5_gboot_input.json, data/rl/c5_fitch_input.json. CPU only."""
import collections, hashlib, json, os, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
import ch_people as C

OUT = Path("data/rl"); OUT.mkdir(exist_ok=True)
SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "c5" / "ch"; SCR.mkdir(parents=True, exist_ok=True)
U64 = (1 << 64) - 1


def gboot():
    orig = json.load(open("data/ch/people.json")); C.OUT = SCR; calls = []
    def rec(va, ga, vb, gb):
        f = sys._getframe(1); st = C.rng.bit_generator.state
        u = sorted(set(ga) | set(gb)); rank = {g: i for i, g in enumerate(u)}
        s, inc = st["state"]["state"], st["state"]["inc"]
        r = dict(line=f.f_lineno, k=f.f_locals.get("k"), m=f.f_locals.get("m"), va=list(map(float, va)), ga=[rank[g] for g in ga],
                 vb=list(map(float, vb)), gb=[rank[g] for g in gb],
                 state=[str(s >> 64), str(s & U64), str(inc >> 64), str(inc & U64)], has_uint32=int(st["has_uint32"]), uinteger=int(st["uinteger"]))
        # the body of ch_people.gdiff, unrounded values kept (same rng, same order of draws)
        def prep(v, g):
            v, g = np.asarray(v, float), np.asarray(g); uu = sorted(set(g)); idx = [np.flatnonzero(g == x) for x in uu]
            return np.array([v[i].sum() for i in idx]), np.array([len(i) for i in idx])
        (sa, na), (sb, nb) = prep(va, ga), prep(vb, gb); d = []
        for _ in range(C.B):
            i, j = C.rng.integers(0, len(sa), len(sa)), C.rng.integers(0, len(sb), len(sb)); d.append(sb[j].sum() / nb[j].sum() - sa[i].sum() / na[i].sum())
        d = np.array(d); m = float(np.mean(vb) - np.mean(va)); p = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / C.B); ci = np.percentile(d, [2.5, 97.5])
        r["py"] = dict(diff=m, ci=[float(q) for q in ci], p=p, le0=int((d <= 0).sum()), ge0=int((d >= 0).sum()), d_sha256=hashlib.sha256(d.tobytes()).hexdigest())
        calls.append(r)
        return dict(diff=round(m, 3), ci=[round(float(q), 3) for q in ci], p=round(p, 4))
    C.gdiff = rec
    out = sys.stdout; sys.stdout = open(os.devnull, "w")
    try: C.main()
    finally: sys.stdout = out
    new = json.load(open(SCR / "people.json"))
    repro = {k: new[k] == orig[k] for k in orig if k != "extra"}
    lines = sorted({c["line"] for c in calls}); names = dict(zip(lines, ["series", "trend", "rise_by_marriage"]))
    tests = []
    for i, c in enumerate(calls):
        tab = names[c["line"]]
        if tab == "series": o = orig["series"].get(c["k"], {}).get(c["m"]); fam = f"series:{c['m']}"
        elif tab == "trend": o = orig["new_1913_vs_1920"].get(c["k"], {}).get(c["m"]); fam = f"trend:{c['m']}"
        else: o = {x: orig["rise_by_marriage"][x] for x in ("diff", "ci", "p")}; fam = "rise_by_marriage"; c["k"] = "rise_by_marriage"; c["m"] = None
        tests.append(dict(id=f"{tab}|{c['k']}|{c['m']}", table=tab, key=c["k"], model=c["m"], family=fam, in_table=o is not None, call=i,
                          orig={x: o[x] for x in ("diff", "ci", "p", "p_holm") if x in o} if o else None, **{x: c[x] for x in ("va", "ga", "vb", "gb", "state", "has_uint32", "uinteger", "py")}))
    both = {f"{t}|{k}": v["both"] for t, tt in (("series", "series"), ("trend", "new_1913_vs_1920")) for k, v in orig[tt].items()}
    return tests, dict(rerun_reproduces_people_json=repro, calls=len(calls), in_table=sum(t["in_table"] for t in tests), both=both)


def fitch():
    import br_stemma as S
    from dh_data import documents
    from genre_catalog import load
    docs = {x["id"][-5:]: x for x in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}; fam = None
    for ids in S.witnesses():
        ids = sorted(ids, key=lambda i: -len(raw[i]))[:S.MAXW]; texts = [S.Text(docs[i], raw[i]) for i in ids]; sub, acc, who = S.matrix(texts); m = S.bits(sub, who)
        if m.shape[1]: fam = (ids, m, who)
    ids, m, who = fam; n, cols = m.shape; T = S.trees(n)
    t0 = time.perf_counter(); k, length, ties = S.best_tree(m, T)
    tops = [S.best_tree(m[:, np.random.default_rng(r).integers(cols, size=cols)], T)[0] for r in range(S.BOOT)]; secs = time.perf_counter() - t0
    real = S.splits(T[k], n); boot = collections.Counter()
    for t in tops: boot.update(S.splits(T[t], n) & real)
    sup = {",".join(map(str, sorted(q))): boot[q] for q in real}
    st = json.load(open("data/br/stemma.json")); rec = next(f for f in st["families"] if f["ids"] == ids)
    agree = dict(length=rec["length"] == length, ties=rec["ties"] == ties, tree=rec["tree"] == [list(e) for e in T[k]], splits=rec["splits"] == sup)
    inp = dict(n=n, sites=cols, boot=S.BOOT, m=m.astype(int).tolist(), note="informative-site bit masks (reading ids per witness), 0 = missing; no text")
    return inp, dict(best=k, length=length, ties=ties, tops_sha256=hashlib.sha256(np.array(tops, np.int64).tobytes()).hexdigest(), tops=tops, splits=sup,
                     stemma_json_agrees=agree, python_seconds=round(secs, 2), trees=len(T))


def flat():
    import re
    import openai_study as s
    from genre_catalog import load
    from genre_reuse import flat as F
    h_flat = hashlib.sha256(); h_place = hashlib.sha256(); n = chars = 0; t0 = time.perf_counter(); h_in = hashlib.sha256()
    texts = [s.readable(re.sub(r"^\s*\d{8}\s*$", "", r["text"], flags=re.M)) for r in load()]
    for t in texts:
        h_in.update(t.encode("utf-8")); h_in.update(b"\x00")
        a, w = F(t, places=True, ready=True)
        h_flat.update(np.array([ord(c) - 0xAC00 for c in a], np.uint16).tobytes()); h_place.update(np.array(w, np.uint32).tobytes()); n += len(a); chars += len(t)
    return dict(books=len(texts), chars=chars, syllables=n, input_sha256=h_in.hexdigest(), flat_u16_sha256=h_flat.hexdigest(), places_u32_sha256=h_place.hexdigest(),
                python_seconds=round(time.perf_counter() - t0, 2)), texts


def main():
    t0 = time.perf_counter(); tests, info = gboot(); print("gboot", info["rerun_reproduces_people_json"], info["calls"], info["in_table"])
    json.dump(dict(B=C.B, tests=tests), open(OUT / "c5_gboot_input.json", "w"), ensure_ascii=False)
    fin, fref = fitch(); print("fitch", fref["length"], fref["ties"], fref["splits"], fref["stemma_json_agrees"])
    json.dump(fin, open(OUT / "c5_fitch_input.json", "w"))
    flref, texts = flat(); print("flat", flref)
    # texts for the kernel run go to the scratch folder only (never data/rl)
    with open(SCR.parent / "flat_texts.txt", "wb") as f:
        for t in texts: f.write(t.encode("utf-8") + b"\x00")
    json.dump(dict(gboot=info, fitch=fref, flat=flref, numpy=np.__version__, seconds=round(time.perf_counter() - t0, 1)), open(OUT / "c5_ref.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
