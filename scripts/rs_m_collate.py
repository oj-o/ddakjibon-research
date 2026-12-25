"""R4-a of the Rust study (EXPERIMENT_RUST.md): collation of the close-variant families by affine-gap alignment, and maximum
parsimony with bootstrap, in Rust (rust_study_methods: align, mp). CPU only, 8 threads. Writes data/rs/methods_collate.json.

br_stemma.py found no informative site for the 삼국지 and 초한 families. Two things could cause that, and they are tested apart:
- the aligner: difflib.SequenceMatcher inside the seed blocks (A) vs Gotoh global alignment with affine gaps in a band around
  unique 8-syllable anchors (G);
- the frame: every witness collated against the single longest witness (1) vs a chain of bases (M): the longest witness first,
  then the next longest for the parts of the texts not yet collated, and so on (each passage of each witness enters one base).
So four matrices per family: A1 (= br_stemma), G1, AM, GM. Sites, informative sites and trees use br_stemma's own rules.
Scores fixed before the run: match +2, mismatch -1, gap open 3 + 1 per syllable; band half-width 256 (checked against 1024).
A second scoring (match +1, mismatch -1, open 2, extend 1) is run as a sensitivity check."""
import collections, difflib, json, os, subprocess, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
import br_stemma as S
from br_reuse import codes, detect
from dh_data import documents
from genre_catalog import load

OUT = Path("data/rs"); SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "collate"; SCR.mkdir(parents=True, exist_ok=True)
REL = Path("rust_study_methods/target/release"); ENV = dict(os.environ, RAYON_NUM_THREADS="8")
SC = dict(mat=2, mis=-1, open=3, ext=1); SC2 = dict(mat=1, mis=-1, open=2, ext=1); W = 256


def rust_align(jobs, sc=SC, w=W, full=False, tag="a"):
    f, g = SCR / f"align_in_{tag}.json", SCR / f"align_out_{tag}.json"
    json.dump(dict(**sc, w=w, k=8, full=full, jobs=[dict(a=a, b=b) for a, b in jobs]), open(f, "w"))
    subprocess.run([str(REL / "align"), str(f), str(g)], check=True, env=ENV)
    r = json.load(open(g)); return r["jobs"], r["seconds"]


def from_columns(cols, a0, b0, other_key):
    """Columns of one block -> br_stemma.collate's (sub, same) in base coordinates."""
    sub, same, ins, run = {}, [], [], None
    for i, j in zip(cols["i"], cols["j"]):
        if i < 0: ins.append(other_key[b0 + j]); run = None; continue
        if ins: sub[a0 + i, 1] = "".join(ins); ins = []
        if j < 0: sub[a0 + i, 0] = ""; run = None
        elif other_key[b0 + j] == BASEKEY[0][a0 + i]:
            if run and run[1] == a0 + i and run[2] + (run[1] - run[0]) == b0 + j: run[1] += 1
            else: run = [a0 + i, a0 + i + 1, b0 + j]; same.append(run)
        else: sub[a0 + i, 0] = other_key[b0 + j]; run = None
    return sub, [tuple(r) for r in same], ins


BASEKEY = [None]; BANDCHECK = []


def collate(base, other, blocks, aligner, aligned=None):
    """As br_stemma.collate, for the given blocks; aligner 'A' (difflib, the original) or 'G' (Rust columns in `aligned`)."""
    sub, cov, same = {}, np.zeros(len(base.key), bool), []
    for n, (a0, a1, b0, b1, _) in enumerate(blocks):
        cov[a0:a1] = True
        if aligner == "A":
            m = difflib.SequenceMatcher(None, base.key[a0:a1], other.key[b0:b1], autojunk=False)
            for op, i0, i1, j0, j1 in m.get_opcodes():
                i0, i1, j0, j1 = i0 + a0, i1 + a0, j0 + b0, j1 + b0
                if op == "equal": same.append((i0, i1, j0))
                elif op == "insert": sub[i0, 1] = other.key[j0:j1]
                else:
                    for k, i in enumerate(range(i0, i1)): sub[i, 0] = other.key[j0 + k] if op == "replace" and j0 + k < j1 else ""
                    if op == "replace" and j1 - j0 > i1 - i0: sub[i1, 1] = other.key[j0 + (i1 - i0):j1]
        else:
            BASEKEY[0] = base.key; s, sm, tail = from_columns(aligned[n], a0, b0, other.key)
            if tail: s[a1, 1] = "".join(tail)
            sub.update(s); same += sm
    return sub, cov, same


def sites(base, col):
    """br_stemma.matrix's substantive rows for one base: places covered by >= 3 witnesses (base included) with >= 2 readings."""
    keys = sorted({k for v in col.values() for k in v[0]}); rows = []
    for k in keys:
        read = {}
        for i, (sub, cov, _) in col.items():
            if not cov[min(k[0], len(cov) - 1)]: continue
            read[i] = sub.get(k, "" if k[1] else base.key[k[0]] if k[0] < len(base.key) else "")
        if len(read) >= 3 and len(set(read.values())) >= 2: rows.append(read)
    return rows


def family_matrix(texts, frame, aligner, sc=SC, timing=None):
    """frame '1': the longest witness is the only base (br_stemma). 'M': chain of bases. Returns rows, who, and stats."""
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i].key)); who = order
    used = {i: np.zeros(len(texts[i].key), bool) for i in order}; rows, per_base, tags = [], [], []
    bases = order[:1] if frame == "1" else order
    blk = {}
    for b in bases:
        for o in order:
            if o != b and (b, o) not in blk: blk[b, o] = detect(codes(texts[b].key), codes(texts[o].key))
    for b in bases:
        keep = {}
        for o in order:
            if o == b: continue
            ks = [x for x in blk[b, o] if frame == "1" or (used[b][x[0]:x[1]].mean() < .5 and used[o][x[2]:x[3]].mean() < .5)]
            if ks: keep[o] = ks
        if not keep: continue
        aligned = {}
        if aligner == "G":
            jobs = [(list(map(ord, texts[b].key[a0:a1])), list(map(ord, texts[o].key[b0:b1]))) for o, ks in keep.items() for a0, a1, b0, b1, _ in ks]
            t0 = time.perf_counter(); res, secs = rust_align(jobs, sc); it = iter(res)
            if sc is SC and frame == "M": BANDCHECK.extend((j, r["score"]) for j, r in zip(jobs, res))
            if timing is not None: timing.append(dict(blocks=len(jobs), cells_band=sum(len(a) * (2 * W + 1) for a, _ in jobs), seconds_rust=secs, wall=time.perf_counter() - t0))
            for o, ks in keep.items(): aligned[o] = [next(it) for _ in ks]
        col = {b: ({}, ~used[b] if frame == "M" else np.ones(len(texts[b].key), bool), [])}
        for o, ks in keep.items(): col[o] = collate(texts[b], texts[o], ks, aligner, aligned.get(o))
        r = sites(texts[b], col); rows += r; tags += [b] * len(r); per_base.append(dict(base=b, witnesses=len(col), rows=len(r)))
        if frame == "M":
            for o, ks in keep.items():
                for a0, a1, b0, b1, _ in ks: used[b][a0:a1] = True; used[o][b0:b1] = True
    m = S.bits(rows, who)
    cover = collections.Counter(len(r) for r in rows)
    return rows, who, m, dict(sites=len(rows), informative=int(m.shape[1]), coverage=dict(sorted(cover.items())), per_base=per_base, _tags=tags, _rows=rows)


def by_base(rows, who, tags, texts, tag):
    """The sites of each base alone, with only the witnesses that read there: trees whose leaves all share text."""
    out = []
    for b in sorted(set(tags), key=tags.index):
        rs = [r for r, t in zip(rows, tags) if t == b]; w = [i for i in who if sum(i in r for r in rs) >= 50]
        m = S.bits([{i: v for i, v in r.items() if i in w} for r in rs], w); e = dict(base=texts[b].d["id"][-5:], witnesses=[texts[i].d["id"][-5:] for i in w], sites=len(rs), informative=int(m.shape[1]))
        if m.shape[1] and len(w) >= 4:
            r = rust_mp(m, tag=tag + "b"); e.update({k: r.get(k) for k in ("length", "ties", "splits", "strict_consensus", "boot_strict_freq")})
            e["named_strict"] = [([e["witnesses"][int(x)] for x in s.split(",")], c) for s, c in (r.get("strict_consensus") or [])]
        out.append(e)
    return out


def rust_mp(m, boot=300, seed=1, mode="auto", check=None, tag="m"):
    f, g = SCR / f"mp_in_{tag}.json", SCR / f"mp_out_{tag}.json"
    json.dump(dict(m=m.tolist(), boot=boot, seed=seed, mode=mode, max_exh=9, **({"check_trees": check} if check else {})), open(f, "w"))
    t0 = time.perf_counter(); subprocess.run([str(REL / "mp"), str(f), str(g)], check=True, env=ENV); r = json.load(open(g)); r["wall"] = time.perf_counter() - t0; return r


def rf(a, b):
    a, b = set(a), set(b); return len(a ^ b)


def py_gotoh(a, b, sc):
    """Plain Python Gotoh score (full table), for the equality check on small inputs."""
    NEG = -10 ** 9; go, ge = sc["open"], sc["ext"]; n, m = len(a), len(b)
    M = [NEG] * (m + 1); X = [NEG] * (m + 1); Y = [NEG] * (m + 1); M[0] = 0
    for j in range(1, m + 1): Y[j] = -go - ge * j
    for i in range(1, n + 1):
        cM, cX, cY = [NEG] * (m + 1), [NEG] * (m + 1), [NEG] * (m + 1); cX[0] = -go - ge * i
        for j in range(1, m + 1):
            cM[j] = max(M[j - 1], X[j - 1], Y[j - 1]) + (sc["mat"] if a[i - 1] == b[j - 1] else sc["mis"])
            cX[j] = max(M[j] - go - ge, X[j] - ge, Y[j] - go - ge); cY[j] = max(cM[j - 1] - go - ge, cX[j - 1] - go - ge, cY[j - 1] - ge)
        M, X, Y = cM, cX, cY
    return max(M[m], X[m], Y[m])


def col_score(c, a, b, sc):
    s, st = 0, None
    for i, j in zip(c["i"], c["j"]):
        if i >= 0 and j >= 0: s += sc["mat"] if a[i] == b[j] else sc["mis"]; st = None
        else:
            g = "x" if j < 0 else "y"; s -= sc["ext"] + (sc["open"] if st != g else 0); st = g
    return s


def main():
    t_all = time.perf_counter()
    docs = {d["id"][-5:]: d for d in documents(False)}; raw = {r["id"][-5:]: r["text"] for r in load()}
    fams = S.witnesses(); orig = json.load(open("data/br/stemma.json"))["families"]
    out = dict(scores=SC, scores_alt=SC2, band=W, families=[], checks={})
    # ---- checks of the aligner on small inputs
    rng = np.random.default_rng(0); jobs = []
    for _ in range(40):
        n = int(rng.integers(20, 160)); a = rng.integers(0, 6, n).tolist(); b = [x for x in a if rng.random() > .1]
        b = [int(rng.integers(0, 6)) if rng.random() < .15 else x for x in b]
        if rng.random() < .5: k = int(rng.integers(0, len(b))); b = b[:k] + rng.integers(0, 6, int(rng.integers(1, 40))).tolist() + b[k:]
        jobs.append((a, b))
    res, _ = rust_align(jobs, full=True, w=W, tag="chk")
    out["checks"]["small_random"] = dict(pairs=len(jobs), band_equals_full=sum(r["score"] == r["full"] for r in res), rust_full_equals_python=sum(r["full"] == py_gotoh(a, b, SC) for r, (a, b) in zip(res, jobs)),
                                         columns_rescore_equal=sum(col_score(r, a, b, SC) == r["score"] for r, (a, b) in zip(res, jobs)))
    print(out["checks"], flush=True)
    for fi, ids in enumerate(fams):
        ids = sorted(ids, key=lambda i: -len(raw[i]))[:S.MAXW]; texts = [S.Text(docs[i], raw[i]) for i in ids]
        o = next(f for f in orig if f["ids"] == ids); title = o["witnesses"][0]["title"]
        fam = dict(ids=ids, witnesses=[dict(id=t.d["id"][-5:], title=t.d["title"], year=t.d["year"], length=len(t.key)) for t in [texts[j] for j in sorted(range(len(texts)), key=lambda i: -len(texts[i].key))]],
                   original=dict(substantive=o["substantive"], informative=o["informative"], splits=o["splits"]), runs={})
        for frame in ("1", "M"):
            for al in ("A", "G"):
                t0 = time.perf_counter(); timing = []
                rows, who, m, st = family_matrix(texts, frame, al, timing=timing); st["seconds"] = round(time.perf_counter() - t0, 2); st["align_timing"] = timing
                if m.shape[1] and len(who) >= 4:
                    r = rust_mp(m, tag=f"{fi}{frame}{al}"); st["mp"] = {k: r.get(k) for k in ("length", "ties", "splits", "boot_split_freq", "strict_consensus", "boot_strict_freq", "seconds", "method", "patterns", "tree")}
                    if frame == "M" and fi in (0, 1): st["mp_bnb_check"] = {k: rust_mp(m, boot=20, mode="bnb", tag="bnbchk").get(k) for k in ("length", "tree", "visited", "seconds")}
                    if fi == 1 and frame == "1" and al == "A": fam["_m_A1"] = m
                st["by_base"] = by_base(rows, who, st.pop("_tags"), texts, f"{fi}{frame}{al}"); st.pop("_rows")
                fam["runs"][frame + al] = st; print(title, frame + al, {k: st[k] for k in ("sites", "informative", "coverage", "seconds")}, st.get("mp", {}).get("splits"), flush=True)
        # alternative scores for the alignment runs
        for frame in ("1", "M"):
            rows, who, m, st = family_matrix(texts, frame, "G", sc=SC2)
            if m.shape[1] and len(who) >= 4: r = rust_mp(m, tag=f"{fi}{frame}alt"); st["mp"] = {k: r[k] for k in ("length", "ties", "splits", "seconds")}
            st.pop("per_base"); st.pop("_tags"); st.pop("_rows"); fam["runs"][frame + "G_alt"] = st; print(title, frame + "G_alt", st["sites"], st["informative"], st.get("mp", {}).get("splits"), flush=True)
        out["families"].append(fam)
    # ---- Python vs Rust parsimony on the same matrix (춘향, A1 = br_stemma's matrix)
    f = out["families"][1]; m = f.pop("_m_A1"); T = S.trees(m.shape[0])
    t0 = time.perf_counter(); k, length, ties = S.best_tree(m, T); tp = time.perf_counter() - t0
    r = rust_mp(m, boot=300, tag="chk")
    out["checks"]["parsimony_chunhyang"] = dict(python_tree_index=k, python_length=length, python_ties=ties, rust_tree_index=r["tree_index"], rust_length=r["length"], rust_ties=r["ties"],
                                                python_one_search_seconds=round(tp, 1), python_301_searches_seconds_extrapolated=round(tp * 301, 0), rust_301_searches_seconds=round(r["seconds"], 2),
                                                python_splits=sorted(f["original"]["splits"]), rust_splits=r["splits"])
    for fam in out["families"]:
        fam.pop("_m_A1", None)
    # band check on the real blocks: half-width 256 against 1024
    res, secs = rust_align([j for j, _ in BANDCHECK], w=1024, tag="band")
    out["checks"]["band_256_vs_1024"] = dict(blocks=len(BANDCHECK), equal_score=sum(r["score"] == s for r, (_, s) in zip(res, BANDCHECK)), syllables=sum(len(j[0]) for j, _ in BANDCHECK), seconds_1024=round(secs, 2))
    out["seconds"] = round(time.perf_counter() - t_all, 1)
    json.dump(out, open(OUT / "methods_collate.json", "w"), ensure_ascii=False, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else int(x))
    print(out["checks"])


if __name__ == "__main__":
    main()
