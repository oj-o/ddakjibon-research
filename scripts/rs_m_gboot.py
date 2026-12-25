"""R4-b of the Rust study (EXPERIMENT_RUST.md): the group-bootstrap tests of the characters study (scripts/ch_people.py) with
B=100,000 in Rust, checked against Python. CPU only. Writes data/rs/methods_gboot.json.

Steps
1. export: rerun ch_people.main into a scratch folder (its own seed 3; data/ch is not touched), first unchanged (to check that the
   rerun reproduces data/ch/people.json), then with gdiff replaced by a recorder that keeps the inputs of every test.
   The two extra tests in people.json["extra"] (female protagonist by series, police/court closer by protagonist sex among 신)
   were added by hand; they are rebuilt here and must give the same differences.
2. check: small inputs with the same precomputed resample indices in Python and Rust (must agree to 1e-12), and Holm on the
   same p values (must agree exactly).
3. run: Rust B=100,000 (5 seeds) and B=10,000,000 (tail counts only), Python B=100,000 (original loop, timed on a subset, and a
   numpy-vectorised version on all tests).
4. decisions: "both models significant" (Holm p <= .05 in both, same sign) at B=2,000 (original) and at B=100,000."""
import collections, json, os, subprocess, sys, time, types
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
import ch_people as C

OUT = Path("data/rs"); SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "gboot"; SCR.mkdir(parents=True, exist_ok=True)
BIN = Path("rust_study_methods/target/release/gboot")
MODELS = ["gemma", "qwen"]


def rerun(record):
    """ch_people.main into SCR; with record=True every gdiff call is recorded and gets an id."""
    import importlib; importlib.reload(C); C.OUT = SCR; calls = []
    if record:
        def rec(va, ga, vb, gb):
            calls.append((list(map(float, va)), list(ga), list(map(float, vb)), list(gb)))
            return dict(diff=round(float(np.mean(vb) - np.mean(va)), 3), ci=None, p=0.5, _id=len(calls) - 1)
        C.gdiff = rec
    out = sys.stdout; sys.stdout = open(os.devnull, "w")
    try: C.main()
    finally: sys.stdout = out
    return json.load(open(SCR / "people.json")), calls


def prep(v, g):
    v, g = np.asarray(v, float), np.asarray(g); u = sorted(set(g)); idx = [np.flatnonzero(g == x) for x in u]
    return [float(v[i].sum()) for i in idx], [float(len(i)) for i in idx]


def extras():
    """The two hand-added tests of people.json["extra"], rebuilt from ch_people's own rules."""
    docs = {d["id"]: d for d in C.documents()}; P = collections.defaultdict(dict)
    for r in map(json.loads, open("data/dh/people.jsonl", encoding="utf-8")):
        if r.get("output") and r["doc"] in docs: P[r["doc"]][r["model"]] = r["output"]
    books = [d for d in P if all(m in P[d] for m in MODELS)]
    R = collections.defaultdict(dict)
    for r in map(json.loads, open("data/nv/read.jsonl", encoding="utf-8")):
        if r["status"] == "ok" and r["module"] == "tell": R[r["doc"]][r["model"]] = r["output"]
    def sex(d):
        s = set()
        for m in MODELS:
            c = [p for p in P[d][m].get("people", []) if p["side"] == "중심인물"] or P[d][m].get("people", [])[:1]
            s.add(c[0]["sex"] if c else None)
        return s.pop() if len(s) == 1 else None
    fem = {"고대": ([], []), "신": ([], [])}; pol = {"남": ([], []), "여": ([], [])}
    for d in books:
        sx = sex(d)
        if sx not in ("남", "여") or len(R.get(d, {})) < 2: continue
        s = docs[d]["series"]
        if s in fem: fem[s][0].append(float(sx == "여")); fem[s][1].append(docs[d]["group"])
        a = {R[d][m].get("closer") for m in MODELS}
        if s == "신" and len(a) == 1 and None not in a: pol[sx][0].append(float(a.pop() == "경찰·근대 재판")); pol[sx][1].append(docs[d]["group"])
    return {"female_protagonist": (fem["고대"], fem["신"]), "new_police_closer": (pol["남"], pol["여"])}


def export():
    orig = json.load(open("data/ch/people.json"))
    same, _ = rerun(False)
    keys = [k for k in orig if k != "extra"]
    repro = {k: same[k] == orig[k] for k in keys}
    rec, calls = rerun(True)
    tests = []
    for tab, fam in (("series", "series"), ("new_1913_vs_1920", "trend")):
        for k, v in rec[tab].items():
            for m in MODELS:
                va, ga, vb, gb = calls[v[m]["_id"]]
                tests.append(dict(id=f"{fam}|{k}|{m}", family=f"{fam}:{m}", key=k, model=m, orig=orig[tab][k][m], orig_both=orig[tab][k]["both"], va=va, ga=ga, vb=vb, gb=gb))
    va, ga, vb, gb = calls[rec["rise_by_marriage"]["_id"]]
    tests.append(dict(id="extra|rise_by_marriage", family="extra|rise_by_marriage", key="rise_by_marriage", model=None, orig={k: orig["rise_by_marriage"][k] for k in ("diff", "ci", "p")}, va=va, ga=ga, vb=vb, gb=gb))
    for k, ((va, ga), (vb, gb)) in extras().items():
        tests.append(dict(id=f"extra|{k}", family=f"extra|{k}", key=k, model=None, orig={x: orig["extra"][k][x] for x in ("diff", "ci", "p")}, va=va, ga=ga, vb=vb, gb=gb))
    for t in tests:
        (t["sa"], t["na"]), (t["sb"], t["nb"]) = prep(t["va"], t["ga"]), prep(t["vb"], t["gb"])
        t["diff_rebuilt"] = round(float(np.mean(t["vb"]) - np.mean(t["va"])), 3)
    bad = [t["id"] for t in tests if t["diff_rebuilt"] != t["orig"]["diff"]]
    return tests, dict(rerun_reproduces_people_json=repro, diff_mismatch=bad, n_tests=len(tests))


def rust(tests, B, seed, keep=True, extra=None):
    f = SCR / f"in_{B}_{seed}.json"
    json.dump(dict(B=B, seed=seed, keep=keep, chunk=10_000, tests=[dict(id=t["id"], family=t["family"], sa=t["sa"], na=t["na"], sb=t["sb"], nb=t["nb"], **(extra(t) if extra else {})) for t in tests]), open(f, "w"))
    env = dict(os.environ, RAYON_NUM_THREADS=os.environ.get("RAYON_NUM_THREADS", "8")); t0 = time.perf_counter()
    subprocess.run([str(BIN), str(f), str(SCR / "out.json")], check=True, env=env, capture_output=True)
    wall = time.perf_counter() - t0; r = json.load(open(SCR / "out.json")); r["wall"] = wall
    return r


def py_loop(t, B, rng):
    """ch_people.gdiff line for line (the original Python), returning (d array, p)."""
    sa, na, sb, nb = map(np.array, (t["sa"], t["na"], t["sb"], t["nb"])); d = []
    for _ in range(B):
        i, j = rng.integers(0, len(sa), len(sa)), rng.integers(0, len(sb), len(sb)); d.append(sb[j].sum() / nb[j].sum() - sa[i].sum() / na[i].sum())
    d = np.array(d); return d, min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)


def py_vec(t, B, rng, chunk=20_000):
    """The same bootstrap with numpy arrays (chunks of replicates at once)."""
    sa, na, sb, nb = map(np.array, (t["sa"], t["na"], t["sb"], t["nb"])); d = []
    for c in range(0, B, chunk):
        r = min(chunk, B - c); i = rng.integers(0, len(sa), (r, len(sa))); j = rng.integers(0, len(sb), (r, len(sb)))
        d.append(sb[j].sum(1) / nb[j].sum(1) - sa[i].sum(1) / na[i].sum(1))
    d = np.concatenate(d); return d, min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)


def check(tests):
    """Same precomputed indices: Python (ch_people.gdiff formula) and Rust must agree."""
    rng = np.random.default_rng(11); sub = tests[:6] + tests[-3:]; idx = {}
    for t in sub: idx[t["id"]] = ([rng.integers(0, len(t["sa"]), len(t["sa"])).tolist() for _ in range(500)], [rng.integers(0, len(t["sb"]), len(t["sb"])).tolist() for _ in range(500)])
    r = rust(sub, 500, 0, extra=lambda t: dict(ia=idx[t["id"]][0], ib=idx[t["id"]][1]))
    worst = 0.; same_tail = True
    for t, x in zip(sub, r["results"]):
        sa, na, sb, nb = map(np.array, (t["sa"], t["na"], t["sb"], t["nb"]))
        d = np.array([sb[j].sum() / nb[j].sum() - sa[i].sum() / na[i].sum() for i, j in zip(*idx[t["id"]])])
        p = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / 500); ci = np.percentile(d, [2.5, 97.5])
        worst = max(worst, abs(p - x["p"]), *abs(ci - np.array(x["ci"])), abs(float(np.mean(t["vb"]) - np.mean(t["va"])) - x["diff"]))
        same_tail &= int((d <= 0).sum()) == x["le0"] and int((d >= 0).sum()) == x["ge0"]
    # Holm: Rust's unrounded Holm vs ch_people.holm on the same p values (ties included)
    ps = np.random.default_rng(5).choice([0.0005, 0.001, 0.004, 0.02, 0.2, 0.5, 1.0], 60).tolist()
    hp = C.holm({str(i): {"p": p} for i, p in enumerate(ps)})
    rh = rust_holm(ps)
    return dict(tests_checked=len(sub), reps=500, max_abs_diff=worst, tail_counts_equal=bool(same_tail),
                holm_equal_after_rounding=all(round(rh[i], 4) == hp[str(i)]["p_holm"] for i in range(60)))


def rust_holm(p):
    json.dump(dict(holm=p), open(SCR / "holm_in.json", "w"))
    subprocess.run([str(BIN), str(SCR / "holm_in.json"), str(SCR / "holm_out.json")], check=True)
    return json.load(open(SCR / "holm_out.json"))["p_holm"]


def holm_like_rust(p):
    o = sorted(range(len(p)), key=lambda i: (p[i], i)); run = 0; out = [0.] * len(p)
    for r, i in enumerate(o): run = max(run, min(1., p[i] * (len(p) - r))); out[i] = run
    return out


def decide(tests, res, field="p_holm"):
    """both = Holm p <= .05 in both models and the same sign (ch_people's rule)."""
    by = {x["id"]: x for x in res}; out = {}
    for fam in ("series", "trend"):
        keys = sorted({t["key"] for t in tests if t["family"].startswith(fam + ":")})
        for k in keys:
            r = [by[f"{fam}|{k}|{m}"] for m in MODELS]
            out[f"{fam}|{k}"] = all(x[field] <= .05 for x in r) and len({np.sign(x["diff"]) for x in r}) == 1
    return out


def main():
    t0 = time.perf_counter(); tests, info = export(); info["export_seconds"] = round(time.perf_counter() - t0, 1)
    print(info["rerun_reproduces_people_json"], info["diff_mismatch"], info["n_tests"])
    info["check"] = check(tests); print(info["check"])
    # ---- Rust runs
    B = 100_000; runs = [rust(tests, B, s) for s in range(1, 6)]
    big = rust(tests, 10_000_000, 101, keep=False)
    # Rust at B=2000 for the time of the original setting
    small = rust(tests, 2000, 1)
    # ---- Python runs: numpy-vectorised on all tests; the original loop on 8 tests, timed and extrapolated
    rng = np.random.default_rng(3); tv = time.perf_counter(); pv = {}
    for t in tests:
        d, p = py_vec(t, B, rng); pv[t["id"]] = dict(p=p, ci=np.percentile(d, [2.5, 97.5]).tolist(), le0=int((d <= 0).sum()), ge0=int((d >= 0).sum()))
    tv = time.perf_counter() - tv
    sub = tests[::len(tests) // 8][:8]; tl = time.perf_counter()
    for t in sub: py_loop(t, B, rng)
    tl = (time.perf_counter() - tl) / len(sub) * len(tests)
    # Python loop at B=2000 on all tests (the original cost)
    t2 = time.perf_counter()
    for t in tests: py_loop(t, 2000, rng)
    t2 = time.perf_counter() - t2
    # Holm for the Python vectorised run
    fams = collections.defaultdict(list)
    for t in tests: fams[t["family"]].append(t["id"])
    for f, ids in fams.items():
        h = holm_like_rust([pv[i]["p"] for i in ids])
        for i, x in zip(ids, h): pv[i]["p_holm"] = x
    for t in tests: pv[t["id"]]["diff"] = float(np.mean(t["vb"]) - np.mean(t["va"]))
    # ---- decisions
    orig_both = {}
    for t in tests:
        if "orig_both" in t: orig_both[t["id"].rsplit("|", 1)[0]] = t["orig_both"]
    dec = {"B2000_original": orig_both, **{f"rust_B100k_seed{s+1}": decide(tests, r["results"]) for s, r in enumerate(runs)},
           "python_numpy_B100k": decide(tests, [dict(id=i, **v) for i, v in pv.items()]), "rust_B1e7": decide(tests, big["results"])}
    # per test summary: p over 5 seeds, MC se, tail counts at 1e7
    rows = []
    byr = [{x["id"]: x for x in r["results"]} for r in runs]; byb = {x["id"]: x for x in big["results"]}
    for t in tests:
        ps = [b[t["id"]]["p"] for b in byr]; ph = [b[t["id"]]["p_holm"] for b in byr]
        rows.append(dict(id=t["id"], family=t["family"], n_groups=[len(t["sa"]), len(t["sb"])], n_books=[len(t["va"]), len(t["vb"])], diff=byr[0][t["id"]]["diff"],
                         orig_p=t["orig"]["p"], orig_p_holm=t["orig"].get("p_holm"), orig_ci=t["orig"]["ci"],
                         p_B100k=ps, p_B100k_se=byr[0][t["id"]]["p_se"], p_holm_B100k=ph, ci_B100k=byr[0][t["id"]]["ci"],
                         python_numpy_p=pv[t["id"]]["p"], python_numpy_p_holm=pv[t["id"]]["p_holm"], python_numpy_ci=pv[t["id"]]["ci"],
                         tail_B1e7=min(byb[t["id"]]["le0"], byb[t["id"]]["ge0"]), p_B1e7=byb[t["id"]]["p"], p_holm_B1e7=byb[t["id"]]["p_holm"], p_B1e7_se=byb[t["id"]]["p_se"]))
    times = dict(rust_B100k_seconds=[round(r["seconds"], 3) for r in runs], rust_B100k_wall=[round(r["wall"], 3) for r in runs], rust_B1e7_seconds=round(big["seconds"], 2),
                 rust_B2000_seconds=round(small["seconds"], 4), rust_threads=runs[0]["threads"],
                 python_numpy_B100k_seconds=round(tv, 1), python_loop_B100k_seconds_extrapolated=round(tl, 1), python_loop_B2000_seconds=round(t2, 1))
    json.dump(dict(info=info, times=times, decisions=dec, tests=rows), open(OUT / "methods_gboot.json", "w"), ensure_ascii=False, indent=1)
    print(times)
    for k in dec["B2000_original"]:
        if dec["B2000_original"][k] or any(dec[x][k] for x in dec): print(k, {x: dec[x][k] for x in dec})


if __name__ == "__main__":
    main()
