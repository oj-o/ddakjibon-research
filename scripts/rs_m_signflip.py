"""R4-d of the Rust study (EXPERIMENT_RUST.md): size and power of the two sign-flip tests used for genre gains, by simulation in Rust
(rust_study_methods: signflip). CPU only, 8 threads. Writes data/rs/methods_signflip.json.
- run level (data/fm/methods.json D.run_level): 15 run means, two-sided sign flip about 0; exact (2^15 patterns) and Monte Carlo.
- book level (nv_analyze.group_stats): book values, flips of leakage-group sums, B flips, p = share + 1/B. The group sizes are the
  real ones of each type (documents(): the books of the type and their leakage groups; the 'in' rows of analysis_models.json).
Data under H0: zero mean, unit variance; shapes normal, t3, centred exponential (skew 2), centred lognormal (skew 6.2);
book level: a group effect with intra-group correlation 0 or 0.3. Power: shifts of 0.25-1 sd (run level) and 0.25, 0.5 (book level).
Check first: on the same values and the same flip matrix, Rust and nv_analyze.group_stats's formula give the same p."""
import collections, json, os, subprocess, sys, time
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
from dh_data import documents

SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "signflip"; SCR.mkdir(parents=True, exist_ok=True)
BIN = Path("rust_study_methods/target/release/signflip"); ENV = dict(os.environ, RAYON_NUM_THREADS="8")
SHAPES = ["normal", "t3", "exp", "lognormal"]


def rust(inp, tag):
    f, g = SCR / f"in_{tag}.json", SCR / f"out_{tag}.json"; json.dump(inp, open(f, "w"))
    t0 = time.perf_counter(); subprocess.run([str(BIN), str(f), str(g)], check=True, env=ENV); r = json.load(open(g)); r["wall"] = time.perf_counter() - t0; return r


def py_group_p(v, g, flips):
    """nv_analyze.group_stats's p with a given flip matrix."""
    v, g = np.asarray(v, float), np.asarray(g); u = sorted(set(g)); gm = np.array([v[g == x].sum() for x in u]); null = (flips * gm).sum(1) / len(v); m = v.mean()
    return float((np.abs(null) >= abs(m)).mean() + 1 / len(flips))


def py_run_sim(shape, n, reps, rng, B=2000):
    """The run-level Monte Carlo test in numpy, for the time comparison (normal shape only)."""
    rej = 0
    for _ in range(reps):
        x = rng.standard_normal(n); fl = rng.choice([-1, 1], (B, n)); p = (np.abs((fl * x).sum(1)) >= abs(x.sum())).mean() + 1 / B; rej += p <= .05
    return rej / reps


def main():
    docs = documents(); by = collections.defaultdict(collections.Counter)
    for d in docs: by[d["type"]][d["group"]] += 1
    sizes = {t: sorted(c.values(), reverse=True) for t, c in sorted(by.items())}
    out = dict(group_sizes=sizes)
    # ---- check
    rng = np.random.default_rng(4); checks = []
    for t in list(sizes)[:5]:
        g = np.repeat(np.arange(len(sizes[t])), sizes[t]); v = rng.standard_normal(len(g)) + .3; fl = rng.choice([-1, 1], (4000, len(sizes[t])))
        checks.append(dict(values=v.tolist(), groups=g.tolist(), flips=fl.tolist(), py=py_group_p(v, g, fl)))
    r = rust(dict(check=[{k: c[k] for k in ("values", "groups", "flips")} for c in checks]), "chk")
    out["check"] = [dict(python=c["py"], rust=x["p"], exact=x["exact_p"]) for c, x in zip(checks, r["check"])]
    print(out["check"], flush=True)
    # ---- run level
    sc = [dict(name=f"run|{s}|{d}", mode="run", shape=s, n=15, delta=d, reps=20000) for s in SHAPES for d in (0, .25, .5, .75, 1.0)]
    r = rust(dict(B=10000, seed=1, scenarios=sc), "run"); out["run"] = r["scenarios"]; out["run_seconds"] = r["seconds"]
    print("run", round(r["seconds"], 1), [(x["name"], x["reject_05_exact"], x["reject_05_mc"]) for x in r["scenarios"]], flush=True)
    t0 = time.perf_counter(); pr = py_run_sim("normal", 15, 2000, np.random.default_rng(0)); out["python_run_normal_2000reps"] = dict(reject=pr, seconds=round(time.perf_counter() - t0, 1), B=2000)
    # ---- book level, every type
    sc = [dict(name=f"group|{t}|{s}|icc{icc}|{d}", type=t, mode="group", shape=s, groups=sizes[t], icc=icc, delta=d, reps=10000)
          for t in sizes for s in SHAPES for icc in (0, .3) for d in (0,)]
    sc += [dict(name=f"group|{t}|normal|icc0.3|{d}", type=t, mode="group", shape="normal", groups=sizes[t], icc=.3, delta=d, reps=10000) for t in sizes for d in (.25, .5)]
    r = rust(dict(B=2000, seed=2, scenarios=sc), "group"); out["group"] = r["scenarios"]; out["group_seconds"] = r["seconds"]
    print("group", round(r["seconds"], 1), flush=True)
    for x in r["scenarios"]:
        if x["delta"] == 0: print(x["name"], x["reject_05_mc"])
    json.dump(out, open("data/rs/methods_signflip.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
