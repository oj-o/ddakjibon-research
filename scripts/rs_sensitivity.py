"""Rust study, methodology (RESULTS_RUST.md): would a reimplementation change a decision of nv_claims only because its random numbers differ?
The seven claims are recomputed (nothing is written to data/nv/) with other random streams: numpy's PCG64 with other seeds, and MT19937 (another generator family,
as a Rust or C++ port would use its own). Every call of np.random.default_rng(seed) inside nv_claims is redirected to the new stream, so the group bootstrap,
the shuffles of claims 1-2 and the random 500-character cut of claim 3 all change together. Records p, CI, supported and Holm-adjusted p of each claim.

  rs_sensitivity.py claims [runs]      -> data/rs/sensitivity_claims.json
  rs_sensitivity.py threads <n>        -> prints claim 3 (first500 F1, the one value that changed when nv_claims was rerun) with n BLAS threads"""
import json, os, sys
if sys.argv[1] == "threads":
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = sys.argv[2]
else:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, "scripts")
import numpy as np
from pathlib import Path

real_rng = np.random.default_rng
import nv_claims as C

CLAIMS = ["주1", "주2", "주3", "주4", "주5", "주6", "주7"]


def run_all():
    cs = {"주1": C.claim1(), "주2": C.claim2(), "주3": C.claim3(), "주4": C.claim4(), "주5": C.claim5(), "주6": C.claim6(), "주7": C.claim7()}
    for c, k in zip(cs.values(), C.holm([c["p"] for c in cs.values()])): c["holm_p"] = k
    return {k: dict(p=c["p"], holm_p=c["holm_p"], supported=c["supported"], ci=c.get("ci") or c.get("motif_gap", {}).get("ci") or c.get("ending", {}).get("ci") or c.get("고전 가정(F)", {}).get("ci"),
                    first500=c.get("first500_f1")) for k, c in cs.items()}


def stream(kind, salt):
    def make(seed=None):
        if kind == "pcg":
            return real_rng([salt] + (list(np.atleast_1d(seed).tolist()) if seed is not None else []))
        return np.random.Generator(np.random.MT19937([salt] + (list(np.atleast_1d(seed).tolist()) if seed is not None else [])))
    return make


def claims(runs):
    base = json.load(open("data/nv/claims.json"))["claims"]; out = dict(recorded={k: dict(p=base[k]["p"], holm_p=base[k]["holm_p"], supported=base[k]["supported"]) for k in CLAIMS}, runs=[])
    np.random.default_rng = real_rng; C.rng = real_rng(0); out["same_seed_rerun"] = run_all()
    for kind in ("pcg", "mt"):
        for salt in range(1, runs + 1):
            np.random.default_rng = stream(kind, salt); C.rng = np.random.default_rng(0)
            r = run_all(); out["runs"].append(dict(kind=kind, salt=salt, claims=r)); print(kind, salt, {k: (v["p"], v["holm_p"], v["supported"]) for k, v in r.items()}, flush=True)
    np.random.default_rng = real_rng
    s = {}
    for k in CLAIMS:
        rs = [r["claims"][k] for r in out["runs"]]
        s[k] = dict(recorded_supported=out["recorded"][k]["supported"], recorded_holm=out["recorded"][k]["holm_p"], supported_share=round(float(np.mean([r["supported"] for r in rs])), 3),
                    holm_below_05_share=round(float(np.mean([r["holm_p"] < .05 for r in rs])), 3), p_range=[min(r["p"] for r in rs), max(r["p"] for r in rs)], holm_range=[min(r["holm_p"] for r in rs), max(r["holm_p"] for r in rs)],
                    ci_low_range=[min(r["ci"][0] for r in rs if r["ci"]), max(r["ci"][0] for r in rs if r["ci"])] if rs[0]["ci"] else None)
    out["summary"] = s; Path("data/rs/sensitivity_claims.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str)); print(json.dumps(s, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "claims": claims(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    else: C.rng = real_rng(0); print(json.dumps(dict(threads=sys.argv[2], claim3=C.claim3()["first500_f1"]), ensure_ascii=False))
