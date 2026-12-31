"""Study ⑪, 12-31 (EXPERIMENT_SLM.md §34): what ML research on this corpus needs on the model side, from our own runs.
Reads data/slm/select.jsonl (and, when given, a latency file); writes data/slm/requirements.json.
  - compute and memory per training run, by base model
  - the data-size curve (BPC per doubling of training text) and two extrapolations: straight line in log2(data), and
    shrinking steps (each doubling gives the last step times the observed ratio); the true value is expected between them
  - the model-size gap (2.1B base - 8B instruct) at each data share
  - CPU serving figures measured on the public page (passed with --latency 'surprisal300=4.4,surprisal600=9.0,continue100=89.1,continue150=129.8,rss_gb=32.6')
    python scripts/slm_requirements.py [--latency ...]"""
import argparse, json, math, statistics as st
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--latency", default=""); a = ap.parse_args()
R = {}
for l in open("data/slm/select.jsonl", encoding="utf-8"):
    r = json.loads(l)
    if r.get("status") == "done" and not r.get("smoke"): R[r["key"]] = r
out = {"compute": {}, "curve": {}, "size_gap": {}}
for m in ("kanana-8b-instruct", "kanana-2.1b-base"):
    rs = [r for r in R.values() if r["config"]["model"] == m]
    out["compute"][m] = dict(runs=len(rs), train_h_median=round(st.median(r["train_seconds"] for r in rs) / 3600, 2),
                             run_h_median=round(st.median(r["seconds"] for r in rs) / 3600, 2), peak_gb_max=max(r["peak_gb"] for r in rs),
                             trainable_M=round(st.median(r["trainable"] for r in rs) / 1e6, 1), best_step_share=round(st.median(r["best_step"] / r["steps"] for r in rs), 2))
out["compute"]["all_runs_gpu_h"] = round(sum(r["seconds"] for r in R.values()) / 3600, 1)
C = {"8B": {25: ["F3-8b-d25", "F3-8b-d25-s2"], 50: ["F3-8b-d50", "F3-8b-d50-s2"], 100: ["A2-kanana8b", "F3-8b-d100-s2"]},
     "2.1B": {25: ["F3-21b-d25", "F3-21b-d25-s2"], 50: ["F3-21b-d50", "F3-21b-d50-s2"], 100: ["A2-kanana-base", "F3-21b-d100-s2"]}}
chars = {p: R[C["8B"][p][0]]["train_chars"] for p in (25, 50, 100)}
g = lambda ks: float(np.mean([R[k]["bpc_mean"] for k in ks]))
for m, d in C.items():
    y = [g(d[p]) for p in (25, 50, 100)]; x = np.log2([chars[p] for p in (25, 50, 100)]); b, c0 = np.polyfit(x, y, 1)
    s1, s2 = y[0] - y[1], y[1] - y[2]; q = s2 / s1
    out["curve"][m] = dict(bpc=[round(v, 4) for v in y], steps=[round(s1, 4), round(s2, 4)], step_ratio=round(q, 3), slope_per_doubling=round(float(b), 4),
                           x2_line=round(float(c0 + b * math.log2(2 * chars[100])), 3), x4_line=round(float(c0 + b * math.log2(4 * chars[100])), 3),
                           x2_shrink=round(y[2] - s2 * q, 3), x4_shrink=round(y[2] - s2 * q - s2 * q * q, 3))
for p in (25, 50, 100): out["size_gap"][p] = round(g(C["2.1B"][p]) - g(C["8B"][p]), 4)
out["chars"] = chars
if a.latency: out["cpu_serving"] = {k: float(v) for k, v in (kv.split("=") for kv in a.latency.split(","))}
Path("data/slm/requirements.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(out, ensure_ascii=False, indent=1))
