"""Rust study, step 1: where the wall-clock time went (RESULTS_RUST.md). Reads the timeline stages, the two queue logs and the GPU samples. CPU only, read only."""
import csv, json, re, statistics
from datetime import datetime
from pathlib import Path

OUT = Path("data/rs/time_split.json")
KIND = {  # stage key -> what bounds it
    "add-3-gpu-1": "gpu_train", "add-3-gpu-2": "gpu_train", "add-3-gpu-3": "gpu_train", "dh-4-neural": "gpu_train", "nv-1-models": "gpu_train", "nv-4-compare": "gpu_train",
    "open-1-ministral": "gpu_infer", "open-2-exaone": "gpu_infer", "open-3-gemma": "gpu_infer", "open-4-qwen": "gpu_infer", "dh-1-embed": "gpu_infer", "genre-1-qwen": "gpu_infer",
    "genre-2-gemma": "gpu_infer", "genre-3-gemma": "gpu_infer", "genre-4-qwen": "gpu_infer", "dh-5-people-gemma": "gpu_infer", "dh-6-people-qwen": "gpu_infer",
    "nv-2-read-qwen": "gpu_infer", "nv-3-read-gemma": "gpu_infer", "br-3-semantic": "gpu_infer",
    "dh-2-learn": "cpu_python", "dh-3-map": "cpu_python", "br-1-boundary": "cpu_python", "br-2-reuse": "cpu_python", "br-4-stemma": "cpu_python",
    "add-2-api": "api", "add-5-api": "api", "open-0-fetch": "download", "add-4-paper": "waiting_writing", "add-1-external": "download"}


def union(iv):
    tot, end = 0., None
    for a, b in sorted(iv):
        if end is None or a > end: tot += b - a; end = b
        elif b > end: tot += b - end; end = b
    return tot


def cut(iv, minus):
    """Length of the union of iv outside the union of minus."""
    return union(iv + minus) - union(minus)


def queue(path):
    rows, open_ = [], {}
    for l in open(path, encoding="utf-8"):
        m = re.match(r"(\S+ \S+) (start|done|FAILED)[^:]*: (.*)", l.strip())
        if not m: continue
        t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S").timestamp(); cmd = m[3].split("  #")[0]
        if m[2] == "start": open_[cmd] = t
        elif cmd in open_: rows.append(dict(cmd=cmd, state=m[2], t0=open_.pop(cmd), t1=t))
    return rows


def script_kind(cmd):
    s = re.search(r"scripts/(\w+)\.py", cmd)[1]
    if s in ("nv_models", "ml_compare", "train_char_lm"): return s, "gpu_train"
    if s in ("nv_read", "open_models", "br_semantic"): return s, "gpu_infer"
    if s == "em_after_nv": return s, "cpu_waiting"          # it sleeps until nv_models has finished
    return s, "cpu_python"


def main():
    tl = json.load(open("data/timeline/timeline.json")); st = tl["stages"]; out = {"source": "data/timeline/timeline.json stages (12-16 22:18 ~ 12-23 15:24), data/queue.log, data/queue_cpu.log, data/em/gpu.csv"}
    by = {}
    for s in st:              # the boundary stage stood still for 7.8 h after a code error (notes.json 12-19 15:51, rerun 23:41): count only the rerun as compute
        if s["key"] == "br-1-boundary": out["boundary_stalled_hours"] = round((s["t1"] - 1200 - s["t0"]) / 3600, 2); s = dict(s, t0=s["t1"] - 1200)
        k = KIND.get(s["key"], "unknown"); by.setdefault(k, []).append((s["t0"], s["t1"]))
    out["stages"] = [dict(key=s["key"], title=s["title"], kind=KIND.get(s["key"], "unknown"), hours=round((s["t1"] - s["t0"]) / 3600, 3) if s["key"] != "br-1-boundary" else 0.333) for s in st]
    out["span_hours"] = round((max(s["t1"] for s in st) - min(s["t0"] for s in st)) / 3600, 2)
    gpu = by["gpu_train"] + by["gpu_infer"]; compute = gpu + by["cpu_python"] + by.get("api", []) + by.get("download", [])
    h = lambda x: round(x / 3600, 2)
    out["hours"] = dict(sum_by_kind={k: h(sum(b - a for a, b in v)) for k, v in by.items()}, union_by_kind={k: h(union(v)) for k, v in by.items()},
                        gpu_union=h(union(gpu)), compute_union=h(union(compute)), cpu_python_union=h(union(by["cpu_python"])), cpu_python_not_overlapping_gpu=h(cut(by["cpu_python"], gpu)))
    hh = out["hours"]; out["share"] = dict(gpu_of_compute=round(hh["gpu_union"] / hh["compute_union"], 4), cpu_python_of_compute=round(hh["cpu_python_union"] / hh["compute_union"], 4),
                                          cpu_python_critical_of_compute=round(hh["cpu_python_not_overlapping_gpu"] / hh["compute_union"], 4))
    # queue logs, 12-21 onwards: every attempt
    q = []
    for p in ("data/queue.log", "data/queue_cpu.log"):
        for r in queue(p): s, k = script_kind(r["cmd"]); q.append(dict(script=s, kind=k, state=r["state"], seconds=round(r["t1"] - r["t0"]), t0=r["t0"], t1=r["t1"], queue=p))
    agg = {}
    for r in q:
        a = agg.setdefault(r["kind"], dict(seconds=0, failed_seconds=0, jobs=0)); a["jobs"] += 1; a["seconds"] += r["seconds"]; a["failed_seconds"] += r["seconds"] if r["state"] == "FAILED" else 0
    out["queue"] = dict(jobs=[{k: v for k, v in r.items() if k not in ("t0", "t1")} for r in q], by_kind=agg)
    tot = sum(a["seconds"] for k, a in agg.items() if k != "cpu_waiting"); out["queue"]["cpu_python_share"] = round(agg["cpu_python"]["seconds"] / tot, 5)
    # GPU busy while our GPU jobs ran (nvidia-smi samples each minute; util counts kernels of other sessions too)
    rows = list(csv.DictReader(open("data/em/gpu.csv")))
    for r in rows: r["t"] = datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S").timestamp()
    util = {}
    for r in q:
        if r["kind"].startswith("gpu") and r["state"] == "done":
            u = [float(x["util"]) for x in rows if r["t0"] + 300 <= x["t"] <= r["t1"] - 60 and float(x["ours"]) > 0]
            if len(u) >= 10: util[r["script"]] = dict(samples=len(u), mean_util=round(statistics.mean(u), 1), median=statistics.median(u), share_below_90=round(sum(x < 90 for x in u) / len(u), 3))
    out["gpu_util_during_our_jobs"] = util
    # Amdahl: whole run if CPU-only Python parts became s times faster (GPU parts unchanged)
    p = out["share"]["cpu_python_critical_of_compute"]; out["amdahl"] = {f"s={s}": round(1 - (1 - p + p / s), 4) for s in (2, 5, 10, 50, 1e9)}
    p2 = out["share"]["cpu_python_of_compute"]; out["amdahl_if_all_cpu_on_path"] = {f"s={s}": round(1 - (1 - p2 + p2 / s), 4) for s in (2, 5, 10, 50, 1e9)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1)); print(json.dumps({k: v for k, v in out.items() if k not in ("stages", "queue")}, ensure_ascii=False, indent=1)); print(json.dumps(agg, indent=1), out["queue"]["cpu_python_share"])


if __name__ == "__main__": main()
