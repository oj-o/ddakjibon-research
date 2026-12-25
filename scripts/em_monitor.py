"""Monitoring methods (EXPERIMENT_EVAL_MONITOR.md, M1-M2): remaining-time estimators and stall alarms, replayed on past runs."""
import collections, json, re, time
import numpy as np
from pathlib import Path
from dh_data import documents
from timeline import items, parse
from em_eval import progress

OUT = Path("data/em")
STALLS = {"경계 연구 오류(12-19 15:51)": "2026-12-19 15:51", "세션 끊김(12-20 15:23)": "2026-12-20 15:23", "시작 실패(12-18 18:52)": "2026-12-18 18:52"}


def stages(size):
    """(name, [(finish time, book size)]) in finish order; the whole plan (all sizes) is known from the start, as it was."""
    out = {}
    for path, what, since in (("data/genres/run.log", "유형별 질문", "2026-12-18 18:54"), ("data/dh/people.log", "인물 관계", "2026-12-19 18:00")):
        rows = collections.defaultdict(list)
        for t, m, l in items(path, r"\d\d:\d\d:\d\d (qwen|gemma) "):
            if t < parse(since) or " ok " not in l: continue
            w = l.split(); name = w[2] if w[2].isdigit() else l.split(" ok ")[0].split(" ", 2)[2]
            mod = l.split(" ok ")[0].split()[-1] if what == "유형별 질문" else "people"
            rows[m].append((t, size.get(name, np.median(list(size.values()))), mod))
        for m, v in rows.items(): out[f"{what} · {m}"] = sorted(v)
    # nv_models: one line per finished fold ("HH:MM:SS seed s fold f Ns"); 15 folds in all; counted only once the run has finished
    import datetime as dt, os
    if os.path.exists("data/nv/models.log") and sum(1 for _ in open("data/nv/models.jsonl")) >= 1404:
        lines = [l for l in open("data/nv/models.log", encoding="utf-8") if re.match(r"\d\d:\d\d:\d\d seed \d fold \d", l)]
        day = dt.datetime.fromtimestamp(os.path.getmtime("data/nv/models.log")).date(); last = None; v = []
        for l in reversed(lines):
            h = dt.time.fromisoformat(l[:8])
            if last is not None and h > last: day -= dt.timedelta(days=1)
            last = h; v.append((dt.datetime.combine(day, h).timestamp(), 1.0, "fold"))
        if len(v) >= 10: out["서사 모델(접힘 단위)"] = v[::-1]
    return out


def estimates(rows, start):
    """For each finished item i: remaining-time predictions by the five methods, and the truth."""
    t = np.array([r[0] for r in rows]); s = np.array([r[1] for r in rows], float); cls = [r[2] for r in rows]; plan = collections.Counter(cls); seen = collections.defaultdict(list); last = start; n = len(t); end = t[-1]; total = s.sum(); out = collections.defaultdict(list); ew = None
    for i in range(n):
        el = t[i] - start; done = i + 1; left = n - done; cs = s[:done].sum(); truth = end - t[i]
        seen[cls[i]].append(t[i] - last); last = t[i]; mean_all = el / done
        kind = sum((plan[c] - len(seen[c])) * (np.mean(seen[c]) if seen[c] else mean_all) for c in plan)
        if i: gap = t[i] - t[i - 1]; ew = gap if ew is None else .95 * ew + .05 * gap
        w = t >= t[i] - 3600; w[i + 1:] = False; wn = w.sum(); ws = s[w].sum(); span = max(t[i] - t[w].min(), 60) if wn > 1 else el
        pred = {"a. 시작부터 평균": el / done * left, "b. 최근 60분": span / max(wn - 1, 1) * left if wn > 1 else el / done * left, "c. 간격 지수평균": (ew or el / done) * left,
                "d. 크기 반영": el / cs * (total - cs), "f. 종류 반영": kind, "e. 크기 반영+최근 60분": span / max(ws - s[w][0], 1e-9) * (total - cs) if wn > 1 else el / cs * (total - cs)}
        for k, p in pred.items(): out[k].append((done / n, p, truth))
    return out


def m1(st):
    res = {}
    for name, rows in st.items():
        start = rows[0][0] - (rows[1][0] - rows[0][0] if len(rows) > 1 else 60); e = estimates(rows, start); r = {}
        for k, v in e.items():
            at = {}
            for q in (.1, .25, .5, .75, .9):
                j = min(range(len(v)), key=lambda z: abs(v[z][0] - q)); f, p, tr = v[j]; at[str(q)] = round(float((p - tr) / tr), 3) if tr > 0 else None
            errs = [abs(p - tr) / tr for f, p, tr in v if tr > 600 and .05 <= f <= .95]
            r[k] = dict(at=at, median=round(float(np.median(errs)), 3) if errs else None, worst=round(float(np.max(errs)), 3) if errs else None)
        res[name] = dict(items=len(rows), hours=round((rows[-1][0] - start) / 3600, 2), methods=r); print("M1", name, {k: v["median"] for k, v in r.items()}, flush=True)
    rank = collections.defaultdict(list)
    for v in res.values():
        for k, x in v["methods"].items():
            if x["median"] is not None: rank[k].append(x["median"])
    return dict(stages=res, overall={k: round(float(np.median(v)), 3) for k, v in rank.items()})


def m2(st):
    res = dict(fixed={}, adaptive={}, gaps={})
    real = [s for s in st if not s.startswith("서사")]; hours = sum((st[s][-1][0] - st[s][0][0]) / 3600 for s in real)
    for s in real:
        g = np.diff([r[0] for r in st[s]]); res["gaps"][s] = dict(median=round(float(np.median(g)), 1), p99=round(float(np.percentile(g, 99)), 1), max=round(float(g.max()), 1))
    for m in (5, 10, 15, 30, 60):
        fa = sum(int((np.diff([r[0] for r in st[s]]) > m * 60).sum()) for s in real); res["fixed"][f"{m}분"] = dict(false_alarms=fa, per_10h=round(fa / hours * 10, 2), delay_min=m)
    for k in (5, 10, 20):
        fa, delays = 0, []
        for s in real:
            t = np.array([r[0] for r in st[s]]); g = np.diff(t)
            for i in range(50, len(g)):
                th = max(180, k * np.median(g[i - 50:i]))
                if g[i] > th: fa += 1
            delays.append(max(180, k * np.median(g[-50:])) / 60)
        res["adaptive"][f"{k}배"] = dict(false_alarms=fa, per_10h=round(fa / hours * 10, 2), delay_min=round(float(np.median(delays)), 1), delay_range=[round(float(min(delays)), 1), round(float(max(delays)), 1)])
    res["normal_hours"] = round(hours, 1); res["stalls"] = STALLS; print("M2", res["fixed"], res["adaptive"], flush=True); return res


def main():
    t = "2. 모니터링 방법: 남은 시간 추정과 멈춤 감지"; progress("2-monitor", t, 0, 2)
    docs = documents(); size = {}
    for d in docs:
        n = len(d["key"]); size[d["id"][-5:]] = n; size[d["title"]] = n; size[re.sub(r"\(.*?\)", "", d["title"]).strip()] = n
    st = stages(size); out = dict(started=time.strftime("%F %T"), M1=m1(st)); progress("2-monitor", t, 1, 2)
    out["M2"] = m2(st); out["finished"] = time.strftime("%F %T"); json.dump(out, open(OUT / "monitor.json", "w"), ensure_ascii=False, indent=1); progress("2-monitor", t, 2, 2, "done")


if __name__ == "__main__": main()
