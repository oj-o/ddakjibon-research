"""The research as a time series: requests, stages, failures, fixes, findings; throughput and idle time. `watch`: again every 10 minutes."""
from mask import mask
import collections, datetime as dt, glob, json, os, re, sys, time
import numpy as np
from pathlib import Path

OUT = Path("data/timeline"); STATE = Path.home() / ".local/state/job-monitor"; KST = dt.timezone(dt.timedelta(hours=9))
MINE = ("dh-", "genre-", "br-", "nv-", "add-", "open-")       # stages of this study on the shared GPU and CPU
PLAN = {"genre-1-qwen": 180, "genre-2-gemma": 200, "genre-3-gemma": 35, "genre-4-qwen": 35, "dh-5-people-gemma": 210, "dh-6-people-qwen": 210, "dh-4-neural": 115}   # first estimates (dh_eta.py, 12-18)
# the media-art work (from 2026-12-21 21:50) is a separate project: its requests are kept out of the research timeline
ART = re.compile(r"미디어아트|음향|쉐이더|셰이더|untit|연구 패키지|^1번 완료$|^구현$|연구와 별개로")
ART_GIT = re.compile(r"푸시|커밋")          # push/commit requests were media-art ones only until 12-23; from 12-25 they are the research's GitHub requests
ART_GIT_UNTIL = "2026-12-23"
fmt = lambda t: dt.datetime.fromtimestamp(t, KST).strftime("%m-%d %H:%M")
parse = lambda s: dt.datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=KST).timestamp()


def requests():
    out = []
    for f in glob.glob(str(Path.home() / ".claude/projects/-home-doit-1215-worktree/*.jsonl")):
        for l in open(f, encoding="utf-8"):
            try: r = json.loads(l)
            except ValueError: continue
            if r.get("type") != "user" or r.get("isMeta") or r.get("toolUseResult"): continue
            c = r.get("message", {}).get("content"); t = c if isinstance(c, str) else " ".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text") if isinstance(c, list) else ""
            if t and not t.startswith(("<", "This session is being continued", "[Request interrupted")) and r.get("timestamp") and not ART.search(t) and not (ART_GIT.search(t) and r["timestamp"][:10] < ART_GIT_UNTIL):
                out.append((dt.datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")).timestamp(), "요청", mask(re.sub(r"\s+", " ", t))[:140]))
    return out


def stages():
    out = []
    for f in STATE.glob("*.json"):
        if not f.stem.startswith(MINE): continue
        try: d = json.loads(f.read_text())
        except ValueError: continue
        if d.get("started", 0) > 1e10 or d.get("started", 0) < 1e9: continue
        out.append(dict(key=f.stem, title=d["title"], session=d.get("session", ""), start=d["started"], end=d["updated"], state=d["state"], done=d.get("done"), total=d.get("total"), plan=PLAN.get(f.stem)))
    return sorted(out, key=lambda s: s["start"])


def logged():
    """Status and queue logs: 'YYYY-MM-DD HH:MM:SS text'."""
    out = []
    for f in ("data/dh/status.log", "data/queue.log", "data/queue_cpu.log", "data/nv/status.log"):
        for l in open(f, encoding="utf-8") if os.path.exists(f) else []:
            m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d):\d\d (.*)", l)
            if m:
                text = m.group(2); kind = "실패" if "FAILED" in text else "재시작" if "restart" in text or "started" in text else "완료" if text.startswith(("done", "all finished")) else "시작"
                text = re.sub(r"\.venv-dh/bin/python |python3 |OMP_NUM_THREADS=1 | > .*?2>&1", "", text); out.append((parse(m.group(1)), kind, text.strip()))
    return out


def items(path, pattern):
    """Per-item lines with only HH:MM:SS; dated backwards from the file's last change."""
    if not os.path.exists(path): return []
    rows = [l for l in open(path, encoding="utf-8") if re.match(pattern, l)]; day = dt.datetime.fromtimestamp(os.path.getmtime(path), KST).date(); out = []; last = None
    for l in reversed(rows):
        h = dt.time.fromisoformat(l[:8])
        if last is not None and h > last: day -= dt.timedelta(days=1)
        last = h; parts = l.split(); out.append((dt.datetime.combine(day, h, KST).timestamp(), parts[1], l))
    return out[::-1]


def served(path):
    """vLLM's 10-second lines: generation tokens per second and running requests."""
    out = []
    for l in open(path, encoding="utf-8", errors="replace") if os.path.exists(path) else []:
        m = re.search(r"INFO (\d\d-\d\d \d\d:\d\d):\d\d .*Avg prompt throughput: ([\d.]+) tokens/s, Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+)", l)
        if m: out.append((parse("2026-" + m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4))))
    return out


def busy(intervals):
    s = sorted(intervals); merged = []
    for a, b in s:
        if merged and a <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], b)
        else: merged.append([a, b])
    return merged


def build():
    notes = json.load(open(OUT / "notes.json")); now = time.time(); st = stages()
    for s in st:   # restarts overwrote these stages' start; take the span of their answers instead
        m = {"genre-1-qwen": "qwen", "genre-2-gemma": "gemma"}.get(s["key"])
        ts = [t for t, mm, l in items("data/genres/run.log", r"\d\d:\d\d:\d\d (qwen|gemma) ") if mm == m and t > parse("2026-12-18 17:00")] if m else []
        if ts: s["start"], s["end"] = min(ts), max(ts)
    st.sort(key=lambda s: s["start"]); ev = requests() + logged() + [(parse(t), k, x) for t, k, x in notes["events"]]
    for s in st: ev.append((s["start"], "시작", s["title"])); ev.append((s["end"], "완료", s["title"])) if s["state"] == "done" else None
    ev.sort(key=lambda e: e[0])
    # series by hour: items finished per model and their median seconds; vLLM generation speed
    series = collections.defaultdict(lambda: collections.defaultdict(list)); seen = []; kinds = collections.defaultdict(list)
    for path, what in (("data/genres/run.log", "유형별 질문"), ("data/dh/people.log", "인물 관계"), ("data/nv/read.log", "서술·사회 질문")):
        for t, model, l in items(path, r"\d\d:\d\d:\d\d (qwen|gemma) "):
            sec = re.search(r" ok ([\d.]+) ", l); seen.append(t)
            kind = re.search(r" (\w+) ok ", l)
            if sec and model == "gemma" and what == "유형별 질문" and kind: kinds[kind.group(1)].append((t, float(sec.group(1))))
            if sec: series[f"{what} · {model}"][int(t // 3600) * 3600].append(float(sec.group(1)))
    speed = {}
    for m in ("gemma", "qwen"):
        v = collections.defaultdict(list)
        for t, p, g, r in served(f"data/openmodels/serve_{m}.log"):
            if r: v[int(t // 3600) * 3600].append(g)
        speed[m] = {fmt(k): round(float(np.mean(x)), 1) for k, x in sorted(v.items())}
    hourly = {k: {fmt(h): [len(x), round(float(np.median(x)), 1)] for h, x in sorted(v.items())} for k, v in series.items()}
    # Gemma before and after it was moved fully onto the GPU
    cut = parse("2026-12-19 15:17"); gem = {}
    for k, v in kinds.items():
        a, b = [x for t, x in v if t < cut], [x for t, x in v if t >= cut]
        if len(a) >= 10 and len(b) >= 10: gem[k] = dict(before=[len(a), round(float(np.median(a)), 1)], after=[len(b), round(float(np.median(b)), 1)], speedup=round(float(np.median(a) / np.median(b)), 2))
    # idle time between this study's stages, from the first stage of the type study onwards
    since = parse("2026-12-18 17:03"); seen.sort(); runs = [[t, t] for t in seen]
    work = busy([(s["start"], s["end"] if s["state"] != "running" else now) for s in st if s["end"] > since] + [(a, b + 600) for (a, _), (b, _) in zip(runs, runs[1:]) if b - a < 600]); gaps = []
    for (a0, a1), (b0, b1) in zip(work, work[1:]):
        if b0 - a1 >= 3600: gaps.append(dict(start=fmt(a1), end=fmt(b0), hours=round((b0 - a1) / 3600, 1), why=next((w for k, w in notes["gaps"].items() if abs(parse(k) - a1) < 4 * 3600), "")))
    span = now - since; used = sum(min(b, now) - max(a, since) for a, b in work if b > since)
    fails = [e for e in ev if e[1] in ("실패", "문제")]; plan = [dict(stage=s["title"], plan_min=s["plan"], real_min=round((s["end"] - s["start"]) / 60), ratio=round((s["end"] - s["start"]) / 60 / s["plan"], 1)) for s in st if s["plan"] and s["state"] == "done"]
    reqs = [e for e in ev if e[1] == "요청"]; per_day = collections.Counter(fmt(e[0])[:5] for e in reqs)
    out = dict(made=fmt(now), events=[dict(t=fmt(t), ts=t, kind=k, text=x) for t, k, x in ev], stages=[{**s, "start": fmt(s["start"]), "end": fmt(s["end"]), "t0": s["start"], "t1": s["end"] if s["state"] != "running" else now, "hours": round((s["end"] - s["start"]) / 3600, 2)} for s in st],
               hourly=hourly, gpu_speed=speed, gemma=gem, gaps=gaps, busy_share=round(used / span, 3), span_hours=round(span / 3600, 1), busy_hours=round(used / 3600, 1), failures=len(fails), plan=plan, requests_per_day=dict(sorted(per_day.items())),
               work=[[fmt(a), fmt(b), a, b] for a, b in work], days={d: round(sum(max(0, min(b, parse(f"2026-{d} 23:59") + 60) - max(a, parse(f"2026-{d} 00:00"))) for a, b in work) / 3600, 1) for d in ("12-18", "12-19", "12-20", "12-21")}, now=now, running=[dict(title=s["title"], done=s["done"], total=s["total"]) for s in st if s["state"] == "running"])
    json.dump(out, open(OUT / "timeline.json", "w"), ensure_ascii=False, indent=1); write_md(out); return out


def write_md(o):
    L = ["# 연구 과정의 타임라인과 시계열 분석", "", f"자동 생성 {o['made']} (10분마다). 자료: 연구자의 요청 기록, 작업 상태 파일, 실행 기록, 모델 서버 기록, 손으로 적은 사건([data/timeline/notes.json](data/timeline/notes.json)).", "",
         "## 요약", "", f"- 유형·관계 연구를 시작한 12-18 17:03부터 {o['span_hours']}시간 가운데 계산이 돈 시간은 {o['busy_hours']}시간({o['busy_share']:.0%})이다.",
         f"- 한 시간 넘게 아무 계산도 돌지 않은 구간이 {len(o['gaps'])}번 있었다." + "".join(f" {g['start']}~{g['end']} {g['hours']}시간({g['why'] or '원인 기록 없음'})." for g in o["gaps"]),
         f"- 실패와 문제는 {o['failures']}건 기록되었다.", "- Gemma가 같은 종류의 질문 한 건에 쓴 시간(중앙값, 초). 15:17 전에는 모델 일부를 주메모리에 두었고, 뒤에는 GPU에 모두 올렸다: " + "; ".join(f"{k} {v['before'][1]}→{v['after'][1]} ({v['speedup']}배)" for k, v in o["gemma"].items()) + ".", "",
         "## 예상과 실제 (분)", "", "| 단계 | 첫 예상 | 실제 | 배 |", "|---|---|---|---|"] + [f"| {p['stage']} | {p['plan_min']} | {p['real_min']} | {p['ratio']} |" for p in o["plan"]]
    L += ["", "## 단계", "", "| 단계 | 시작 | 끝 | 시간 | 상태 |", "|---|---|---|---|---|"] + [f"| {s['title']} | {s['start']} | {s['end']} | {s['hours']} | {s['state']} |" for s in o["stages"]]
    L += ["", "## 시간순 기록", "", "| 시각 | 구분 | 내용 |", "|---|---|---|"] + [f"| {e['t']} | {e['kind']} | {e['text'].replace('|', '/')} |" for e in o["events"]]
    Path("TIMELINE.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    while True:
        o = build(); os.system(f"{sys.executable} scripts/timeline_page.py > /dev/null"); print(o["made"], o["busy_share"], len(o["gaps"]), flush=True)
        if sys.argv[1:] != ["watch"]: break
        time.sleep(600)
