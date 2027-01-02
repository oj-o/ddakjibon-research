"""Research records for Google Drive, by date (the user, 12-25: keep the research updated in Drive, by date, notes apart from analysis
material). Builds the files under output/drive/; the upload itself is done through the Drive connector (not from this server).

  drive_daily.py log [--since TS]   rows for the running notebook sheet (CSV on stdout): date, time, kind, text; only events after TS
  drive_daily.py plan DATE          output/drive/DATE/상세계획_DATE.docx (from data/schedule/DATE_상세.md) and the note rebuilt with it
  drive_daily.py day DATE           output/drive/DATE/: 연구노트_DATE.docx, 분석자료/ (zips of the data files changed that day, split
                                    below 6 MB), 문서/ (the md documents changed that day, as docx); prints the file list as JSON
DATE is YYYY-MM-DD. Secrets (control PIN, page key) are masked. Run from the repository root with .venv-dh/bin/python."""
import csv, datetime as dt, hashlib, io, json, os, re, sys, zipfile
from pathlib import Path
sys.path.insert(0, "scripts")

OUT = Path("output/drive"); TL = Path("data/timeline/timeline.json")
from mask import RULES as _R
SECRET = list(_R)
for f in Path("runs/transfer").glob("monitor_key*"): SECRET.append((re.compile(re.escape(f.read_text().strip())), "[주소키]"))
KIND = {"요청": "사용자 지시", "판정": "판정", "분석": "분석", "설계": "설계", "발견": "발견", "결정": "결정", "보고": "보고", "문제": "문제", "고침": "고침",
        "실패": "실패", "재시작": "대기열", "완료": "실행 완료", "단계": "단계"}
SKIP_DIRS = ("data/models", "data/raw", "data/external", "data/openai/pages", "runs/slm/merged", "runs/tools")   # merged models and built tools: model files stay off Drive
SKIP = re.compile(r"\.(pt|pt2|safetensors|bin|ckpt|pid|pdf|gguf|onnx|onnx_data)$|monitor_key|tunnel.*\.out|monitor_web\.log|\.current$|\.runner\.pid$|queue.*\.(txt|done|log)$|control\.log$")
PART = 6_000_000


def sched(name):
    """data/schedule/NAME, or data/schedule/archive/YYYY-MM/NAME once the day is archived (the user, 01-01: 이전 날짜 기록은 별도 보관)."""
    p = Path("data/schedule") / name
    return p if p.exists() else Path("data/schedule/archive") / name[:7] / name


def mask(t):
    for p, r in SECRET: t = p.sub(r, t)
    return t


def short(text):
    """'done: ENV=… .venv-dh/bin/python scripts/slm_select.py A1-R2 > log' -> 'slm_select A1-R2'."""
    m = re.search(r"scripts/([\w]+)\.(?:py|sh)\s*([^>]*)", text)
    return f"{m.group(1)} {m.group(2).strip()}".strip() if m else text


def events(since=0.0):
    tl = json.loads(TL.read_text(encoding="utf-8")); year = dt.date.today().year; out = []
    for e in tl["events"]:
        if e["ts"] <= since or e["kind"] == "시작": continue
        t = dt.datetime.fromtimestamp(e["ts"]); text = short(e["text"]) if e["kind"] in ("완료", "실패", "재시작") else e["text"]
        out.append(dict(ts=e["ts"], date=t.strftime("%Y-%m-%d"), time=t.strftime("%H:%M"), kind=KIND.get(e["kind"], e["kind"]), text=mask(text)))
    return out, tl


def log(since):
    rows, _ = events(since); w = csv.writer(sys.stdout)
    if not since: w.writerow(["날짜", "시각", "구분", "내용"])
    for r in rows: w.writerow([r["date"], r["time"], r["kind"], r["text"]])
    print(json.dumps({"last_ts": max([r["ts"] for r in rows], default=since), "rows": len(rows)}), file=sys.stderr)


def changed(day, roots, suffix=None):
    lo = dt.datetime.fromisoformat(day).timestamp(); hi = lo + 86400; out = []
    for r in roots:
        for dp, dn, fn in os.walk(r):
            dn[:] = [d for d in dn if not str(Path(dp, d)).startswith(SKIP_DIRS) and d not in ("target", "__pycache__", ".git", "drive", "archive_2026-12-25")]
            for n in fn:
                p = Path(dp, n)
                if suffix and p.suffix != suffix: continue
                if SKIP.search(str(p)) or not (lo <= p.stat().st_mtime < hi) or p.stat().st_size > 60e6: continue
                out.append(p)
    return sorted(out)


def frame(day, rows):
    """Fixed section of every daily note (the user, 01-03: 연구의 의의, 연구 목적, 결과중심이 되지 않을 것, 실패이유, 향후 연구/한계점 항상 표시).
    Purpose and significance come from FRAME_SLM.md §1-§2 in short; the day's failures are its 고침/실패 rows; limits and future work are FRAME §5-§6 as they stand."""
    fr = Path("FRAME_SLM.md")
    if not fr.exists(): return []
    t = fr.read_text(encoding="utf-8"); sec = lambda n: (re.search(rf"^## {n}\..*?\n(.*?)(?=^## |\Z)", t, re.S | re.M) or [None, ""])[1].strip()
    neg = re.compile(r"나쁨|성립하지|채택하지|반대|못 미|쓸 만하지 않|멈춤|오류|실패")
    fails = [r for r in rows if r.get("kind") in ("고침", "실패") or (r.get("kind") == "판정" and neg.search(r.get("text", "")))]
    L = ["## 연구의 틀 (매일 싣는다)", "", "결과보다 물음이 먼저다. 판정은 아래 물음에 대한 증거로 읽는다. 전체와 고친 기록은 FRAME_SLM.md에 있다.", "",
         "### 연구 목적", "", sec(1), "", "### 연구의 의의", "", sec(2), "",
         "### 이날 안 된 것과 그 이유", ""]
    L += [f"- {r['time']} {r['text']}" for r in fails] or ["- 이날 기록된 실패·고침 없음. 판정 가운데 기대와 다른 것은 아래 '판정과 발견'에 있다."]
    L += ["", "### 한계 (현재)", "", sec(5), "", "### 향후 연구 (현재)", "", sec(6), ""]
    return L

def note(day, rows, tl, files, docs):
    md = OUT / day / f"연구노트_{day}.md"; d = day[5:]
    st = [s for s in tl["stages"] if (s.get("start") or "").startswith(d) or (s.get("end") or "").startswith(d)]
    L = [f"# 연구 노트 {day}", "", f"딱지본 연구의 {day} 기록이다. 시각은 서버 시각(KST)이다. 사용자 지시, 판정과 발견, 설계 변경, 실행된 작업, 실패와 고침을 시간 순서로 적었다. "
         "분석 자료와 바뀐 문서는 같은 날짜 폴더의 '분석자료', '문서'에 있다.", ""]
    plan = sched(f"{day}.md")           # the user, 01-01: the day's expected schedule (hourly) and a timeline in the daily note
    L += frame(day, rows)   # the user, 01-03: purpose, significance, failure reasons, limits and future work shown every time
    if plan.exists(): L += ["## 예상 스케줄 (그날 아침에 세운 것)", ""] + plan.read_text(encoding="utf-8").strip().splitlines() + [""]
    detail = sched(f"{day}_상세.md")    # the user, 01-01: the detailed plan goes into Drive with the daily note, every day
    if detail.exists(): L += ["## 상세 계획", ""] + [("#" + l if l.startswith("## ") else l) for l in detail.read_text(encoding="utf-8").strip().splitlines()[1:]] + [""]
    if rows:
        L += ["## 타임라인 (1시간 간격, 실제 기록)", "", "| 시간대 | 기록 |", "|---|---|"]
        for h in range(24):
            sel = [r for r in rows if int(r["time"][:2]) == h]
            L.append(f"| {h:02d}:00–{h + 1:02d}:00 | " + (" ／ ".join(f"{r['time']} [{r['kind']}] {r['text']}".replace("|", "/") for r in sel) if sel else "–") + " |")
        L += [""]
    for title, kinds in (("사용자 지시", {"사용자 지시"}), ("판정·분석·발견", {"판정", "분석", "발견", "결정", "보고"}), ("설계와 고침", {"설계", "고침", "문제"}), ("실패", {"실패"})):
        sel = [r for r in rows if r["kind"] in kinds]
        if sel: L += [f"## {title}", ""] + [f"- {r['time']} {r['text']}" for r in sel] + [""]
    runs = [r for r in rows if r["kind"] == "실행 완료"]
    if runs: L += ["## 끝난 작업", "", "| 시각 | 작업 |", "|---|---|"] + [f"| {r['time']} | {r['text']} |" for r in runs] + [""]
    if st: L += ["## 단계", "", "| 단계 | 연구 | 시작 | 끝 | 시간 |", "|---|---|---|---|---|"] + [f"| {s['title']} | {s.get('session') or ''} | {s.get('start') or ''} | {s.get('end') or ''} | {s.get('hours') or ''} |" for s in st] + [""]
    if docs: L += ["## 바뀐 문서", ""] + [f"- {p}" for p in docs] + [""]
    if files: L += ["## 분석 자료 (이날 바뀐 결과 파일)", "", f"{len(files)}개. 연구 폴더별 zip으로 묶었다.", ""] + [f"- {p} ({p.stat().st_size / 1e3:,.0f} kB)" for p in files[:200]] + ([f"- … 외 {len(files) - 200}개"] if len(files) > 200 else []) + [""]
    md.write_text(mask("\n".join(L)), encoding="utf-8")
    import paper_build; return paper_build.build(md, OUT / day)


def pack(day, files):
    """One zip per top folder under data/ (or 'runs'), split into parts below PART bytes."""
    dest = OUT / day / "분석자료"; dest.mkdir(parents=True, exist_ok=True); groups = {}
    for p in files: groups.setdefault(p.parts[1] if p.parts[0] == "data" and len(p.parts) > 2 else p.parts[0], []).append(p)
    out = []
    for g, ps in groups.items():
        z = dest / f"{g}_{day}.zip"
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            for p in ps: f.write(p)
        if z.stat().st_size <= PART: out.append(z); continue
        b = z.read_bytes(); z.unlink()
        for k in range(0, len(b), PART): q = dest / f"{z.name}.part{k // PART:02d}"; q.write_bytes(b[k:k + PART]); out.append(q)
    return out


def plan(d):
    """The day's detailed plan as its own docx (상세계획_DATE.docx) next to the note, and the note rebuilt with it."""
    import paper_build
    src = sched(f"{d}_상세.md"); (OUT / d).mkdir(parents=True, exist_ok=True)
    md = OUT / d / f"상세계획_{d}.md"; md.write_text(mask(src.read_text(encoding="utf-8")), encoding="utf-8")
    rows, tl = events(); rows = [r for r in rows if r["date"] == d]
    out = [paper_build.build(md, OUT / d), note(d, rows, tl, [], [])]
    print(json.dumps([dict(path=str(p), bytes=p.stat().st_size) for p in out], ensure_ascii=False))


def day(d):
    import shutil, paper_build
    lo = dt.datetime.fromisoformat(d).timestamp(); rows, tl = events(); rows = [r for r in rows if r["date"] == d]
    shutil.rmtree(OUT / d, ignore_errors=True); (OUT / d / "문서").mkdir(parents=True)
    files = changed(d, ["data", "runs"]); docs = [p for p in sorted(list(Path(".").glob("*.md")) + list(Path("papers").glob("*.md")) + list(Path("output").glob("*.md"))) if lo <= p.stat().st_mtime < lo + 86400]
    files = [p for p in files if p.suffix != ".md" or p.parts[0] == "data"]
    notes = note(d, rows, tl, files, docs); zips = pack(d, files)
    built = [paper_build.build(p, OUT / d / "문서") for p in docs]
    if sched(f"{d}_상세.md").exists(): plan(d)
    res = [dict(path=str(p), kind=k, bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for k, ps in (("note", [notes]), ("data", zips), ("doc", built)) for p in ps]
    print(json.dumps(res, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    if a[0] == "log": log(float(a[2]) if len(a) > 2 and a[1] == "--since" else 0.0)
    elif a[0] == "day": day(a[1])
    elif a[0] == "plan": plan(a[1])
    else: sys.exit(__doc__)
