"""Control of the two server queues (data/queue.txt = GPU, data/queue_cpu.txt = CPU) for the control web page and the shell.
Only fixed operations, no free commands: pause / resume, stop the running job, skip / unskip / retry / move a line, add a preset line,
and a message to the Claude session (inbox). Every operation is logged to data/control.log. The managers are scripts/run_queue_named.sh.
Shell: python3 scripts/queue_ctl.py status | pause gpu | resume gpu | stop gpu | skip gpu N | unskip gpu N | retry gpu N | up gpu N | down gpu N"""
import json, os, re, signal, sys, threading, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUES = {"gpu": ROOT / "data/queue.txt", "cpu": ROOT / "data/queue_cpu.txt"}
LOG = ROOT / "data/control.log"
MARKS = ("ok", "failed", "skipped", "stopped")
PRESETS = {   # name -> (label, queue, line); the line gets a tag so it can be queued more than once
    "slm_decide": ("A단계 판정 다시", "gpu", ".venv-dh/bin/python scripts/slm_decide.py > data/slm/decide-web.log 2>&1"),
    "slm_loser": ("패자 원인 분석 다시", "gpu", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv-dh/bin/python scripts/slm_loser.py > data/slm/loser-web.log 2>&1"),
    "timeline": ("타임라인 다시 만들기", "cpu", ".venv-dh/bin/python scripts/timeline.py > data/timeline/web.log 2>&1 && .venv-dh/bin/python scripts/timeline_page.py >> data/timeline/web.log 2>&1"),
}
_lock = threading.Lock()


def base(q): return Path(str(QUEUES[q])[:-4])


def log(action, detail=""):
    with LOG.open("a", encoding="utf-8") as f: f.write(f"{datetime.now():%F %T}\t{action}\t{detail}\n")


def marks(q):
    out = {}
    p = base(q).with_suffix(".done")
    if p.exists():
        for l in p.read_text(encoding="utf-8").splitlines():
            m, _, line = l.partition(" ")
            if m in MARKS: out[line] = m          # the last mark of a line counts
    return out


def alive(pid):
    try: os.kill(pid, 0); return True
    except (OSError, ValueError): return False


def current(q):
    p = base(q).with_suffix(".current")
    try:
        pid, start, line = p.read_text(encoding="utf-8").rstrip("\n").split("\t", 2); pid, start = int(pid), int(start)
        return dict(pid=pid, start=start, line=line) if alive(pid) else None
    except (OSError, ValueError): pass
    # an older manager writes no .current: the last "start" in its log with no end after it
    last = None
    for l in tail(base(q).with_suffix(".log"), 40):
        m = re.match(r"(\S+ \S+) start \(try \d+\): (.*)$", l)
        if m: last = (m.group(1), m.group(2))
        elif last and (l.endswith(last[1]) or "queue started" in l): last = None
    if last and last[1] not in marks(q):
        return dict(pid=None, start=int(datetime.strptime(last[0], "%Y-%m-%d %H:%M:%S").timestamp()), line=last[1])
    return None


def label(line):
    m = re.search(r"scripts/([\w.]+?)\.(?:py|sh)((?:\s+[^\s>]+)*)", line)
    if not m: return line[:60]
    return (m.group(1) + " " + " ".join(a for a in m.group(2).split() if not a.startswith("data/"))).strip()


def log_of(line):
    m = re.search(r">\s*(\S+\.log)", line); return ROOT / m.group(1) if m else None


def tail(path, n=3):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); size = f.tell(); f.seek(max(0, size - 8000)); text = f.read().decode(errors="replace")
        lines = [re.sub(r".*\r", "", l).strip() for l in text.splitlines()]; lines = [l for l in lines if l and "Loading weights" not in l and "Warning" not in l]
        return lines[-n:]
    except OSError: return []


def lines(q):
    raw = QUEUES[q].read_text(encoding="utf-8").splitlines() if QUEUES[q].exists() else []
    return [(i, l) for i, l in enumerate(raw) if l.strip() and not l.lstrip().startswith("#")]


def status(q):
    mk = marks(q); cur = current(q); rows = []; base_ = base(q)
    for i, l in lines(q):
        state = mk.get(l) or ("running" if cur and cur["line"] == l else "waiting"); rows.append(dict(n=i, line=l, label=label(l), state=state))
    runner = None
    try: runner = int((base_.parent / (base_.name + ".runner.pid")).read_text())
    except (OSError, ValueError): pass
    out = dict(queue=q, paused=base_.with_suffix(".pause").exists(), manager_alive=bool(runner and alive(runner)), rows=rows, waiting=sum(r["state"] == "waiting" for r in rows))
    if cur:
        out["current"] = dict(label=label(cur["line"]), seconds=int(time.time() - cur["start"]), log=tail(log_of(cur["line"])) if log_of(cur["line"]) else [])
    out["log"] = tail(base_.with_suffix(".log"), 6); return out


def _rewrite(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)


def _line(q, n):
    for i, l in lines(q):
        if i == n: return l
    raise ValueError("no such line")


def pause(q): base(q).with_suffix(".pause").touch(); log("pause", q); return "일시정지: 지금 작업은 끝까지 하고, 다음 작업은 시작하지 않습니다."


def resume(q): base(q).with_suffix(".pause").unlink(missing_ok=True); log("resume", q); return "재개했습니다."


def stop(q):
    cur = current(q)
    if not cur: return "돌고 있는 작업이 없습니다."
    if cur["pid"] is None: return "이 작업은 예전 실행기가 돌리고 있어 중지할 수 없습니다(실행기 교체 뒤부터 됩니다)."
    base(q).with_suffix(".stop").touch()
    try: os.killpg(cur["pid"], signal.SIGTERM)
    except OSError: pass

    def hard():
        time.sleep(60)
        try: os.killpg(cur["pid"], signal.SIGKILL)
        except OSError: pass
    threading.Thread(target=hard, daemon=True).start(); log("stop", f"{q}\t{cur['line']}"); return f"중지 신호를 보냈습니다: {label(cur['line'])} (다시 시도하지 않음, 표시는 stopped)"


def mark(q, n, what):
    with _lock:
        l = _line(q, n); mk = marks(q); cur = current(q)
        if what == "skip":
            if mk.get(l) or (cur and cur["line"] == l): raise ValueError("대기 중인 줄만 건너뛸 수 있습니다")
            with base(q).with_suffix(".done").open("a", encoding="utf-8") as f: f.write(f"skipped {l}\n")
        else:   # unskip (skipped) or retry (failed / stopped): drop the line's marks so it runs again
            want = {"unskip": ("skipped",), "retry": ("failed", "stopped")}[what]
            if mk.get(l) not in want: raise ValueError("이 줄에는 할 수 없습니다")
            p = base(q).with_suffix(".done"); keep = [x for x in p.read_text(encoding="utf-8").splitlines() if x.partition(" ")[2] != l]
            _rewrite(p, "\n".join(keep) + "\n")
        log(what, f"{q}\t{l}"); return {"skip": "건너뜁니다.", "unskip": "되살렸습니다.", "retry": "다시 실행하도록 표시를 지웠습니다."}[what] + f" ({label(l)})"


def move(q, n, d):
    with _lock:
        raw = QUEUES[q].read_text(encoding="utf-8").split("\n"); mk = marks(q); cur = current(q)
        wait = [i for i, l in enumerate(raw) if l.strip() and not l.lstrip().startswith("#") and not mk.get(l) and not (cur and cur["line"] == l)]
        if n not in wait: raise ValueError("대기 중인 줄만 옮길 수 있습니다")
        k = wait.index(n) + (-1 if d == "up" else 1)
        if not 0 <= k < len(wait): raise ValueError("더 옮길 수 없습니다")
        m = wait[k]; raw[n], raw[m] = raw[m], raw[n]; _rewrite(QUEUES[q], "\n".join(raw)); log("move-" + d, f"{q}\t{raw[m]}"); return "옮겼습니다."


def add(name):
    lab, q, line = PRESETS[name]; tagged = f"{line}  # web {datetime.now():%m%d-%H%M%S}"
    with _lock, QUEUES[q].open("a", encoding="utf-8") as f: f.write(("\n" if not QUEUES[q].read_text().endswith("\n") else "") + tagged + "\n")
    log("add", f"{q}\t{tagged}"); return f"대기열 끝에 넣었습니다: {lab}"


def recent(n=12):
    try: return LOG.read_text(encoding="utf-8").splitlines()[-n:]
    except OSError: return []


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] == "status": print(json.dumps({q: {k: v for k, v in status(q).items() if k != "rows"} for q in QUEUES}, ensure_ascii=False, indent=1))
    elif a[0] in ("pause", "resume", "stop"): print(globals()[a[0]](a[1]))
    elif a[0] in ("skip", "unskip", "retry"): print(mark(a[1], int(a[2]), a[0]))
    elif a[0] in ("up", "down"): print(move(a[1], int(a[2]), a[0]))
