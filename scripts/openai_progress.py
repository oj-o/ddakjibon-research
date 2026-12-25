"""Progress of scripts/openai_study.py for the monitoring page. Reads its result file only."""
import json
import time
from collections import Counter, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data/openai/results.jsonl"
BUDGET, WORKERS = 500.0, 32  # the whole credit
OVERCOUNT = 10.32  # ledger minus the account page (10.90 USD left) on 2026-12-16
MAIN_CAP = 480.0  # the main study stopped here; scripts/openai_followup.py used the rest
# name, calls, seconds per call (assumed until the stage's own speed is measured)
STAGES = [("서사 구조 분석", 612, 40), ("독해 문항 만들기", 19, 70), ("독해 문항 풀기", 1197, 6),
          ("옛한글 판독", 2448, 18), ("채점 신뢰도 검증", 612, 40), ("판독 확대", 3600, 18)]
ASTRA, TERRA = "gpt-6.3-astra", "gpt-6.1-terra"


class Tracker:
    def __init__(self):
        self.offset, self.spent, self.problems = 0, 0.0, 0
        self.count, self.cost = Counter(), Counter()
        self.history = deque()  # (time, completed calls per stage)

    def stage_of(self, row):
        kind = row["id"].split("/")[0]
        if kind == "annotate_repeat" or (kind == "annotate" and row["model"] == TERRA):
            return 4
        if kind == "read":
            return 5 if row["model"] == ASTRA and self.count["base_astra"] >= 612 else 3
        return {"annotate": 0, "quiz_make": 1, "quiz_open": 2, "quiz_blind": 2}.get(kind)

    def refresh(self):
        if FILE.exists():
            with FILE.open("rb") as source:
                source.seek(self.offset)
                for line in source:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    row = json.loads(line)
                    self.spent += row["cost"]
                    if row["status"] != "completed":
                        self.problems += 1
                        continue
                    stage = self.stage_of(row)
                    if stage is None:
                        continue
                    if stage == 3 and row["model"] == ASTRA:
                        self.count["base_astra"] += 1
                    self.count[stage] += 1
                    self.cost[stage] += row["cost"]
        now = time.time()
        self.history.append((now, dict(self.count)))
        while now - self.history[0][0] > 600:
            self.history.popleft()


TRACKER = Tracker()


def running():
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if b"openai_study.py\0run" in path.read_bytes():
                return True
        except OSError:
            pass
    return False


def session(clock, when):
    """Same shape as the other sessions on the page, or None before the study starts."""
    if not FILE.exists():
        return None
    t = TRACKER
    t.refresh()
    alive = running()
    # The last stage fills whatever budget is left, so its size follows from the prices seen so far.
    ahead = sum(max(0, calls - t.count[i]) * (t.cost[i] / t.count[i] if t.count[i] else guess)
                for i, ((_, calls, _), guess) in enumerate(zip(STAGES[:5], (0.29, 0.54, 0.004, 0.017, 0.1))))
    page = t.cost[5] / t.count[5] if t.count[5] else 0.047
    extra = min(3600, t.count[5] + max(0, int((BUDGET - t.spent - ahead) / page)))
    totals = [calls for _, calls, _ in STAGES[:5]] + [extra]
    began, old = t.history[0]
    span = t.history[-1][0] - began
    stages, seconds, weight, earned = [], 0.0, 0.0, 0.0
    first = next((i for i, n in enumerate(totals) if t.count[i] < n), None)
    for i, (name, _, guess) in enumerate(STAGES):
        done, total = t.count[i], totals[i]
        moved = done - old.get(i, 0)
        # Trust the measured speed only for the current stage and after enough calls.
        pace = span / moved if i == first and span > 60 and moved >= 8 else guess / WORKERS
        left = max(0, total - done) * pace
        seconds += left
        weight += total * guess
        earned += min(done, total) * guess
        stages.append({"name": name, "count": f"{done:,}/{total:,}건", "percent": 100 * min(1, done / total) if total else 100.0,
                       "done": done >= total, "current": alive and i == first, "bad": False,
                       "left": "완료" if done >= total else f"남은 {clock(left / 60)}"})
    percent = 100 * earned / weight
    finished = not alive and t.spent > MAIN_CAP - 3
    if finished:
        percent = 100.0
        note, short = "완료 · API 연결을 끊었고 더 쓰지 않습니다", "완료"
        for s in stages:
            s.update(done=True, left="완료", percent=100.0, count=s["count"].split("/")[0] + "건")
    elif alive:
        note = f"실행 중 · 남은 시간 약 {clock(seconds / 60)} (예상 완료 {when(time.time() + seconds)})"
        short = f"{percent:.1f}% · {clock(seconds / 60)} 남음"
    else:
        note, short = "멈춤: 서버 확인이 필요합니다", "멈춤"
    if t.problems:
        note += f" · 실패한 호출 {t.problems}건"
    return {"id": "openai", "name": "OpenAI API 연구", "percent": percent, "note": note, "short": short,
            "scope": f"전체 진행률 (추정) · 크레딧 ${t.spent - OVERCOUNT if finished else t.spent:,.2f} / ${BUDGET:,.0f} 사용",
            "bad": not alive and not finished, "stages": stages}
