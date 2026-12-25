"""One line for the whole study on the monitoring page: stages weighted by minutes, remaining time from measured speed where a stage is running."""
import json, os, time
from pathlib import Path
F = Path.home() / ".local/state/job-monitor"
# expected minutes of each stage; finished ones as measured, the rest reckoned on 12-19 from the speed of the earlier stages
PLAN = {"dh-1-embed": 1, "dh-2-learn": 8, "dh-3-map": 1, "dh-4-neural": 115, "genre-1-qwen": 268, "genre-2-gemma": 1060, "genre-3-gemma": 45, "genre-4-qwen": 25, "dh-5-people-gemma": 660, "dh-6-people-qwen": 330}
NAMES = {"genre-1-qwen": "5. 유형별 질문 (Qwen3.8-27B)", "genre-2-gemma": "6. 유형별 질문 (Gemma-4-31B)", "genre-3-gemma": "7. 근거 재판정 (Gemma-4-31B)", "genre-4-qwen": "8. 근거 재판정 (Qwen3.8-27B)",
         "dh-5-people-gemma": "9. 인물 관계 추출 (Gemma-4-31B)", "dh-6-people-qwen": "10. 인물 관계 추출 (Qwen3.8-27B)"}


def span(m): return f"{m / 60:.1f}시간".replace(".0시간", "시간") if m >= 90 else f"{m:.0f}분"


while True:
    left = 0.0
    for k, (name, minutes) in enumerate(PLAN.items()):
        try: d = json.loads((F / f"{name}.json").read_text())
        except (OSError, ValueError): left += minutes; continue
        part = 1 if d["state"] == "done" else min(1, d["done"] / d["total"]); rest = minutes * (1 - part)
        if d["state"] == "running" and part > .15 and d.get("seconds_left"): rest = (rest + max(0, d["seconds_left"] - (time.time() - d["updated"])) / 60) / 2
        if d["state"] == "pending":       # what is still to come: its place in the line, expected length and start
            d.update(session="딱지본 유형·관계 학습", title=NAMES.get(name, d["title"]), started=1e11 + k, updated=time.time(), expect=f"대기 · {span(minutes)} 예상 · {time.strftime('%d일 %H:%M', time.localtime(time.time() + left * 60))}쯤 시작")
            q = F / f"{name}.eta"; q.write_text(json.dumps(d, ensure_ascii=False)); os.replace(q, F / f"{name}.json")
        left += rest
    total = sum(PLAN.values()); now = time.time(); finished = left < .01
    out = dict(session="딱지본 유형·관계 학습", title="전체 (유형별 질문과 인물 관계 포함, 추정)", unit="분 분량", done=round(max(0, total - left)), total=total, state="done" if finished else "running", started=1.0, updated=now, first_done=0, seconds_left=left * 60)
    t = F / "dh-0-all.tmp"; t.write_text(json.dumps(out, ensure_ascii=False)); os.replace(t, F / "dh-0-all.json")
    if finished: break
    time.sleep(30)
