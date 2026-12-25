"""Part 2 of EXPERIMENT_NARRATIVE.md: two open models read every book for telling, status, authority and values; hero motifs for the remaining types. Resumes.
  nv_read.py pilot MODEL ID...  |  nv_read.py all"""
import concurrent.futures, json, sys, threading, time, urllib.error
from pathlib import Path
import genre_models as gm, open_models as o, openai_study as s
from genre_types import TYPE
import subprocess


def progress(name, title, done, total, state="running", unit="모델"):   # same as nv_models.progress, without its numpy/torch imports
    subprocess.run(["python3", "scripts/job_progress.py", "nv-" + name, "--session", "서사 분석과 언어모델", "--title", title, "--done", str(done), "--total", str(total), "--unit", unit, "--state", state], check=False)

RESULTS = Path("data/nv/read.jsonl"); Q, enum = gm.Q, gm.enum
# the options of one question begin with different syllables (see dh_people.py)
STATUS = ("왕족·귀족·고관", "시골 양반·선비", "중인·아전·장사꾼", "농민·평민", "기생·노비·천민", "학생·신식 지식인", "해당 없음")
TELL = s.obj(opening=enum("인물의 집안 내력", "시대와 나라 이름", "장면이나 풍경 묘사", "주고받는 대화", "서술자의 말이나 교훈", "기타"), opening_quote=Q,
             order=enum("일어난 순서대로", "지난 일을 나중에 밝힘", "액자 속 이야기", "기타"), order_quote=Q,
             narrator={"type": "integer", "enum": [0, 1, 2, 3, 4]}, narrator_quote=Q,
             start=enum(*STATUS), end=enum(*STATUS), rise=enum("과거 급제", "싸움의 공", "혼인", "학업·유학", "장사·재산", "임금·관리의 은혜", "하늘의 도움", "오르지 않음"),
             closer=enum("임금·조정", "고을 원·옛 관청", "경찰·근대 재판", "집안 어른", "하늘·귀신", "주인공 자신", "이웃·친구", "돈", "풀리지 않음"), closer_quote=Q,
             value=enum("충성", "효도", "정절", "우애·의리", "자유로운 사랑", "교육·문명", "돈·성공", "복수", "신앙", "뚜렷하지 않음"), value_quote=Q)
ASK = ("이야기를 서술하는 방식과 그 안의 사회를 부호로 적어라.\n- opening: 머리말이나 광고를 빼고 본문의 첫 대목이 무엇으로 시작하는가.\n- order: 사건을 일어난 순서대로 서술하는가, 앞선 사건을 나중에 밝히는가. 나중에 밝히면 그 대목을 order_quote에 옮긴다.\n"
       "- narrator: 서술자가 독자에게 직접 말을 걸거나 인물을 평하는 정도(0 없음~4 매우 잦음).\n- start, end: 중심인물의 처음 신분과 마지막 신분.\n- rise: 중심인물의 처지가 나아지는 주된 길.\n"
       "- closer: 가장 큰 갈등을 마지막에 끝내는 힘.\n- value: 작품이 가장 내세우는 가치 하나.\n각 quote에는 근거가 되는 본문을 글자 그대로 15~40자 옮기고, 근거가 없으면 빈 문자열로 둔다.")
TELL_M = (TELL, ASK + "\n\n고를 수 있는 답은 다음뿐이다. 글자 그대로 쓴다.\n" + "\n".join(gm.options(TELL)))


def plan(d): return ["tell"] + ([] if "motif" in gm.PLAN[TYPE[d["record_id"][-5:]]] else ["motif"])


def rows(): return [json.loads(x) for x in RESULTS.open(encoding="utf-8")] if RESULTS.exists() else []


def run(n, name, docs, show=False):
    seen = {(r["doc"], r["module"]) for r in rows() if r["model"] == name and r["status"] == "ok"}; total = sum(len(plan(d)) for d in docs); count, lock, room = [0 if show else len(seen)], threading.Lock(), o.SETUP[name][1] - 6500; title = f"{n}. 서술 방식과 사회 ({o.WEIGHTS[name]})"
    def one(d):
        i = d["record_id"]; mods = [m for m in plan(d) if show or (i, m) not in seen]
        if not mods: return
        text, share = gm.fit(name, s.masked(s.readable(d["text"]), d["metadata"]["표제"]), room)
        for m in mods:
            schema, ask = TELL_M if m == "tell" else gm.MODULES[m]
            for attempt in range(3):
                began, row = time.time(), dict(model=name, doc=i, module=m, attempt=attempt, share_read=share)
                try: row.update(output=json.loads(o.ask(name, gm.HEAD.format(gm.CUT if share < 1 else "", text, ask), schema, 1 + 100 * attempt, 4000)["choices"][0]["message"]["content"]), status="ok")
                except urllib.error.HTTPError as e: row.update(status="broken" if e.code >= 500 else "refused", error=e.read().decode(errors="replace")[:300])
                except (ValueError, TypeError, OSError, KeyError) as e: row.update(status="broken", error=repr(e)[:300])
                row["seconds"] = round(time.time() - began, 1)
                with lock:
                    if show: print(d["metadata"]["표제"], json.dumps(row, ensure_ascii=False)[:1800], flush=True)
                    else:
                        with RESULTS.open("a", encoding="utf-8") as out: out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        count[0] += row["status"] == "ok"; progress(f"{n}-read-{name}", title, count[0], total, unit="건"); print(time.strftime("%H:%M:%S"), name, d["metadata"]["표제"], m, row["status"], row["seconds"], flush=True)
                if row["status"] != "broken": break
    with concurrent.futures.ThreadPoolExecutor(2) as pool: list(pool.map(one, docs))
    if not show: progress(f"{n}-read-{name}", title, count[0], total, "done" if count[0] >= total else "failed", "건")


def main():
    docs = sorted((d for d in map(json.loads, open("data/processed/documents.jsonl", encoding="utf-8")) if TYPE[d["record_id"][-5:]] != "X"), key=lambda d: len(d["text"])); pilot = sys.argv[1] == "pilot"
    for n, name in ((2, "qwen"), (3, "gemma")) if not pilot else ((0, sys.argv[2]),):
        p = o.serve(name)
        try: run(n, name, [d for d in docs if d["record_id"][-5:] in sys.argv[3:]] if pilot else docs, pilot)
        finally: o.stop(p)


if __name__ == "__main__": main()
