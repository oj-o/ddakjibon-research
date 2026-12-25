"""Who is tied to whom: two open models list the characters and ties of every book, with quotations (EXPERIMENT_DH.md, question 6).
  dh_people.py pilot MODEL ID...  |  dh_people.py all     (resumes)"""
import concurrent.futures, json, sys, threading, time, urllib.error
sys.path.insert(0, "scripts")
import genre_models as gm, open_models as o, openai_study as s
from genre_types import TYPE
from dh_data import OUT, progress

RESULTS = OUT / "people.jsonl"
enum = lambda *v: {"type": "string", "enum": list(v)}
NAME = {"type": "string", "maxLength": 16}
# every option begins with a different syllable: with options sharing a beginning, Qwen wrote "아버지이다" and then chose "부부" (pilot 2)
TIE = enum("어버이와 자식", "부부", "첩과 남편", "동기간", "정혼·연인", "친척", "주인과 하인", "군신", "상관과 부하", "스승과 제자", "벗", "도움", "해침", "전쟁 상대", "기타")
PEOPLE = s.obj(people={"type": "array", "maxItems": 12, "items": s.obj(name=NAME, who={"type": "string", "maxLength": 40}, sex=enum("남", "여", "알 수 없음"), side=enum("중심인물", "돕는 편", "해치는 편", "양쪽 다 아님"))},
               ties={"type": "array", "maxItems": 18, "items": s.obj(a=NAME, b=NAME, quote=gm.Q, what={"type": "string", "maxLength": 40}, tie=TIE)})
ASK = ("먼저 이 이야기의 중요한 인물을 12명까지 중요한 순서로 적어라(people). name은 본문에 나오는 이름이나 부르는 말이고, 한 사람이 여러 이름으로 불려도 한 번만 적는다. who에는 그 인물이 누구인지 한 줄로 적는다(예: 주인공의 계모, 적국의 장수). "
       "다음으로 인물 사이의 관계를 18개까지 적어라(ties). 한 줄에 두 사람씩, a와 b에는 people에 적은 name을 그대로 쓴다. quote에는 두 사람의 관계가 드러나는 본문을 글자 그대로 15~40자 옮기고, what에는 'a는 b의 무엇이다' 또는 'a가 b를 어찌한다'는 문장을 쓰고, 마지막으로 tie에 그 문장에 맞는 종류를 고른다. "
       "tie는 다음 가운데 하나다: " + ", ".join(TIE["enum"]) + ". side는 중심인물의 자리에서 본 것으로 '중심인물', '돕는 편', '해치는 편', '양쪽 다 아님' 가운데 하나이고, 중심인물은 한두 명뿐이다.  동기간은 형제자매, 군신은 임금과 신하다. 부부는 실제로 혼인한 남녀에게만, 정혼·연인은 혼인하기 전의 남녀에게만 쓴다. 형제이면서 해치는 사이처럼 관계가 둘이면 두 줄로 적는다.")


def rows(): return [json.loads(x) for x in RESULTS.open(encoding="utf-8")] if RESULTS.exists() else []


def run(order, name, docs, show=False):
    seen = {r["doc"] for r in rows() if r["model"] == name and r["status"] == "ok"}; lock = threading.Lock(); count = [len(seen)]
    title = f"{order + 4}. 인물 관계 추출 ({o.WEIGHTS[name]})"; room = o.SETUP[name][1] - 8500

    def one(d):
        if d["record_id"] in seen and not show: return
        text, share = gm.fit(name, s.masked(s.readable(d["text"]), d["metadata"]["표제"]), room)
        for attempt in range(3):
            row = dict(model=name, doc=d["record_id"], attempt=attempt, share_read=share); began = time.time()
            try:
                reply = o.ask(name, gm.HEAD.format(gm.CUT if share < 1 else "", text, ASK), PEOPLE, 1 + 100 * attempt, 7500)
                row.update(output=json.loads(reply["choices"][0]["message"]["content"]), status="ok")
            except urllib.error.HTTPError as e: row.update(status="broken" if e.code >= 500 else "refused", error=e.read().decode(errors="replace")[:300])
            except (ValueError, TypeError, OSError, KeyError) as e: row.update(status="broken", error=repr(e)[:300])
            row["seconds"] = round(time.time() - began, 1)
            with lock:
                with RESULTS.open("a", encoding="utf-8") as out: out.write(json.dumps(row, ensure_ascii=False) + "\n")
                count[0] += row["status"] == "ok"
                if not show: progress(f"{order}-people-{name}", title, count[0], len(docs), unit="책")
            print(time.strftime("%H:%M:%S"), name, d["metadata"]["표제"], row["status"], row["seconds"], share, row.get("error", "")[:120], flush=True)
            if show: print(json.dumps(row.get("output"), ensure_ascii=False)[:5000])
            if row["status"] != "broken": break
    with concurrent.futures.ThreadPoolExecutor(2) as pool: list(pool.map(one, docs))
    if not show: progress(f"{order}-people-{name}", title, count[0], len(docs), "done" if count[0] >= len(docs) else "failed", "책")


def main():
    docs = [json.loads(x) for x in open("data/processed/documents.jsonl", encoding="utf-8")]; docs = sorted((d for d in docs if TYPE[d["record_id"][-5:]] != "X"), key=lambda d: len(d["text"]))
    if sys.argv[1] == "pilot": return run(0, sys.argv[2], [d for d in docs if d["record_id"][-5:] in sys.argv[3:]], True)
    for n, name in ((5, "gemma"), (6, "qwen")):
        p = o.serve(name)
        try: run(n, name, docs)
        finally: o.stop(p)


if __name__ == "__main__":
    main()
