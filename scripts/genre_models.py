#!/usr/bin/env python3
"""Ask two open models type-specific questions about all 306 documents (EXPERIMENT_GENRES.md).

  genre_models.py pilot NAME ID...   run the tasks of a few documents and print them
  genre_models.py all                qwen, then gemma; resumes where it stopped
"""
import concurrent.futures, json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, "scripts")
import open_models as o
import openai_study as s
from genre_types import KIN, TYPE, TYPES

OUT = Path("data/genres")
RESULTS = OUT / "results.jsonl"
Q = {"type": "string", "maxLength": 90}
YES = s.obj(present={"type": "boolean"}, quote=Q)
enum = lambda *v: {"type": "string", "enum": list(v)}

DEFS = {"영웅군담": "허구의 주인공이 시련을 딛고 싸움에서 공을 세우는 일대기", "역사연의": "실제 역사 인물이나 왕조의 사건을 따라가는 이야기", "판소리계": "춘향, 심청, 흥부, 토끼와 자라, 배비장, 적벽가 이야기",
        "고전애정혼사": "옛 시대를 배경으로 남녀의 인연과 혼인이 중심인 이야기", "고전가정가문": "옛 시대를 배경으로 처첩, 계모, 형제, 가문의 갈등이나 효행이 중심인 이야기", "환상몽유신마": "꿈, 저승, 천상, 변신, 요괴가 중심인 이야기",
        "설화교훈모음": "여러 짧은 이야기나 우화, 교훈을 엮은 글", "신소설가정": "개화기 이후를 배경으로 가정 안의 갈등이 중심인 이야기", "신소설애정혼사": "개화기 이후를 배경으로 남녀의 만남과 혼인이 중심인 이야기",
        "계몽사회세태": "신교육, 나라, 종교, 부패, 풍속을 내세워 깨우치거나 비판하는 이야기", "근대연애비극": "자유연애와 그 좌절, 또는 개인의 감정을 그린 근대적 이야기", "추리범죄모험": "범죄의 수사, 복수, 모험이 중심인 이야기", "기록": "소설이 아닌 기행이나 전쟁 기록"}
DEF_CODE = dict(zip(DEFS, "HWPLFSENMCRDX"))
ERA = enum("옛 중국", "옛 한국", "개화기 이후 한국", "근대 외국", "상상 세계", "기타")
BASE = s.obj(main_type=enum(*DEFS), second_type=enum("없음", *DEFS), setting=ERA, hero=enum("남성", "여성", "남녀 함께", "집단", "동물", "없음"),
             ending=enum("행복", "불행", "섞임", "열린 결말", "해당 없음"), ending_quote=Q,
             place_from=Q, places={"type": "array", "maxItems": 8, "items": s.obj(name={"type": "string", "maxLength": 20}, quote=Q)})
BASE_ASK = ("이 글을 다음 유형 가운데 하나로 분류하라(main_type). 다른 유형의 성격도 뚜렷하면 second_type에 적고 아니면 '없음'으로 둔다.\n" + "\n".join(f"- {k}: {v}" for k, v in DEFS.items())
            + "\nsetting은 주된 시대와 공간, hero는 중심인물, ending은 중심인물의 결말이다. ending_quote에는 결말을 보여 주는 본문을 옮긴다. "
              "place_from에는 이야기가 시작되는 장소를 보여 주는 본문을, places에는 인물이 실제로 머물거나 찾아간 장소를 이야기 순서대로 8곳까지 본문의 이름과 함께 적어라.")
MOTIFS = {"noble_birth": "주인공이 높은 벼슬아치나 이름난 집안에서 태어남", "prayer_birth": "자식 없는 부모가 빌어서 얻거나 태몽, 하늘에서 내려온 내력이 있음", "gifted": "어려서부터 재주나 용모가 남다름",
          "slander": "간신이나 악인의 모함으로 집안이 화를 입음", "separation": "어려서 부모와 헤어지거나 부모를 잃음", "near_death": "죽을 고비를 넘김", "rescuer": "구해 주거나 길러 주는 사람을 만남",
          "master": "도사나 스승에게 병법이나 도술을 배움", "magic_gear": "신이한 칼, 갑옷, 말, 부채 등을 얻음", "betrothal": "배필을 만나 혼인하거나 약속함", "disguise": "여성이 남장하거나 신분을 숨김",
          "office": "과거에 급제하거나 벼슬을 얻음", "war": "외적이나 반란군과 싸우러 나감", "victory": "싸움에서 이기고 공을 세움", "reunion": "헤어진 가족이나 배필을 다시 만남", "punish": "모함한 악인을 벌함", "glory": "높은 지위에 오르고 부귀를 누리거나 하늘로 돌아감"}
SAMGUK = {"peach": "도원결의", "yellow": "황건적 토벌", "dongtak": "동탁과 여포, 초선", "hulao": "호로관 싸움", "guan_leave": "관우가 조조에게 머물다 떠나며 관문을 지나 장수를 벰", "three_visits": "삼고초려", "changban": "장판교와 조운의 아두 구출",
          "debate": "제갈량이 강동의 선비들을 설득", "redcliff": "적벽 싸움과 동남풍", "huarong": "화용도에서 관우가 조조를 놓아줌", "shu": "유비가 서촉을 얻음", "hanzhong": "한중 싸움", "guan_death": "관우의 죽음", "menghuo": "맹획을 일곱 번 잡음",
          "wuzhang": "제갈량의 죽음", "jiangwei": "강유의 북벌", "lady_hwang": "제갈량과 황씨 부인의 혼인"}
CHOHAN = {"assassin": "장량이 진시황을 노림", "shoes": "다리에서 노인에게 병서를 얻음", "qin_fall": "시황의 죽음과 거짓 조서", "deer": "조고가 사슴을 말이라 함", "uprising": "진승, 유방, 항우의 봉기", "julu": "항우가 진군을 크게 깸", "hongmen": "홍문연 잔치",
          "hanxin": "한신이 대장이 됨", "pengcheng": "팽성 싸움", "burning": "기신이 유방 대신 죽음", "gaixia": "해하 싸움과 사면초가", "yu_ji": "우미인의 죽음", "xiang_death": "항우의 죽음", "hanxin_death": "한신의 죽음"}
checklist = lambda keys: s.obj(**{k: YES for k in keys})
ask_list = lambda keys, what: (f"다음 {what}마다 본문에 실제로 그려지면 present를 true로 하고, quote에 그 장면이 처음 나오는 본문을 글자 그대로 15~40자 옮겨라. 말로만 스치듯 언급되거나 없으면 false와 빈 문자열로 둔다.\n"
                               + "\n".join(f"- {k}: {v}" for k, v in keys.items()))
HARM = s.obj(has_conflict={"type": "boolean"},
             perpetrator=enum("계모", "처", "첩", "시어머니·시누이", "형제·동서", "친부모", "남편·애인", "친척", "하인", "집 밖의 사람", "없음"),
             victim=enum("전실 자식", "처", "첩", "며느리", "형제", "자식", "연인", "주인공 남성", "집안 전체", "없음"),
             motive=enum("재산", "애정·질투", "후사·적통", "신분·체면", "권력", "탐욕이 아닌 오해", "기타", "없음"),
             means=enum("거짓말·이간", "정절 모함", "위조 편지·문서", "독살·살해 시도", "청부 살해", "납치·팔아넘김", "내쫓음", "재물 강탈", "폭력·학대", "기타", "없음"),
             helper=enum("하인·유모", "친척·친구", "낯선 사람", "승려·도사", "관리·경찰·법관", "외국인", "귀신·꿈·하늘", "본인", "없음"),
             solver=enum("관청·재판", "가장의 깨달음", "피해자 본인", "자식·배우자의 활약", "자백·뉘우침", "우연한 만남", "초자연", "풀리지 않음", "없음"),
             fate=enum("처형·살해", "옥살이·유배", "병사·자살", "내쫓김", "용서·개과", "벌받지 않음", "없음"),
             perpetrator_quote=Q, means_quote=Q, solver_quote=Q, fate_quote=Q)
HARM_ASK = "이야기에서 가장 큰 해코지 하나를 골라 부호로 적어라. 누가(perpetrator) 누구를(victim, 가해자 쪽에서 본 관계) 왜(motive) 어떤 수단으로(means) 해치는가, 피해자를 처음 돕는 이는 누구인가(helper), 무엇으로 풀리는가(solver), 가해자는 어떻게 되는가(fate). 해코지가 없으면 has_conflict를 false로 하고 모두 '없음'으로 둔다. 각 quote에는 근거가 되는 본문을 글자 그대로 15~40자 옮겨라."
LOVE = s.obj(has_love={"type": "boolean"}, meeting=enum("부모의 정혼", "우연히 보고 반함", "기생과 손님", "은인·구조", "학교·모임·편지", "꿈·하늘의 인연", "중매", "기타", "없음"),
             obstacle=enum("부모의 반대", "권력자의 강요", "다른 구혼자의 흉계", "신분 차이", "가난·돈", "전쟁·재난", "간신의 모함", "이미 있는 배우자", "변심", "계모·친척의 방해", "기타", "없음"),
             chooser=enum("당사자", "부모·집안", "하늘·운명", "임금·관청", "없음"), medium=enum("신물", "시·글", "편지", "사람의 말 심부름", "전보·전화·신문", "거문고 등 음악", "없음"),
             outcome=enum("한 사람과 혼인", "여러 배필과 혼인", "헤어짐", "죽음·정사", "재혼·새 짝", "미정", "없음"), agency={"type": "integer", "enum": [0, 1, 2, 3, 4]}, obstacle_quote=Q, chooser_quote=Q, outcome_quote=Q)
LOVE_ASK = "중심이 되는 남녀 관계 하나를 부호로 적어라. 어떻게 만나는가(meeting), 가장 큰 장애(obstacle), 누가 짝을 정하는가(chooser), 마음을 전하는 매개(medium), 결말(outcome). agency는 여성이 스스로 결정하고 움직이는 정도(0 전혀 없음~4 이야기를 이끎)다. 남녀 관계가 없으면 has_love를 false로 하고 '없음'과 0으로 둔다. quote에는 근거가 되는 본문을 글자 그대로 15~40자 옮겨라."
WORLD = s.obj(frame=enum("꿈에 들어갔다 깸", "저승에 다녀옴", "하늘에서 내려왔다 돌아감", "변신했다 본모습을 찾음", "요괴나 도술의 세계를 여행함", "현실만 나옴", "기타"),
              crossings={"type": "array", "maxItems": 8, "items": s.obj(kind=enum("꿈에 듦", "꿈에서 깸", "저승에 감", "저승에서 돌아옴", "하늘에서 내려옴", "하늘로 올라감", "용궁·바다 세계에 감", "변신", "본모습을 찾음"), quote=Q)})
WORLD_ASK = "이 이야기에서 현실과 다른 세계가 어떻게 짜였는지 적어라. frame은 전체 틀이고, crossings에는 인물이 세계나 모습의 경계를 넘는 장면을 본문 순서대로 8개까지 적어라. quote에는 그 장면의 본문을 글자 그대로 15~40자 옮겨라."
TALES = s.obj(stories={"type": "array", "maxItems": 40, "items": s.obj(title={"type": "string", "maxLength": 30}, first_words=Q, gist={"type": "string", "maxLength": 60}, kind=enum("효행", "정절·열녀", "보은", "악행의 벌", "우애·의리", "지혜·재치", "웃음·풍자", "동물 우화", "신이·귀신", "연애", "논설·지식", "기타"))})
TALES_ASK = "이 글에 실린 이야기나 글을 순서대로 모두 나누어 적어라(40개까지). 한 편으로 이어지는 작품이면 하나만 적는다. title은 본문의 제목이나 짧은 설명, first_words에는 그 이야기가 시작되는 본문을 글자 그대로 15~40자, gist에는 줄거리를 한 줄로, kind에는 가장 가까운 갈래를 적어라."
TOPICS = {"women_school": "여성 교육", "study_abroad": "유학과 신학문", "free_marriage": "자유로운 혼인, 조혼 비판", "superstition": "미신 타파", "status": "신분 차별 비판", "nation": "나라의 독립과 문명", "corruption": "관리의 부패 비판", "christianity": "기독교", "hygiene": "위생과 의학", "money": "돈과 산업, 저축"}
TOPIC_ASK = "다음 의제마다 이 글이 내세우는 정도를 0(없음)~4(중심 주장)로 채점하고, 1점 이상이면 quote에 본문을 글자 그대로 15~40자 옮겨라. voice에는 그 주장이 주로 어디에서 나오는지 적어라.\n" + "\n".join(f"- {k}: {v}" for k, v in TOPICS.items())
TOPIC = s.obj(voice=enum("서술자의 말", "인물의 연설·토론", "인물의 대화", "사건의 결과", "주장 없음"), **{k: s.obj(score={"type": "integer", "enum": [0, 1, 2, 3, 4]}, quote=Q) for k in TOPICS})
MODULES = {"base": (BASE, BASE_ASK), "motif": (checklist(MOTIFS), ask_list(MOTIFS, "화소")), "samguk": (checklist(SAMGUK), ask_list(SAMGUK, "사건")), "chohan": (checklist(CHOHAN), ask_list(CHOHAN, "사건")),
           "harm": (HARM, HARM_ASK), "love": (LOVE, LOVE_ASK), "world": (WORLD, WORLD_ASK), "tales": (TALES, TALES_ASK), "topic": (TOPIC, TOPIC_ASK)}


def options(schema, path=""):
    """The allowed answers, spelled out. A served model does not see the schema: without this list Qwen's free answer was forced onto
    whichever option began alike (first run, stopped 2026-12-18; see EXPERIMENT_GENRES.md)."""
    if "enum" in schema and isinstance(schema["enum"][0], str):
        return [f"- {path}: " + " / ".join(schema["enum"])]
    if schema.get("type") == "array":
        return options(schema["items"], path)
    return [x for k, v in schema.get("properties", {}).items() for x in options(v, f"{path}.{k}" if path else k)]


MODULES = {k: (v, ask + ("\n\n고를 수 있는 답은 다음뿐이다. 글자 그대로 쓴다.\n" + "\n".join(o_) if (o_ := options(v)) else "")) for k, (v, ask) in MODULES.items()}
PLAN = {"H": ["motif", "love"], "W": ["motif"], "P": ["harm", "love"], "L": ["motif", "harm", "love"], "F": ["motif", "harm", "love"], "S": ["motif", "world"], "E": ["tales"],
        "N": ["harm", "love", "topic"], "M": ["harm", "love", "topic"], "C": ["harm", "topic"], "R": ["harm", "love", "topic"], "D": ["harm"], "X": []}
HEAD = ("다음은 1910~30년대 한국에서 나온 책 한 권의 본문이다. 옛 표기를 그대로 읽고, 본문에 실제로 있는 내용만으로 판단하라. 작품에 대한 외부 지식은 쓰지 마라.{}\n\n<본문>\n{}\n</본문>\n\n{}")
CUT = " 너무 길어 가운데를 덜어 냈다."


def plan(d):
    i = d["record_id"][-5:]
    extra = {"삼국지 계열": ["samguk"], "초한지 계열": ["chohan"]}.get(KIN.get(i), [])
    return ["base"] + PLAN[TYPE[i]] + extra


def tokens(name, text):
    body = json.dumps({"model": name, "prompt": text}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{o.PORT}/tokenize", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as r:
        return json.load(r)["count"]


def fit(name, text, room):
    n = tokens(name, text)
    if n <= room:
        return text, 1.0
    keep = int(len(text) * room / n * .98)
    return text[:keep // 2] + "\n(중략)\n" + text[-(keep - keep // 2):], round(keep / len(text), 3)


def rows():
    return [json.loads(x) for x in RESULTS.open(encoding="utf-8")] if RESULTS.exists() else []


def publish(order, name, done, total, state="running", title=None):
    subprocess.run(["python3", "scripts/job_progress.py", f"genre-{order}-{name}", "--session", "딱지본 유형·관계 학습", "--title", title or f"{order + 4}. 유형별 질문 ({o.WEIGHTS[name]})",
                    "--unit", "건", "--done", str(done), "--total", str(total), "--state", state], check=False)


def run(order, name, docs, show=False):
    seen = {(r["doc"], r["module"]) for r in rows() if r["model"] == name and r["status"] == "ok"}
    total = sum(len(plan(d)) for d in docs)
    count, lock, room = [0 if show else len(seen)], threading.Lock(), o.SETUP[name][1] - 6500
    publish(order, name, count[0], total)

    def one(d):
        i, mods = d["record_id"], plan(d)
        if all((i, m) in seen for m in mods):
            return
        text, share = fit(name, s.masked(s.readable(d["text"]), d["metadata"]["표제"]), room)
        for m in mods:
            if (i, m) in seen:
                continue
            schema, ask = MODULES[m]
            for attempt in range(3):
                began, row = time.time(), {"model": name, "doc": i, "module": m, "attempt": attempt, "share_read": share}
                try:
                    reply = o.ask(name, HEAD.format(CUT if share < 1 else "", text, ask), schema, 1 + 100 * attempt, 5500)
                    row.update(usage=reply["usage"], finish=reply["choices"][0]["finish_reason"], output=json.loads(reply["choices"][0]["message"]["content"]), status="ok")
                except urllib.error.HTTPError as error:
                    row.update(status="broken" if error.code >= 500 else "refused", error=error.read().decode(errors="replace")[:400])
                except (ValueError, TypeError, OSError) as error:
                    row.update(status="broken", error=repr(error)[:300])
                row["seconds"] = round(time.time() - began, 1)
                with lock:
                    with RESULTS.open("a", encoding="utf-8") as out:
                        out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    if row["status"] == "ok":
                        count[0] += 1
                        publish(order, name, count[0], total)
                print(time.strftime("%H:%M:%S"), name, i[-5:], d["metadata"]["표제"], m, row["status"], row["seconds"], share, row.get("error", "")[:160], flush=True)
                if show:
                    print(json.dumps(row.get("output"), ensure_ascii=False)[:2500])
                if row["status"] != "broken":
                    break

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(one, docs))
    if not show:
        publish(order, name, count[0], total, "done" if count[0] >= total else "failed")


LISTS = {"motif": MOTIFS, "samguk": SAMGUK, "chohan": CHOHAN}


def claims(docs):
    """Every located 'present' of both models, plus decoys: the same passages under a statement another passage was quoted for."""
    import random
    from genre_reuse import find, flat
    text = {d["record_id"]: s.masked(s.readable(d["text"]), d["metadata"]["표제"]) for d in docs}
    out = {"qwen": [], "gemma": []}
    for r in rows():
        if r["status"] != "ok" or r["module"] not in LISTS:
            continue
        key, where = flat(text[r["doc"]], places=True, ready=True)
        found = []
        for k, v in r["output"].items():
            if v["present"] and (hit := find(v["quote"], key)):
                i = where[hit[0]]
                found.append((k, text[r["doc"]][max(0, i - 200):i + 260], round(hit[0] / len(key), 4)))
        rng = random.Random(r["doc"] + r["module"] + r["model"])
        items = [(k, k, p, at) for k, p, at in found]
        if len(found) >= 4:
            for k, p, at in rng.sample(found, 2):  # decoys: a statement the model itself called absent or placed far away
                far = [j for j in r["output"] if j not in {f[0] for f in found}] or [f[0] for f in found if abs(f[2] - at) > .2]
                if far:
                    items.append((k, rng.choice(far), p, at))
        rng.shuffle(items)
        if items:
            out["gemma" if r["model"] == "qwen" else "qwen"].append((r, items))
    return out


def verify(order, name, docs):
    done = {(r["doc"], r["module"]) for r in rows() if r["model"] == name and r["status"] == "ok"}
    todo = claims(docs)[name]
    count, lock = [0], threading.Lock()

    def one(job):
        r, items = job
        module = "check-" + r["module"]
        if (r["doc"], module) not in done:
            schema = s.obj(answers={"type": "array", "minItems": len(items), "maxItems": len(items), "items": s.obj(number=s.NUM, shown={"type": "boolean"})})
            ask = ("옛 소설에서 뽑은 대목마다 진술이 붙어 있다. 그 대목에 진술한 내용이 실제로 그려져 있거나 분명히 드러나면 true, 아니면 false로 답하라. 대목에 없는 내용을 짐작으로 채우지 마라. 틀린 진술도 섞여 있다.\n\n"
                   + "\n\n".join(f"{n}. 진술: {LISTS[r['module']][claim]}\n대목: {p}" for n, (_, claim, p, _) in enumerate(items, 1)))
            try:
                reply = o.ask(name, ask, schema, 1, 2000)
                answers = {a["number"]: a["shown"] for a in json.loads(reply["choices"][0]["message"]["content"])["answers"]}
                row = dict(model=name, of=r["model"], doc=r["doc"], module=module, status="ok",
                           output=[dict(key=k, claim=c, at=at, shown=answers.get(n)) for n, (k, c, _, at) in enumerate(items, 1)])
            except (ValueError, TypeError, OSError, KeyError) as error:
                row = dict(model=name, of=r["model"], doc=r["doc"], module=module, status="broken", error=repr(error)[:300])
            with lock, RESULTS.open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        with lock:
            count[0] += 1
            publish(order, name, count[0], len(todo), title=f"{order + 4}. 근거 재판정 ({o.WEIGHTS[name]})")

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        list(pool.map(one, todo))
    publish(order, name, count[0], len(todo), "done", title=f"{order + 4}. 근거 재판정 ({o.WEIGHTS[name]})")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = [json.loads(x) for x in open("data/processed/documents.jsonl", encoding="utf-8")]
    docs.sort(key=lambda d: len(d["text"]))
    if sys.argv[1] == "count":
        print(sum(len(plan(d)) for d in docs))
        return
    if sys.argv[1] == "pilot":
        steps = [(1, sys.argv[2], lambda n, name: run(n, name, [d for d in docs if d["record_id"][-5:] in sys.argv[3:]], True))]
    else:
        ask, check = (lambda n, name: run(n, name, docs)), (lambda n, name: verify(n, name, docs))
        steps = [(1, "qwen", ask), (2, "gemma", ask), (3, "gemma", check), (4, "qwen", check)]
        for n, name, step in steps:
            publish(n, name, 0, 982, "pending", title=None if n < 3 else f"{n + 4}. 근거 재판정 ({o.WEIGHTS[name]})")
    process = served = None
    try:
        for n, name, step in steps:
            if served != name:
                if process:
                    o.stop(process)
                process, served = o.serve(name), name
            step(n, name)
    finally:
        if process:
            o.stop(process)


if __name__ == "__main__":
    main()
