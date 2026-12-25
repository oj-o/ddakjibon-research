#!/usr/bin/env python3
"""Follow-up API tasks (EXPERIMENT_FOLLOWUP.md, A-C). Shares the ledger, cap and runner of openai_study.py.

  openai_followup.py plan
  openai_followup.py run --budget 499.5 --workers 24
"""
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import openai_study as s
from openai_study import ASTRA, NUM, SOL, TEXT, obj, task

ITEMS = ("enigma_driven", "investigation", "clue_reasoning", "culprit_concealment", "misdirection")
KOREAN = Path("data/openai/reading/신소셜도리원.txt")
RUIKO = Path("data/external/ndl/962924.txt")
ENGLISH = Path("data/external/gutenberg/within_an_inch.txt")

DETAILS = obj(details={"type": "array", "items": obj(chapter=NUM, detail=TEXT, quote=TEXT)})
MAKE_DETAILS = ("다음은 1913년 번안 소설의 전문이다. 이 작품이 어느 외국어본을 옮긴 것인지 알아보려 한다. 다른 판본과 대조해 맞고 틀림을 가릴 수 있는 "
                "구체적 세부 40개를 뽑아라. 나이, 요일, 시각, 햇수, 물건, 장소의 종류, 인물의 직업과 관계, 사건의 순서, 특이한 말이나 몸짓 같은 것이 좋다. "
                "16개 장에서 고루 뽑되 장마다 1개 이상 넣어라. detail은 고유명사 대신 '피해자인 귀족', '그 부인', '용의자', '용의자의 약혼녀'처럼 역할로 적은 "
                "현대 한국어 한 문장이고, 한 문장에 사실 하나만 담는다. quote는 본문을 글자 그대로 옮긴 10~40자다.\n\n<본문>\n{}\n</본문>")
VERDICTS = obj(
    details={"type": "array", "items": obj(number=NUM, verdict={"type": "string", "enum": ["일치", "다름", "없음"]}, quote=TEXT, note=TEXT)},
    chapters={"type": "array", "items": obj(chapter=NUM, position=TEXT, quote=TEXT, similarity={"type": "integer", "enum": [0, 1, 2, 3, 4]}, note=TEXT)},
    missing={"type": "array", "items": obj(position=TEXT, scene=TEXT)})
COMPARE = ("한국 번안 소설(1913)과 {name}을 대조한다. 두 작품은 같은 이야기의 다른 판본으로 알려져 있고 고유명사는 서로 다르다.\n"
           "1) details: 아래 세부 목록의 번호마다 대조본이 그 사실과 같으면 '일치', 같은 대목이 있으나 내용이 다르면 '다름', 그런 대목이 없으면 '없음'으로 판정하라. "
           "일치와 다름이면 quote에 대조본 원문을 글자 그대로 10~40자 옮기고, 없음이면 빈 문자열로 둔다. note에는 다를 때 무엇이 다른지 짧게 적는다.\n"
           "2) chapters: 한국본 1~16장마다 대조본의 해당 위치({where})와 시작 부분의 원문 인용, 전개가 얼마나 같은지(0 해당 없음 ~ 4 거의 그대로)를 적어라.\n"
           "3) missing: 대조본에서 한국본이 끝나는 대목 이전에 있으나 한국본에 없는 주요 장면.\n"
           "기억에 기대지 말고 주어진 글만 보라. {care}\n\n<세부 목록>\n{details}\n</세부 목록>\n\n<한국본>\n{korean}\n</한국본>\n\n<대조본>\n{source}\n</대조본>")


def ruiko():
    """Up to the start of the next day after the confession, well past the point where the Korean volume ends."""
    text = RUIKO.read_text(encoding="utf-8")
    return text[:text.index("\n[100] ")]


def english():
    """Part 1 and part 2 through chapter XI, with the part named at each chapter."""
    lines = ENGLISH.read_text(encoding="utf-8").split("\n")[49:8745]
    part, out = "1", []
    for line in lines:
        if line.startswith("SECOND PART"):
            part = "2"
        if re.fullmatch(r"[IVXL]+\.", line.strip()):
            line = f"[Part {part}, Chapter {line.strip()[:-1]}]"
        out.append(line.strip())
    return re.sub(r"(?<!\n)\n(?!\n)", " ", "\n".join(out))


def detail_key(model=ASTRA):
    return f"align_details/doriwon/{model}"


def mystery_index(results, record):
    both = [json.loads(results[f"annotate/{record}/{m}"]["output"]) for m in (ASTRA, SOL) if f"annotate/{record}/{m}" in results]
    return sum(sum(a[i]["score"] for i in ITEMS) / len(ITEMS) for a in both) / len(both)


def rescoring(results):
    docs, core = s.load_docs()
    others = sorted((d for d in docs if d["record_id"] not in core), key=lambda d: (-mystery_index(results, d["record_id"]), d["record_id"]))
    top, rest = others[:40], others[40:]
    return docs, top, random.Random(77).sample(rest, 20)


def build(results, pages_base, pages_extra):
    docs, top, chance = rescoring(results)
    korean = s.jamo(KOREAN.read_text(encoding="utf-8"))
    tasks = [task("align_details", "doriwon", ASTRA, MAKE_DETAILS.format(korean), DETAILS)]
    if detail_key() in results:
        details = json.loads(results[detail_key()]["output"])["details"]
        listing = "\n".join(f"{i + 1}. ({d['chapter']}장) {d['detail']}" for i, d in enumerate(details))
        for name, label, where, care, source in (
                ("ruiko", "일본어본 『有罪無罪』", "[쪽 번호]", "일본어본은 자동 문자 인식 결과라 글자가 틀리고 후리가나가 본문 사이에 섞여 있다.", ruiko()),
                ("english", "영역본 Within an Inch of His Life", "Part와 Chapter", "", english())):
            prompt = COMPARE.format(name=label, where=where, care=care, details=listing, korean=korean, source=source)
            tasks += [task("align", name, m, prompt, VERDICTS, max_output=24000) for m in (SOL, ASTRA)]

    def masked(d, model):
        return task("annotate_masked", d["record_id"], model, s.ANNOTATE.format(s.masked(s.readable(d["text"]), d["metadata"]["표제"])), s.ANNOTATION)

    tasks += [masked(d, SOL) for d in top + chance]
    tasks += [masked(d, ASTRA) for d in top[:10]]
    by_id = {d["record_id"]: d for d in docs}
    for kind, record, model in (("annotate", "CNTS-00047818971", ASTRA), ("annotate_repeat", "CNTS-00047818576", SOL)):
        t = task(kind, record, model, s.ANNOTATE.format(s.readable(by_id[record]["text"])), s.ANNOTATION)
        tasks.append(t)
    sample = s.page_sample(docs)[612:]
    tasks += [task("read", f"{p[0]}:{p[1]}", SOL, s.READ_PAGE, image=s.page_path(p[0], p[1]), max_output=8000, effort="low")
              for p in sample if f"read/{p[0]}:{p[1]}/{ASTRA}" in results]
    return tasks, []


RED = {"upper": ("CNTS-00047819044", 5, 100), "lower": ("CNTS-00047818252", 70, 189)}
OWN = Path("data/external/ndl/877310.txt")
SWAP = [("다음은 1913년 번안 소설의 전문이다.", "다음은 1917년에 나온 소설의 한 권 전문이다. 줄 하나에 숫자만 있으면 쪽 번호다."), ("16개 장에서 고루 뽑되 장마다 1개 이상 넣어라.", "앞, 중간, 뒤에서 고루 뽑아라. chapter에는 쪽 번호를 적어라."),
        ("한국 번안 소설(1913)", "한국 소설(1917)"), ("한국본 1~16장마다", "한국본을 10쪽씩 나눈 구간마다 chapter에 시작 쪽 번호를 적고"), ("({chapter}장)", "({chapter}쪽)")]


def swap(text):
    for old, new in SWAP:
        text = text.replace(old, new)
    return text


def build_rest(results, pages_base, pages_extra):
    """Section E: the credit that was left because the ledger overcounted."""
    docs, _ = s.load_docs()
    by_id = {d["record_id"]: d for d in docs}
    source = {int(n): line for line in OWN.read_text(encoding="utf-8").split("\n[") if (n := line.split("]")[0].strip("[")).isdigit()}
    tasks = []
    for volume, (record, first, last) in RED.items():
        text = s.jamo(re.sub(r"^\s*0*(\d+)\s*$", r"\1", by_id[record]["text"], flags=re.M))
        tasks.append(task("align_details", f"hongruji_{volume}", ASTRA, swap(MAKE_DETAILS).format(text), DETAILS))
        if tasks[-1]["id"] in results:
            details = json.loads(results[tasks[-1]["id"]]["output"])["details"]
            listing = "\n".join(f"{i + 1}. ({d['chapter']}쪽) {d['detail']}" for i, d in enumerate(details))
            prompt = swap(COMPARE).format(
                name="일본어본 『妾の罪』의 일부", where="[쪽 번호]", details=listing, korean=text,
                care="일본어본은 자동 문자 인식 결과라 글자가 틀리고 후리가나가 본문 사이에 섞여 있다.",
                source="\n".join(f"[{source[n]}" for n in range(first, last + 1) if n in source))
            tasks += [task("align", f"hongruji_{volume}", m, prompt, VERDICTS, max_output=24000) for m in (SOL, ASTRA)]
            if volume == "upper":
                wrong = swap(COMPARE).format(name="일본어본 『有罪無罪』", where="[쪽 번호]", details=listing, korean=text, source=ruiko(),
                                             care="일본어본은 자동 문자 인식 결과라 글자가 틀리고 후리가나가 본문 사이에 섞여 있다.")
                tasks.append(task("align", "control_hongruji_yuzai", SOL, wrong, VERDICTS, max_output=24000))
    details = json.loads(results[detail_key()]["output"])["details"]
    korean = s.jamo(KOREAN.read_text(encoding="utf-8"))
    everything = "\n".join(f"{i + 1}. ({d['chapter']}장) {d['detail']}" for i, d in enumerate(details))
    tasks.append(task("align", "control_doriwon_warawa", SOL, COMPARE.format(
        name="일본어본 『妾の罪』의 일부", where="[쪽 번호]", details=everything, korean=korean, care="일본어본은 자동 문자 인식 결과라 글자가 틀리고 후리가나가 본문 사이에 섞여 있다.",
        source="\n".join(f"[{source[n]}" for n in range(5, 101) if n in source)), VERDICTS, max_output=24000))
    listing = "\n".join(f"{i}. ({details[i - 1]['chapter']}장) {details[i - 1]['detail']}" for i in (38, 39, 40))
    lines = ENGLISH.read_text(encoding="utf-8").split("\n")[8744:11155]
    prompt = COMPARE.format(name="영역본 Within an Inch of His Life의 일부", where="Part와 Chapter", care="한국본은 마지막 장만 실었으므로 chapters에는 16장만 적어라.",
                            details=listing, korean=korean[korean.index("[p.111]"):], source="[Part 2, Chapter XI부터]\n" + "\n".join(lines))
    tasks += [task("align", "english_confession", m, prompt, VERDICTS) for m in (SOL, ASTRA)]
    core = s.load_docs()[1]
    others = sorted((d for d in docs if d["record_id"] not in core), key=lambda d: (-mystery_index(results, d["record_id"]), d["record_id"]))
    tasks += [task("annotate_masked", d["record_id"], SOL, s.ANNOTATE.format(s.masked(s.readable(d["text"]), d["metadata"]["표제"])), s.ANNOTATION)
              for d in others[40:]]
    return tasks, []


START = 499.42  # ledger when section E began


def publish_rest(done, total, spent, budget, state="running"):
    subprocess.run(["python3", "scripts/job_progress.py", "add-5-api", "--session", "딱지본 추가 연구", "--title", "5. 남은 크레딧 분석 (잔액 10.90달러)",
                    "--unit", "달러", "--done", f"{max(0, spent - START):.2f}", "--total", "10.90", "--state", state], check=False)
    print(f"{time.strftime('%H:%M:%S')} {done}/{total} spent=${spent:.2f} cap=${budget:.2f}", flush=True)


def publish(done, total, spent, budget, state="running"):
    subprocess.run(["python3", "scripts/job_progress.py", "add-2-api", "--done", f"{spent:.2f}", "--total", f"{budget:.2f}", "--state", state], check=False)
    print(f"{time.strftime('%H:%M:%S')} {done}/{total} spent=${spent:.2f} cap=${budget:.2f}", flush=True)


if __name__ == "__main__":
    s.build, s.publish = build, publish
    if "--rest" in sys.argv:
        sys.argv.remove("--rest")
        s.build, s.publish = build_rest, publish_rest
    # The two lost calls are listed as failed; --retry-failed lets them run once more.
    if sys.argv[1:2] == ["run"]:
        sys.argv.append("--retry-failed")
    s.main()
