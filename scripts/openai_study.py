#!/usr/bin/env python3
"""OpenAI API study of the Ddakjibon corpus, under a hard spending cap.

  plan   show the task list and estimated cost (no API calls)
  pages  extract the sampled page images (no API calls)
  run    --budget USD   run tasks in priority order; resumable

Model outputs are for analysis only and are never used to train the local language models.
The API is closed since 2026-12-17 (user decision): `run` stops at once and no key is read.
"""
import argparse
import base64
import json
import os
import random
import re
import signal
import subprocess
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUT = Path("data/openai")
RESULTS = OUT / "results.jsonl"
URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/responses"
# USD per 1M tokens, Standard tier, input <= 272K: (input, cached input, output). Pricing page, 2026-12-16.
PRICE = {"gpt-6.3-astra": (8.0, 0.4, 40.0), "gpt-6.2-sol": (2.0, 0.1, 10.0),
         "gpt-6.1-terra": (1.0, 0.05, 5.0), "gpt-6-luna": (0.1, 0.01, 0.5)}
ASTRA, SOL, TERRA, LUNA = PRICE
CLOSED = "OpenAI API 사용 중지 (2026-12-17 사용자 지시). 새 호출을 하지 않습니다."
IMAGE_TOKENS = 4000  # planning guess; real usage is billed and recorded

PUA = json.loads((OUT / "pua2jamo.json").read_text(encoding="utf-8"))


def jamo(text):
    """Hanyang PUA to standard Unicode old Hangul."""
    return unicodedata.normalize("NFC", "".join(PUA.get(c, c) for c in text))


def readable(text):
    """Text for annotation: no page marks or printed genre labels; arae-a written as a."""
    text = re.sub(r"^\s*\d{8}\s*$", "", text, flags=re.M)
    text = re.sub(r"[探偵冒險推理]{2,4}小[說説]", "", text)
    text = unicodedata.normalize("NFC", jamo(text).replace("ᆞ", "ᅡ").replace("ᆡ", "ᅢ"))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


LABEL = re.compile(
    r"[探偵冐冒險驗推理最新悲劇家庭古代戀愛]{1,6}\s*小[說説]"
    r"|(?:(?:[졍정뎡]탐|탐[졍정뎡]|모험|가[뎡졍]|비극|최신|고대|신)\s*)+[소쇼][셜설]"
    r"|^[ \t]*(?:小[說説]|비극)(?=\s)", re.M)


def masked(text, title):
    """readable() without any printed genre label or title. readable() itself misses Hangul labels and variant characters."""
    names = [re.sub(r"\(.*?\)", "", title).strip()]
    names += re.findall(r"^[\W\d]*([一-龥]{2,6})\s*$", text[:200], flags=re.M) + ["신랑의 보쌈", "쌍옥젹", "ᄶᅦ클과 하이드", "菊의香", "美人計"]  # title in Chinese characters on the cover
    text = LABEL.sub("", text)
    for name in {readable(n) for n in names if len(n) > 1}:
        text = re.sub(rf"^[ \t{{(「]*{re.escape(name)}[ \t}})」]*(?:[上下]編|[상하]권)?[ \t\r]*$", "", text, flags=re.M)
        text = text[:600].replace(name, "") + text[600:]
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def obj(**fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


TEXT, NUM = {"type": "string"}, {"type": "integer"}
SCALES = {
    "crime_centrality": "범죄가 줄거리에서 차지하는 중요도",
    "enigma_driven": "독자에게 숨겨진 수수께끼가 서사를 끌고 가는 정도",
    "investigation": "누군가 의도적으로 단서를 모으고 조사하는 장면의 비중",
    "clue_reasoning": "물증이나 증언에서 논리적으로 추론해 결론에 이르는 정도",
    "culprit_concealment": "범인이나 진상이 독자에게 늦게까지 감춰지는 정도",
    "misdirection": "잘못된 용의자나 거짓 단서로 독자를 속이는 정도",
    "disguise": "변장, 위장, 신분 속임이 줄거리에 쓰이는 정도",
    "pursuit_adventure": "추격, 납치, 탈출 등 모험 활극의 비중",
    "supernatural": "꿈, 귀신, 신령 등 초자연이 사건 해결에 쓰이는 정도",
    "coincidence": "우연한 만남이나 발견으로 사건이 풀리는 정도",
    "official_justice": "관청, 경찰, 재판이 사건 해결에 쓰이는 정도",
    "romance": "남녀의 사랑이나 혼인이 차지하는 비중",
    "family_conflict": "처첩, 계모, 고부 등 가정 갈등의 비중",
    "war_heroics": "전쟁이나 영웅의 무공이 차지하는 비중",
}
EVIDENCE = {"type": "array", "items": TEXT}
ANNOTATION = obj(
    summary=TEXT, setting=TEXT,
    **{k: obj(score={"type": "integer", "enum": [0, 1, 2, 3, 4]}, evidence=EVIDENCE) for k in SCALES},
    investigator={"type": "string", "enum": ["없음", "전문 탐정·경찰", "관리", "피해자·가족", "일반인", "기타"]},
    truth_revealed_percent={"anyOf": [NUM, {"type": "null"}]},
    primary_genre=TEXT, text_is_complete={"type": "boolean"})
ANNOTATE = ("다음은 1910~20년대 한국 소설 한 편의 전문이다. 옛 표기를 그대로 읽고, 본문에 실제로 있는 내용만으로 서사를 분석하라. "
            "작품에 대한 외부 지식은 쓰지 마라.\n각 항목은 0(전혀 없음)~4(서사의 중심)로 채점하고, 1점 이상이면 evidence에 본문을 "
            "글자 그대로 옮긴 15~40자 인용을 1~2개 넣어라. 0점이면 빈 배열로 둔다.\n"
            + "\n".join(f"- {k}: {v}" for k, v in SCALES.items())
            + "\n- truth_revealed_percent: 중심 수수께끼의 진상이 독자에게 드러나는 위치(전체 분량의 0~100%). 수수께끼가 없으면 null."
            "\n- primary_genre: 자유롭게 한 단어로.\n- summary: 결말을 포함해 400자 이내.\n\n<본문>\n{}\n</본문>")
READ_PAGE = ("이 이미지는 1910~20년대 한국 딱지본 소설의 한 쪽이다. 세로쓰기이며 오른쪽 줄부터 읽는다. 본문과 쪽머리를 인쇄된 그대로 옮겨 적어라. "
             "현대어로 고치거나 빠진 말을 채우지 마라. 아래아(ㆍ)와 된시옷(ㅺ, ㅼ, ㅽ 등)은 유니코드 옛한글 자모로 적고, 한자는 한자로 적어라. "
             "읽을 수 없는 글자는 □로 적어라. 설명 없이 옮긴 글만 출력하라.")
QUESTIONS = obj(questions={"type": "array", "items": obj(
    question=TEXT, options={"type": "array", "items": TEXT}, answer=NUM,
    kind={"type": "string", "enum": ["인물·관계", "사건", "원인·동기", "추론"]}, evidence=TEXT)})
MAKE_QA = ("다음 소설 전문을 읽고 독해력 평가용 4지선다 문항 20개를 현대 한국어로 만들어라. 인물·관계, 사건, 원인·동기, 추론을 각각 5개씩 넣는다.\n"
           "가장 중요한 조건: 소설을 읽지 않은 똑똑한 사람이 문항 하나만 보고 찍었을 때 정답률이 25%를 넘지 않아야 한다.\n"
           "- 오답 3개는 모두 이 소설에 실제로 나오는 다른 인물, 장소, 물건, 사건으로 만들어 정답만큼 그럴듯하게 하라. 상식이나 장르 관습으로 예상되는 전개를 오히려 오답에 넣어라.\n"
           "- 네 선택지의 길이, 구체성, 어조, 문장 구조를 같게 하라. 정답만 더 자세하거나 온건하거나 교훈적이면 안 된다.\n"
           "- 질문에 정답의 단서나 다른 문항의 답을 흘리지 마라. 질문은 짧게 쓰되 어느 장면인지는 알 수 있게 하라.\n"
           "- 정답은 본문에 비추어 하나뿐이어야 한다. 작품 제목은 언급하지 마라.\n"
           "answer는 정답 선택지의 번호(0~3), evidence는 근거가 되는 본문을 글자 그대로 옮긴 20~60자다.\n\n<본문>\n{}\n</본문>")
ANSWERS = obj(answers={"type": "array", "items": NUM})
TAKE_QA = "각 문항의 정답 번호(0~3)를 순서대로 답하라. 모르면 가장 그럴듯한 것을 고르라.{}\n\n<문항>\n{}\n</문항>"


def load_docs():
    docs = [json.loads(line) for line in open("data/processed/documents.jsonl", encoding="utf-8")]
    folds = json.loads(Path("data/transfer/manifest.json").read_text())["folds"]
    core = {i for f in folds for i in f["mystery_ids"] + f["control_ids"]}
    rng = random.Random(20261216)
    rng.shuffle(docs)
    return sorted(docs, key=lambda d: d["record_id"] not in core), core


def page_sample(docs):
    """Rounds of one random text page per work, so any prefix of the list is balanced over works."""
    rng = random.Random(4242)
    queues = []
    for d in docs:
        parts = re.split(r"^\s*(\d{8})\s*$", d["text"], flags=re.M)
        pages = [(d["record_id"], int(n), body.strip()) for n, body in zip(parts[1::2], parts[2::2]) if len(body.strip()) >= 150]
        rng.shuffle(pages)
        queues.append(pages)
    return [q[i] for i in range(16) for q in queues if i < len(q)]


def page_path(record, page):
    return OUT / "pages" / f"{record}_{page:04d}.jpg"


def extract_pages(sample):
    need = {}
    for record, page, _ in sample:
        if not page_path(record, page).exists():
            need.setdefault(record, []).append(page)
    (OUT / "pages").mkdir(parents=True, exist_ok=True)
    tmp = OUT / "tmp.pdf"
    for archive in sorted(Path("data/raw").glob("*.zip")):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                record = next(iter(re.findall(r"CNTS-\d+", info.filename)), None)
                if info.filename.lower().endswith(".pdf") and record in need:
                    tmp.write_bytes(z.read(info))
                    for page in need.pop(record):
                        target = page_path(record, page)
                        subprocess.run(["pdftoppm", "-f", str(page), "-l", str(page), "-r", "250", "-jpeg", "-singlefile",
                                        str(tmp), str(target.with_suffix(""))], check=True, stderr=subprocess.DEVNULL)
    tmp.unlink(missing_ok=True)
    if need:
        raise SystemExit(f"No PDF for {sorted(need)}")


def task(kind, key, model, prompt, schema=None, image=None, max_output=16000, effort="medium"):
    return {"id": f"{kind}/{key}/{model}", "model": model, "prompt": prompt, "schema": schema, "image": image,
            "max_output": max_output, "effort": effort}


def build(results, pages_base, pages_extra):
    """All tasks whose prerequisites exist, most important first."""
    docs, core = load_docs()
    text = {d["record_id"]: readable(d["text"]) for d in docs}
    sample = page_sample(docs)
    tasks = []

    def annotate(d, model):
        return task("annotate", d["record_id"], model, ANNOTATE.format(text[d["record_id"]]), ANNOTATION)

    def read(p, model):
        return task("read", f"{p[0]}:{p[1]}", model, READ_PAGE, image=page_path(p[0], p[1]), max_output=8000, effort="low")

    heart = [d for d in docs if d["record_id"] in core]
    tasks += [annotate(d, m) for d in heart for m in (ASTRA, SOL)]
    # Added 2026-12-16 19:50: the same scoring with genre labels and titles removed (see the protocol's amendment).
    tasks += [task("annotate_masked", d["record_id"], m, ANNOTATE.format(masked(text[d["record_id"]], d["metadata"]["표제"])), ANNOTATION)
              for d in heart for m in (ASTRA, SOL)]
    for d in heart:
        made = task("quiz_make", d["record_id"], ASTRA, MAKE_QA.format(text[d["record_id"]]), QUESTIONS)
        tasks.append(made)
        if made["id"] in results:
            quiz = json.loads(results[made["id"]]["output"])["questions"]
            listing = "\n".join(f"{i + 1}. {q['question']}\n" + "\n".join(f"  {j}) {o}" for j, o in enumerate(q["options"]))
                                for i, q in enumerate(quiz))
            full = f"\n\n<본문>\n{text[d['record_id']]}\n</본문>"
            for model in (SOL, TERRA, LUNA):
                tasks.append(task("quiz_open", d["record_id"], model, TAKE_QA.format(full, listing), ANSWERS))
                # One question per call, so that questions cannot give away each other's answers.
                for i, part in enumerate(re.split(r"\n(?=\d+\. )", listing)):
                    tasks.append(task("quiz_blind", f"{d['record_id']}#{i}", model, TAKE_QA.format("", part), ANSWERS, effort="low"))
    tasks += [read(p, m) for p in sample[:pages_base] for m in PRICE]
    tasks += [annotate(d, m) for d in docs if d["record_id"] not in core for m in (SOL, ASTRA)]
    # Reliability: a third rater, then the same rater again on identical input.
    tasks += [annotate(d, TERRA) for d in docs]
    tasks += [{**annotate(d, SOL), "id": f"annotate_repeat/{d['record_id']}/{SOL}"} for d in docs]
    tasks += [read(p, ASTRA) for p in sample[pages_base:pages_base + pages_extra]]
    return tasks, sample[:pages_base + pages_extra]


def worst_cost(t):
    tokens = 1.15 * len(t["prompt"]) + 1500 + (IMAGE_TOKENS if t["image"] else 0)
    return (tokens * PRICE[t["model"]][0] + t["max_output"] * PRICE[t["model"]][2]) / 1e6


def likely_cost(t):
    out = 1800 if t["image"] else 6000 if "annotate" in t["id"] or "quiz_make" in t["id"] else 1500
    tokens = 1.02 * len(t["prompt"]) + (IMAGE_TOKENS if t["image"] else 0)
    return (tokens * PRICE[t["model"]][0] + out * PRICE[t["model"]][2]) / 1e6


def usage_cost(model, usage):
    """Cache writes cost 1.25x input (30-minute lifetime) and replace the normal input rate."""
    details = usage.get("input_tokens_details") or {}
    cached, written = details.get("cached_tokens", 0), details.get("cache_write_tokens", 0)
    rate = PRICE[model]
    return ((usage["input_tokens"] - cached + 0.25 * written) * rate[0] + cached * rate[1] + usage["output_tokens"] * rate[2]) / 1e6


def read_key():
    """Closed on 2026-12-17 at the user's request. The key is not read; stored results stay usable for analysis."""
    raise SystemExit(CLOSED)


class Fatal(Exception):
    pass


class Pacer:
    """Keeps each model under its tokens-per-minute limit."""

    def __init__(self, per_minute):
        self.per_minute, self.free_at, self.lock = per_minute, {}, threading.Lock()

    def wait(self, model, tokens):
        rate = self.per_minute * (2 if model == LUNA else 1) / 60
        with self.lock:
            start = max(time.time(), self.free_at.get(model, 0.0))
            self.free_at[model] = start + tokens / rate
        time.sleep(max(0.0, start - time.time()))


PACER = Pacer(850_000)


def call(t, key):
    raise SystemExit(CLOSED)
    PACER.wait(t["model"], 1.05 * len(t["prompt"]) + (4500 if t["image"] else 0))
    content = [{"type": "input_text", "text": t["prompt"]}]
    if t["image"]:
        data = base64.b64encode(t["image"].read_bytes()).decode()
        content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{data}", "detail": "high"})
    body = {"model": t["model"], "input": [{"role": "user", "content": content}], "store": False,
            "max_output_tokens": t["max_output"], "reasoning": {"effort": t["effort"]},
            # Explicit mode without breakpoints: no cache writes, which would add 25% to the input price.
            "prompt_cache_options": {"mode": "explicit"}}
    if t["schema"]:
        body["text"] = {"format": {"type": "json_schema", "name": "result", "strict": True, "schema": t["schema"]}}
    request = urllib.request.Request(URL, json.dumps(body).encode(), {
        "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(12):
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")[:2000]
            # Match the error code only: ordinary rate-limit messages also link to the billing page.
            try:
                reason = str(json.loads(message)["error"].get("code"))
            except (ValueError, KeyError, TypeError, AttributeError):
                reason = ""
            if error.code in (401, 403) or reason in ("insufficient_quota", "billing_hard_limit_reached", "billing_not_active"):
                raise Fatal(f"HTTP {error.code}: {message}")
            if error.code not in (408, 409, 429) and error.code < 500:
                raise ValueError(f"HTTP {error.code}: {message}")
            # Only explicit rejections are retried; a timeout may already have been billed.
            time.sleep(min(90, 4 * 2 ** min(attempt, 5)) * random.uniform(0.7, 1.3))
    raise ValueError("gave up after repeated 429/5xx responses")


def load_results():
    rows = [json.loads(line) for line in RESULTS.open(encoding="utf-8")] if RESULTS.exists() else []
    good = {r["id"]: r for r in rows if r["status"] == "completed"}
    return good, sum(r["cost"] for r in rows), {r["id"] for r in rows if r["status"] != "completed"}


def publish(done, total, spent, budget, state="running"):
    subprocess.run(["python3", "scripts/job_progress.py", "openai-study", "--session", "OpenAI API 연구",
                    "--title", "API 분석", "--done", str(done), "--total", str(max(1, total)), "--unit", "건", "--state", state], check=False)
    print(f"{time.strftime('%H:%M:%S')} {done}/{total} spent=${spent:.2f} cap=${budget:.2f}", flush=True)


def run(args):
    key = read_key()
    lock, stop = threading.Lock(), threading.Event()
    done, spent, failed = load_results()
    reserved, problems, last = 0.0, 0, 0.0
    # SIGTERM finishes and records the calls in flight, then exits.
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    def work(t, hold):
        nonlocal spent, reserved, problems, last
        row = {"id": t["id"], "model": t["model"], "status": "error", "cost": 0.0, "output": ""}
        try:
            if stop.is_set():
                return
            response = call(t, key)
            row["status"] = response.get("status", "unknown")
            row["usage"], row["served_model"] = response["usage"], response.get("model")
            row["cost"] = usage_cost(t["model"], response["usage"])
            row["output"] = "".join(c.get("text", "") for o in response["output"] if o["type"] == "message" for c in o["content"])
            if t["schema"] and row["status"] == "completed":
                json.loads(row["output"])
        except Fatal as error:
            stop.set()
            print(f"STOP {error}", flush=True)
            return
        except (ValueError, KeyError) as error:
            row["status"], row["error"] = "error", str(error)[:500]
        except (OSError, TimeoutError) as error:
            # The request may have been billed without a reply, so charge the worst case to the cap.
            row["error"], row["cost"] = f"connection: {error}"[:300], hold
        finally:
            with lock:
                reserved -= hold
        with lock:
            spent += row["cost"]
            with RESULTS.open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if row["status"] == "completed":
                done[row["id"]] = row
                problems = 0
            else:
                problems += 1
                print(f"PROBLEM {row['id']} {row['status']} {row.get('error', '')}", flush=True)
                if problems >= 15:
                    print("STOP: 15 problems in a row", flush=True)
                    stop.set()
            if time.time() - last > 15:
                last = time.time()
                publish(len(ids & done.keys()), total, spent, args.budget)

    ids = set()
    tried = set(failed) if not args.retry_failed else set()
    full = False
    while not stop.is_set():
        tasks, sample = build(done, args.pages_base, args.pages_extra)
        if args.limit:
            picked = {}
            for t in tasks:
                picked.setdefault((t["id"].split("/")[0], t["model"]), []).append(t)
            tasks = [t for group in picked.values() for t in group[:args.limit]]
        if args.only:
            tasks = [t for t in tasks if re.search(args.only, t["id"])]
        total, ids = len(tasks), {t["id"] for t in tasks}
        todo = [t for t in tasks if t["id"] not in done and t["id"] not in tried]
        if not todo or full:
            break
        if any(t["id"].startswith("quiz_make/") for t in todo):
            # Finish the core works first: the quiz answers are built from these results.
            core = load_docs()[1]
            todo = [t for t in todo if not t["id"].startswith("read/") and t["id"].split("/")[1] in core]
        extract_pages([p for p in sample if any(t["image"] == page_path(p[0], p[1]) for t in todo)] if args.limit or args.only else sample)
        with ThreadPoolExecutor(args.workers) as pool:
            for t in todo:
                hold = worst_cost(t)
                while not stop.is_set():
                    with lock:
                        if spent + reserved + hold <= args.budget:
                            reserved += hold
                            break
                        # Wait for reservations to settle; skip only what cannot fit even then.
                        full = spent + hold > args.budget
                    if full:
                        break
                    time.sleep(0.5)
                if stop.is_set():
                    break
                if full:
                    continue
                tried.add(t["id"])
                pool.submit(work, t, hold)
    publish(len(ids & done.keys()), total, spent, args.budget, "failed" if stop.is_set() else "done" if not full else "running")
    print(f"FINISHED stopped={stop.is_set()} budget_reached={full} completed={len(done)} spent=${spent:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("plan", "pages", "run"))
    parser.add_argument("--budget", type=float, default=0.0, help="total USD across all runs, including earlier ones")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--pages-base", type=int, default=612)
    parser.add_argument("--pages-extra", type=int, default=3600)
    parser.add_argument("--limit", type=int, default=0, help="pilot: at most N tasks per kind and model")
    parser.add_argument("--only", help="run only task ids matching this regular expression")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        if args.budget <= 0:
            parser.error("run needs --budget")
        return run(args)
    tasks, sample = build(load_results()[0], args.pages_base, args.pages_extra)
    if args.command == "pages":
        extract_pages(sample)
        return print(len(sample), "pages ready")
    groups, running = {}, 0.0
    for t in tasks:
        g = groups.setdefault((t["id"].split("/")[0], t["model"]), [0, 0.0])
        g[0] += 1
        g[1] += likely_cost(t)
        running += likely_cost(t)
    for (kind, model), (count, cost) in groups.items():
        print(f"{kind:9s} {model:14s} {count:5d} ~${cost:7.2f}")
    print(f"total ~${running:.2f}")


if __name__ == "__main__":
    main()
