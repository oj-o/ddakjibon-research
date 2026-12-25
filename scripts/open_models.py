#!/usr/bin/env python3
"""Score the works with open-weight models from other companies on this server (EXPERIMENT_OPEN_MODELS.md).

  open_models.py all            wait for each model's files, serve it on localhost, run its tasks, stop it
  open_models.py pilot NAME     one score task, printed
"""
import concurrent.futures
import copy
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import openai_followup as f
import openai_study as s

OUT = Path("data/openmodels")
RESULTS = OUT / "results.jsonl"
PORT = 8011
WEIGHTS = {"ministral": "Ministral-3-14B", "exaone": "EXAONE-4.5-33B", "gemma": "Gemma-4-31B", "qwen": "Qwen3.8-27B"}
# Environment, context length, KV cache (GiB), extra options. The card has about 36 GiB left beside the other services.
NEW, OLD = Path("/home/doit/vllm-glimmer-venv"), Path("/home/doit/vllm-venv")
SETUP = {"ministral": (OLD, 110_000, 17.5, []), "exaone": (NEW, 110_000, 11, []), "qwen": (NEW, 110_000, 9, []),
         "gemma": (NEW, 90_000, 12.5, ["--max-num-batched-tokens", "2560"]),
         # The longest work needs a larger cache than fits beside Gemma's weights, so part of them waits in main memory.
         "gemma-long": (NEW, 106_000, 15, ["--max-num-batched-tokens", "2560", "--cpu-offload-gb", "5"])}
SONGSA = {
    "wrongful_suffering": "억울한 누명이나 억울한 죽음이 사건의 중심이 되는 정도",
    "petition": "피해자나 그 가족이 관청이나 재판소에 호소하고 고발하는 일이 사건을 움직이는 정도",
    "magistrate": "관장, 재판관, 순사 같은 공권력의 심문과 판결로 진상이 밝혀지는 정도",
    "confession": "물증에서 추론하기보다 문초나 자백으로 진상이 밝혀지는 정도",
    "providence": "꿈, 원혼, 하늘의 뜻이 진상을 알려 주거나 해결을 돕는 정도",
    "retribution": "악인은 벌을 받고 선인은 보상을 받는 응보로 마무리되는 정도",
}
SHORT = {"type": "string", "maxLength": 200}


def scored(keys):
    item = s.obj(score={"type": "integer", "enum": [0, 1, 2, 3, 4]}, evidence={"type": "array", "items": SHORT, "maxItems": 2})
    return {k: copy.deepcopy(item) for k in keys}


SCORE_SCHEMA = copy.deepcopy(s.ANNOTATION)
SCORE_SCHEMA["properties"].update(scored(s.SCALES), summary={"type": "string", "maxLength": 900}, setting=SHORT, primary_genre=SHORT)
SONGSA_SCHEMA = s.obj(**scored(SONGSA))
SONGSA_PROMPT = ("다음은 1910~20년대 한국 소설 한 편의 전문이다. 옛 표기를 그대로 읽고, 본문에 실제로 있는 내용만으로 판단하라. 작품에 대한 외부 지식은 쓰지 마라.\n"
                 "각 항목은 0(전혀 없음)~4(서사의 중심)로 채점하고, 1점 이상이면 evidence에 본문을 글자 그대로 옮긴 15~40자 인용을 1~2개 넣어라. 0점이면 빈 배열로 둔다.\n"
                 + "\n".join(f"- {k}: {v}" for k, v in SONGSA.items()) + "\n\n<본문>\n{}\n</본문>")
ALIGN_SCHEMA = s.obj(details={"type": "array", "minItems": 40, "maxItems": 40, "items": s.obj(
    number=s.NUM, verdict={"type": "string", "enum": ["일치", "다름", "없음"]}, quote={"type": "string", "maxLength": 80})})
ALIGN_PROMPT = ("한국 소설의 세부 목록을 {name}의 일부분과 대조한다. 두 작품은 같은 이야기의 다른 판본으로 알려져 있고 고유명사는 서로 다르다.\n"
                "아래 세부 목록의 번호 40개마다, 이 부분에 그 사실과 같은 대목이 있으면 '일치', 같은 대목이 있으나 내용이 다르면 '다름', 그런 대목이 없으면 '없음'으로 판정하라. "
                "일치와 다름이면 quote에 대조본 원문을 글자 그대로 10~40자 옮기고, 없음이면 빈 문자열로 둔다. 대조본의 한 부분만 주었으므로 '없음'이 많은 것이 자연스럽다. "
                "기억에 기대지 말고 주어진 글만 보라.{care}\n\n<세부 목록>\n{details}\n</세부 목록>\n\n<대조본>\n{source}\n</대조본>")
OCR = " 대조본은 자동 문자 인식 결과라 글자가 틀리고 후리가나가 본문 사이에 섞여 있다."


def pieces(text, size=27_000):
    """Cut at page marks or paragraphs into parts of roughly `size` characters."""
    out, now = [], ""
    for block in re.split(r"\n(?=\[|\n)", text):
        if now and len(now) + len(block) > size:
            out.append(now)
            now = ""
        now += block + "\n"
    return out + [now]


def works():
    docs, core = s.load_docs()
    extra = [i for v in json.loads(Path("data/transfer/replacement_controls.json").read_text()).values() for i in v["control_ids"]]
    return [d for d in docs if d["record_id"] in core | set(extra) | {r for r, *_ in f.RED.values()}]


def build():
    good = s.load_results()[0]
    text = {d["record_id"]: s.masked(s.readable(d["text"]), d["metadata"]["표제"]) for d in works()}
    tasks = [(f"score/{r}/{seed}", s.ANNOTATE.format(t), SCORE_SCHEMA, seed, 7000) for seed in (1, 2, 3) for r, t in text.items()]
    tasks += [(f"songsa/{r}/1", SONGSA_PROMPT.format(t), SONGSA_SCHEMA, 1, 3000) for r, t in text.items()]
    book = {int(n): line for line in f.OWN.read_text(encoding="utf-8").split("\n[") if (n := line.split("]")[0].strip("[")).isdigit()}
    part = lambda a, b: "\n".join(f"[{book[n]}" for n in range(a, b + 1) if n in book)
    listing = lambda key: "\n".join(f"{i + 1}. {d['detail']}" for i, d in enumerate(json.loads(good[key]["output"])["details"]))
    warawa, yuzai = "일본어본 『妾の罪』", "일본어본 『有罪無罪』"
    upper, lower, peach = (listing(f"align_details/{k}/{s.ASTRA}") for k in ("hongruji_upper", "hongruji_lower", "doriwon"))
    _, a1, b1 = f.RED["upper"]
    _, a2, b2 = f.RED["lower"]
    for name, details, title, care, source in (
            ("hongruji_upper", upper, warawa, OCR, part(a1, b1)), ("hongruji_lower", lower, warawa, OCR, part(a2, b2)),
            ("doriwon_ruiko", peach, yuzai, OCR, f.ruiko()),
            ("control_hongruji_yuzai", upper, yuzai, OCR, f.ruiko()), ("control_doriwon_warawa", peach, warawa, OCR, part(a1, b1))):
        for i, piece in enumerate(pieces(source)):
            tasks.append((f"align/{name}/{i}", ALIGN_PROMPT.format(name=title, care=care, details=details, source=piece), ALIGN_SCHEMA, 1, 5000))
    return tasks


def ask(model, prompt, schema, seed, limit):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.3, "seed": seed, "max_tokens": limit,
            "response_format": {"type": "json_schema", "json_schema": {"name": "result", "strict": True, "schema": schema}}}
    if model != "ministral":
        body["chat_template_kwargs"] = {"enable_thinking": False}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as r:
        return json.load(r)


def rows():
    return [json.loads(line) for line in RESULTS.open(encoding="utf-8")] if RESULTS.exists() else []


def serve(setup):
    name, (venv, context, cache, options) = setup.split("-")[0], SETUP[setup]
    folder = Path(f"data/models/{name}").resolve()
    env = {**os.environ, "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_DEEP_GEMM": "0", "HF_HUB_OFFLINE": "1", "PATH": f"{venv}/bin:{os.environ['PATH']}"}
    # Other sessions share the card and their use changes, so the start-up check and Gemma's offload follow what is free now.
    total, free = (int(v) / 1024 for v in subprocess.check_output(["nvidia-smi", "--query-gpu=memory.total,memory.free", "--format=csv,noheader,nounits"], text=True).split(","))
    share = f"{max(0.2, min(0.36, (free - 1) / total)):.3f}"
    # 4.5 GiB stays free for activations: with 1.2 the first requests ran out of memory on 2026-12-22.
    if setup == "gemma" and free < 19.8 + cache + 4.5:
        options = options + ["--cpu-offload-gb", str(int(19.8 + cache + 4.5 - free) + 1)]
    command = [f"{venv}/bin/vllm", "serve", str(folder), "--served-model-name", name, "--host", "127.0.0.1", "--port", str(PORT),
               "--max-model-len", str(context), "--max-num-seqs", "3", "--kv-cache-memory-bytes", str(int(cache * 2 ** 30)),
               "--structured-outputs-config", '{"backend": "xgrammar", "disable_any_whitespace": true}',
               "--gpu-memory-utilization", share, "--limit-mm-per-prompt", '{"image":0}'] + options
    if name == "ministral":
        command += ["--tokenizer-mode", "hf"] if not (folder / "tekken.json").exists() else ["--tokenizer-mode", "mistral"]
    process = subprocess.Popen(command, env=env, stdout=(OUT / f"serve_{setup}.log").open("w"), stderr=subprocess.STDOUT, start_new_session=True)
    (OUT / "serve.pid").write_text(str(process.pid))
    for _ in range(360):
        if process.poll() is not None:
            stop(process)
            raise RuntimeError(f"{setup} did not start; see serve_{setup}.log")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return process
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    raise RuntimeError("server start timed out")


def stop(process):
    """Only the server started above (it leads its own process group)."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(90)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
    time.sleep(10)


def publish(order, name, done, total, state="running"):
    subprocess.run(["python3", "scripts/job_progress.py", f"open-{order}-{name}", "--session", "공개 모델 비교", "--title", f"{order}. {WEIGHTS[name]} 채점·대조",
                    "--unit", "건", "--done", str(done), "--total", str(total), "--state", state], check=False)


def run(order, name, tasks, chosen=None):
    """Runs `chosen` (default: all) of the tasks; progress counts all of them."""
    finished = {r["task"] for r in rows() if r["model"] == name and r["status"] == "ok"}
    todo, lock, count = [t for t in chosen or tasks if t[0] not in finished], threading.Lock(), [len(finished)]

    def one(t):
        key, prompt, schema, seed, limit = t
        for attempt in range(3):
            began, row = time.time(), {"model": name, "task": key, "attempt": attempt}
            try:
                reply = ask(name, prompt, schema, seed + 100 * attempt, limit)
                choice = reply["choices"][0]
                row.update(usage=reply["usage"], finish=choice["finish_reason"], output=choice["message"]["content"])
                json.loads(row["output"])
                row["status"] = "ok"
            except urllib.error.HTTPError as error:
                row.update(status="broken" if error.code >= 500 else "refused", error=error.read().decode(errors="replace")[:500])
            except (ValueError, TypeError, OSError) as error:
                row.update(status="broken", error=repr(error)[:300])
            row["seconds"] = round(time.time() - began, 1)
            with lock:
                with RESULTS.open("a", encoding="utf-8") as out:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if row["status"] == "ok":
                    count[0] += 1
                publish(order, name, count[0], len(tasks))
            print(time.strftime("%H:%M:%S"), name, key, row["status"], row["seconds"], row.get("usage", {}).get("prompt_tokens"), row.get("error", "")[:200], flush=True)
            if row["status"] != "broken":
                return

    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(one, todo))
    publish(order, name, count[0], len(tasks), "running" if chosen else "done")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = build()
    if sys.argv[1] == "count":
        print(len(tasks), [(k, len(p)) for k, p, *_ in tasks if k.startswith("align")])
    elif sys.argv[1] == "pilot":
        server = serve(sys.argv[2])
        try:
            began = time.time()
            small = min((t for t in tasks if t[0].startswith("score")), key=lambda t: len(t[1]))
            reply = ask(sys.argv[2], small[1], *small[2:])
            print(small[0], time.time() - began, reply["usage"], reply["choices"][0]["finish_reason"], reply["choices"][0]["message"]["content"])
        finally:
            stop(server)
    else:
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that `finally` also stops the server
        longest = max((t for t in tasks if t[0].startswith("score")), key=lambda t: len(t[1]))[0].split("/")[1]
        for order, name in enumerate(WEIGHTS, 1):
            while not Path(f"data/models/{name}/READY").exists():
                time.sleep(20)
            phases = [(name, None)]
            if name == "gemma":
                phases = [("gemma", [t for t in tasks if longest not in t[0]]), ("gemma-long", [t for t in tasks if longest in t[0]])]
            for setup, chosen in phases:
                finished = {r["task"] for r in rows() if r["model"] == name and r["status"] == "ok"}
                if all(t[0] in finished for t in chosen or tasks):
                    if not chosen:
                        publish(order, name, len(tasks), len(tasks), "done")
                    continue
                try:
                    server = serve(setup)
                except RuntimeError as error:
                    print("FAILED", error, flush=True)
                    publish(order, name, 0, len(tasks), "failed")
                    continue
                try:
                    run(order, name, tasks, chosen)
                finally:
                    stop(server)
            if name == "gemma":
                done = len({r["task"] for r in rows() if r["model"] == name and r["status"] == "ok"})
                publish(order, name, done, len(tasks), "done" if done == len(tasks) else "failed")
        print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
