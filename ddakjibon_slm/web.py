"""A small web page for the ddakjibon SLM: story continuation, unusual-character finder, slot candidates, passage comparison,
old-Hangul converter. POST /api with JSON {task: continue|surprisal|choose|compare|convert, ...}; GET /status.

    python -m ddakjibon_slm.web --model release              # then open http://127.0.0.1:7860
    python -m ddakjibon_slm.web --model release --host 0.0.0.0 --port 7860   # others on your network (no login: use only on a trusted network)

Standard library HTTP server, one request at a time (the GPU is the limit). The converter tab works without the model (--no-model).
"""
import argparse, hashlib, json, os, random, re, secrets, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .hangul import to_jamo, to_pua

HERE = Path(__file__).parent; STATE = {"ready": False, "error": None, "slm": None, "info": {}}; LOCK = threading.Lock(); MAX_BODY = 65536
OPT = {"max_chars": 600, "rate": 0, "reading": None}; HITS = {}          # rate: model requests per client per 10 minutes (0 = no limit)
LIM = {"cands": 6, "side": 150, "texts": 6, "chars": 300}                  # choose / compare: a CPU scores about 90 characters a second


def allowed(client):
    if not OPT["rate"]: return True
    now = time.time(); h = [t for t in HITS.get(client, []) if now - t < 600]
    if len(h) >= OPT["rate"]: HITS[client] = h; return False
    h.append(now); HITS[client] = h
    if len(HITS) > 5000: [HITS.pop(k) for k in list(HITS)[:2500]]
    return True


def boot(folder, device, dtype=None, runtime="torch"):
    try:
        t = time.time()
        if runtime == "openvino":                  # §41: the merged model in OpenVINO with 8-bit weights (CPU)
            from .ov import OVSLM; slm = OVSLM(folder)
        else:
            import torch
            from .model import load
            slm = load(folder, device, dtype={"bf16": torch.bfloat16, "fp32": torch.float32}.get(dtype))
        c = slm.card
        STATE.update(slm=slm, ready=True, info=dict(model=c["config"]["model"], device=slm.device, bpc=c.get("tests", {}).get("bpc_mean"), seconds=round(time.time() - t), max_chars=OPT["max_chars"], limits=LIM))
    except Exception as e: STATE["error"] = f"{type(e).__name__}: {e}"[:400]


def run(req):
    task, text = req.get("task"), str(req.get("text", ""))
    if task == "convert":
        return dict(jamo=to_jamo(text), pua=to_pua(text))
    if not STATE["ready"]: raise RuntimeError(STATE["error"] or "모델을 올리는 중입니다")
    if not text.strip() and task != "compare": raise ValueError("본문이 비었습니다")
    slm, t0 = STATE["slm"], time.time()
    if task == "continue":
        n = max(20, min(OPT["max_chars"], int(req.get("chars", 200)))); out = slm.continue_text(text, n, method="greedy" if req.get("greedy") else "sample" if req.get("sample") else "nucleus")
        res = dict(text=to_jamo(out), raw=out)
    elif task == "surprisal":
        s = slm.surprisal(text); bits = [round(b, 2) for _, b in s]
        res = dict(chars=[to_jamo(c) for c, _ in s], bits=bits, bpc=round(sum(bits) / max(1, len(bits)), 3))
    elif task == "choose":      # fill the slot [] with each candidate and score the window around it (G2b, §37): lower bits = more ddakjibon-like
        if text.count("[]") != 1: raise ValueError("본문에 빈칸 [] 을 하나만 넣어 주세요")
        cands = [c.strip() for c in req.get("candidates", []) if isinstance(c, str) and c.strip()][:LIM["cands"]]
        if len(cands) < 2: raise ValueError("후보를 두 개 이상 넣어 주세요")
        a, b = text.split("[]"); a, b = a[-LIM["side"]:], b[:LIM["side"]]; rows = []
        for c in cands:
            s = slm.surprisal(a + c + b); tot = sum(x for _, x in s); rows.append(dict(candidate=c, bits=round(tot, 2)))
        best = min(r["bits"] for r in rows)
        for r in rows: r["diff"] = round(r["bits"] - best, 2)
        res = dict(rows=sorted(rows, key=lambda r: r["bits"]))
    elif task == "compare":     # several passages, bits per character each (G1, §44: lower = more typical of the corpus)
        texts = [t for t in (req.get("texts") or []) if isinstance(t, str) and t.strip()][:LIM["texts"]]
        if len(texts) < 1: raise ValueError("대목을 한 줄에 하나씩 넣어 주세요")
        res = dict(rows=[dict(n=i + 1, text=to_jamo(t[:LIM["chars"]]), chars=len(t[:LIM["chars"]]), bpc=round(slm.bpc(t[:LIM["chars"]]), 3)) for i, t in enumerate(texts)])
    else: raise ValueError("모르는 과제")
    res["seconds"] = round(time.time() - t0, 1); return res


# ------------------------------------------------------------------ §44 C5: self-paced reading (moving window), served only with --reading DIR
UNIT = re.compile(r"[^ ]+?(?:[、。,.?!」』]+|(?= )|$)"); RLOCK = threading.Lock()
PRACTICE = "그날 저녁에 어머니는 마당에 나와 하늘을 한참 바라보더니、 내일은 비가 오겠다 하시며 빨래를 거두어 들이셨다。"


def reading_items():
    d = Path(OPT["reading"]); P = json.loads((d / "passages.json").read_text(encoding="utf-8"))
    n = sum(1 for _ in open(d / "responses.jsonl", encoding="utf-8")) if (d / "responses.jsonl").exists() else 0
    half = sorted(P, key=lambda x: x["id"])[n % 2::2]          # two sets of 12, alternating between participants
    rng = random.Random(secrets.randbits(32)); rng.shuffle(half); out = []
    for x in half:
        w = UNIT.findall(x["text"]); gaps, pos = [], 0
        for v in w: pos = x["text"].index(v, pos) + len(v); gaps.append(x["text"][pos:pos + 1] == " ")
        q = rng.choice(["probe", "foil"]); out.append(dict(id=x["id"], units=[to_jamo(v) for v in w], gaps=gaps, q=q, word=to_jamo(x[q])))
    w = UNIT.findall(PRACTICE)
    return dict(set="AB"[n % 2], items=out, practice=dict(id="practice", units=w, gaps=[True] * len(w), q="probe", word="마당에"))


def reading_save(o, client):
    d = Path(OPT["reading"]); salt = d / "salt"
    if not salt.exists(): salt.write_text(secrets.token_hex(16))
    if not isinstance(o.get("trials"), list) or not 1 <= len(o["trials"]) <= 30: raise ValueError("기록이 비었습니다")
    for t in o["trials"]:
        if not (isinstance(t.get("rts"), list) and len(t["rts"]) <= 80 and all(isinstance(v, (int, float)) for v in t["rts"])): raise ValueError("기록 형식이 맞지 않습니다")
    keep = {k: o.get(k) for k in ("pid", "bg", "set", "practice", "trials", "screen", "touch", "minutes")}
    keep.update(at=time.strftime("%F %T"), who=hashlib.sha256((salt.read_text() + client).encode()).hexdigest()[:12])
    with RLOCK, open(d / "responses.jsonl", "a", encoding="utf-8") as f: f.write(json.dumps(keep, ensure_ascii=False) + "\n")
    return sum(1 for _ in open(d / "responses.jsonl", encoding="utf-8"))


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, kind):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff"); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"): return self.send(200, (HERE / "static/index.html").read_bytes(), "text/html; charset=utf-8")
        if p in ("/reading", "/reading/", "/reading/items", "/reading/font.woff2"):
            if not OPT["reading"]: return self.send(404, b"not found", "text/plain")
            if p == "/reading/items":
                try: return self.send(200, json.dumps(reading_items(), ensure_ascii=False).encode(), "application/json; charset=utf-8")
                except OSError: return self.send(503, json.dumps({"error": "실험 대목이 준비되지 않았습니다"}, ensure_ascii=False).encode(), "application/json; charset=utf-8")
            if p == "/reading/font.woff2": return self.send(200, (Path(OPT["reading"]) / "old-hangul.woff2").read_bytes(), "font/woff2")
            return self.send(200, (HERE / "static/reading.html").read_bytes(), "text/html; charset=utf-8")
        if p == "/status": return self.send(200, json.dumps(dict(ready=STATE["ready"], error=STATE["error"], info=STATE["info"]), ensure_ascii=False).encode(), "application/json; charset=utf-8")
        self.send(404, b"not found", "text/plain")

    def do_POST(self):
        j = lambda code, o: self.send(code, json.dumps(o, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        if self.path == "/reading/submit" and OPT["reading"]:
            try: o = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 262144)))
            except ValueError: return j(400, {"error": "잘못된 요청"})
            try: return j(200, {"n": reading_save(o, self.headers.get("CF-Connecting-IP") or self.client_address[0])})
            except (ValueError, AttributeError, TypeError) as e: return j(400, {"error": str(e)})
        if self.path != "/api": return self.send(404, b"not found", "text/plain")
        try: req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), MAX_BODY)))
        except ValueError: return j(400, {"error": "잘못된 요청"})
        if req.get("task") == "convert": return j(200, run(req))
        if not allowed(self.headers.get("CF-Connecting-IP") or self.client_address[0]): return j(429, {"error": "요청이 너무 잦습니다. 10분 뒤에 다시 해 주세요."})
        if not LOCK.acquire(timeout=2): return j(429, {"error": "다른 요청을 처리하는 중입니다. 잠시 뒤에 다시 해 주세요."})
        try: return j(200, run(req))
        except ValueError as e: return j(400, {"error": str(e)})
        except RuntimeError as e: return j(503, {"error": str(e)})
        except Exception as e: return j(500, {"error": f"{type(e).__name__}: {e}"[:300]})
        finally: LOCK.release()


def main():
    ap = argparse.ArgumentParser(description="딱지본 SLM 웹 화면")
    ap.add_argument("--model", default="release", help="card.json과 adapter.safetensors가 든 폴더")
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default=None, help="cuda / cpu (기본: GPU가 있으면 cuda)")
    ap.add_argument("--dtype", default=None, choices=["bf16", "fp32"], help="가중치 정밀도 (CPU 기본 fp32; bf16이 1.6배 빠르고 BPC 차이 0.002)")
    ap.add_argument("--runtime", default="torch", choices=["torch", "openvino"], help="openvino: 합쳐서 8비트로 내보낸 모델 폴더(CPU, §41)")
    ap.add_argument("--no-model", action="store_true", help="모델 없이 옛 한글 변환만")
    ap.add_argument("--max-chars", type=int, default=600, help="이야기 잇기의 최대 글자 수 (CPU라면 줄이세요)")
    ap.add_argument("--rate", type=int, default=0, help="한 사용자가 10분에 보낼 수 있는 모델 요청 수 (0 = 제한 없음; 공개할 때 쓰세요)")
    ap.add_argument("--reading", default=None, help="읽기 실험(§44 C5) 폴더: passages.json, old-hangul.woff2; 응답은 responses.jsonl에 쌓임")
    a = ap.parse_args(); OPT.update(max_chars=a.max_chars, rate=a.rate, reading=a.reading)
    if a.device == "cpu":
        import torch; torch.set_num_threads(min(8, torch.get_num_threads()))
    if a.no_model: STATE["error"] = "모델 없이 실행 중입니다 (--no-model). 옛 한글 변환만 됩니다."
    else: threading.Thread(target=boot, args=(a.model, a.device, a.dtype, a.runtime), daemon=True).start()
    print(f"http://{a.host}:{a.port}  (모델: {'없음' if a.no_model else a.model})", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__": main()
