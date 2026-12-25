"""Study ⑪: the release SLM behind the control page (control_web.py, PIN login). Listens on 127.0.0.1:8766 only; the page forwards to it.
Three fixed tasks, no free code:
  continue  the SLM continues a passage (sampling, at most 600 characters)
  read      people and ties of a passage as JSON (the C-a SFT adapter when there is one, else the release SLM with the prompt only)
  tie       the tie type of two named people in a passage: the 15 types ranked (the C-b SFT adapter when there is one)
Old Hangul may be typed in standard conjoining jamo; runs of jamo that match a Hanyang PUA character are turned into it (the SLM's spelling).
GPU memory capped at 20 GB. Stops itself after IDLE seconds without a request (and resumes the GPU queue if control_web paused it).
Run from the repository root: PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_serve.py   (SLM_REL=folder for another release, e.g. a test)"""
import os; [os.environ.setdefault(k, "8") for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")]
import json, re, threading, time, unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PORT, IDLE = 8766, int(os.environ.get("SLM_IDLE", 3600)); LOCK = threading.Lock(); STATE = {"ready": False, "last": time.time(), "error": None, "loaded": {}}
JAMO = re.compile("[\u1100-\u11ff\ua960-\ua97f\ud7b0-\ud7ff]+")


def to_pua():
    """Inverse of data/openai/pua2jamo.json: a run of conjoining jamo -> its Hanyang PUA character (the longest runs first)."""
    m = json.loads(Path("data/openai/pua2jamo.json").read_text(encoding="utf-8")); inv = {}
    for p, j in m.items(): inv.setdefault(unicodedata.normalize("NFC", j), p)
    return inv


def spell(text, inv):
    def one(run):
        out, s = [], run.group(0)
        while s:
            for n in range(min(5, len(s)), 0, -1):
                if s[:n] in inv: out.append(inv[s[:n]]); s = s[n:]; break
            else: out.append(s[0]); s = s[1:]
        return "".join(out)
    return JAMO.sub(one, unicodedata.normalize("NFC", text))      # modern syllables stay composed; only runs of old-Hangul jamo are looked up


def load():
    import torch, slm_distill as sd
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / torch.cuda.get_device_properties(0).total_memory))
    m = sd.model("slm"); m.net.eval()
    base = {n: p.detach().cpu().clone() for n, p in m.net.named_parameters() if p.requires_grad}
    pick = lambda names: next((Path("runs/slm/distill") / f"{n}.pt" for n in names if (Path("runs/slm/distill") / f"{n}.pt").exists()), None)
    ad = {"continue": None, "read": pick(["Ca-sft-slm-gemma", "Ca-sft-slm-qwen"]), "tie": pick(["Cb-sft-slm"])}
    STATE.update(m=m, sd=sd, base=base, adapters=ad, inv=to_pua(), current="release", ready=True,
                 loaded={k: (v.stem if v else "연구용 판(프롬프트만)") for k, v in ad.items()}, setting=m.setting)


def use(task):
    """Copy the task's trained parts into the model (the release parts for 'continue' or when the task has no SFT adapter)."""
    import torch
    path = STATE["adapters"][task]; want = path.stem if path else "release"
    if STATE["current"] == want: return
    state = STATE["base"] if not path else torch.load(path, map_location="cpu", weights_only=False); names = dict(STATE["m"].net.named_parameters())
    with torch.no_grad():
        for n, v in state.items():
            if n in names: names[n].copy_(v.to(names[n].device, names[n].dtype))
    STATE["current"] = want


def run(req):
    import torch, numpy as np
    m, sd = STATE["m"], STATE["sd"]; task = req.get("task"); text = spell(str(req.get("text", "")), STATE["inv"])
    if task not in ("continue", "read", "tie"): raise ValueError("모르는 과제")
    if not text.strip(): raise ValueError("본문이 비었습니다")
    use(task); t0 = time.time()
    if task == "continue":
        n = max(50, min(600, int(req.get("chars", 300)))); out = dict(text=m.write(text[-3000:], n))
    elif task == "read":
        x = torch.tensor([m.rep.encode(sd.HEAD_A.format(text[:6000]))], device="cuda")
        with torch.inference_mode(): y = m.net.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=1500, do_sample=False, pad_token_id=m.tok.eos_token_id)
        reply = m.rep.decode(y[0, x.shape[1]:].tolist()); out = dict(reply=reply, parsed=sd.parse(reply))
    else:
        a, b = spell(str(req.get("a", "")), STATE["inv"]).strip(), spell(str(req.get("b", "")), STATE["inv"]).strip()
        if not a or not b: raise ValueError("두 인물 이름이 필요합니다")
        head = m.rep.encode(sd.ASK_B.format(p=text[:1500], a=a, b=b))
        with torch.no_grad(): s = np.array([sd.seq_logp(m, head, m.rep.encode(t))[0] for t in sd.TYPES])
        pr = np.exp(s - s.max()); pr /= pr.sum(); out = dict(ranked=[[sd.TYPES[i], round(float(pr[i]), 3)] for i in np.argsort(-pr)])
    out.update(seconds=round(time.time() - t0, 1), adapter=STATE["current"], converted=text != str(req.get("text", ""))); return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def reply(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode(); self.send_response(code); self.send_header("Content-Type", "application/json; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        STATE["last"] = time.time()
        self.reply(200, dict(ready=STATE["ready"], error=STATE["error"], loaded=STATE["loaded"], setting=STATE.get("setting"), idle_stop_min=IDLE // 60))

    def do_POST(self):
        STATE["last"] = time.time()
        if not STATE["ready"]: return self.reply(503, {"error": STATE["error"] or "모델을 올리는 중입니다 (2~3분)"})
        try: req = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 65536)))
        except ValueError: return self.reply(400, {"error": "잘못된 요청"})
        if not LOCK.acquire(timeout=1): return self.reply(429, {"error": "다른 요청을 처리하는 중입니다. 잠시 뒤에 다시."})
        try: return self.reply(200, run(req))
        except ValueError as e: return self.reply(400, {"error": str(e)})
        except Exception as e: return self.reply(500, {"error": f"{type(e).__name__}: {e}"[:300]})
        finally: STATE["last"] = time.time(); LOCK.release()


def idle():
    while True:
        time.sleep(30)
        if time.time() - STATE["last"] > IDLE and not LOCK.locked():
            mark = Path("data/slm_serve.paused_queue")
            if mark.exists():
                import subprocess; subprocess.run(["python3", "scripts/queue_ctl.py", "resume", "gpu"], check=False); mark.unlink()
            Path("data/slm_serve.pid").unlink(missing_ok=True); os._exit(0)


if __name__ == "__main__":
    Path("data/slm_serve.pid").write_text(str(os.getpid()))
    threading.Thread(target=idle, daemon=True).start()
    def boot():
        try: load()
        except Exception as e: STATE["error"] = f"불러오기 실패: {type(e).__name__}: {e}"[:300]
    threading.Thread(target=boot, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
