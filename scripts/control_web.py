"""Control page of the research, served by monitor_web.py at /<study key>/control (the study key is itself secret).
Login with the control PIN (stored only as a PBKDF2 hash in ~/.config/ddakji-monitor/control_pin.json; set with
`python3 scripts/control_web.py setpin`). After 5 wrong PINs all logins are refused for 30 s, doubling up to 1 hour.
A login gives an HttpOnly, Secure, SameSite=Strict cookie for 12 hours. Every POST must come over https (the tunnel) with the
header X-Control: 1, so other sites cannot post. Only the fixed operations of queue_ctl.py exist; no free command can be sent."""
import getpass, hashlib, hmac, json, os, secrets, signal, subprocess, sys, threading, time, urllib.request, urllib.error
from pathlib import Path

import inbox
import queue_ctl as qc

PIN = Path.home() / ".config/ddakji-monitor/control_pin.json"
SESSIONS, TTL, _lock = {}, 12 * 3600, threading.Lock()
GUESS = {"wrong": 0, "until": 0.0}
JOBS = {}; SERVE = "http://127.0.0.1:8766"; SERVE_PID = Path("data/slm_serve.pid"); PAUSED_BY_SLM = Path("data/slm_serve.paused_queue")


def slm(path="", body=None, timeout=5):
    """GET (body None) or POST to slm_serve.py; (status code, json) or (0, None) when it is not running."""
    req = urllib.request.Request(SERVE + path, data=None if body is None else json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
    except (urllib.error.URLError, OSError, ValueError): return 0, None


def slm_pid():
    try: pid = int(SERVE_PID.read_text()); os.kill(pid, 0); return pid
    except (OSError, ValueError): return None


def slm_start():
    """Start slm_serve.py only when the GPU queue runs nothing (the 20 GB budget); pause the queue while it serves."""
    if slm_pid(): return "SLM이 이미 켜져 있습니다."
    if not Path("runs/slm/release/adapter.pt").exists(): return "연구용 판이 아직 없습니다 (A단계 판정 뒤 slm_release.py가 만듭니다)."
    if qc.status("gpu").get("current"): return "GPU 대기열에서 학습이 돌고 있어 켜지 않았습니다 (GPU 20 GB 한도). 학습이 끝난 뒤에 켜세요."
    if not qc.status("gpu")["paused"]: qc.pause("gpu"); PAUSED_BY_SLM.write_text(time.strftime("%F %T"))
    env = dict(os.environ, PYTHONPATH="scripts", PYTHONHASHSEED="0", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    subprocess.Popen([".venv-dh/bin/python", "scripts/slm_serve.py"], stdout=open("data/slm/serve.log", "ab"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    qc.log("slm-start"); return "SLM을 켭니다. 모델을 올리는 데 2~3분 걸립니다. 그동안 GPU 대기열은 일시정지됩니다."


def slm_stop():
    pid = slm_pid(); resumed = PAUSED_BY_SLM.exists()
    if pid: os.killpg(pid, signal.SIGTERM); SERVE_PID.unlink(missing_ok=True)
    if resumed: qc.resume("gpu"); PAUSED_BY_SLM.unlink()
    qc.log("slm-stop"); return ("SLM을 껐습니다." if pid else "SLM은 꺼져 있었습니다.") + (" GPU 대기열을 다시 이어 갑니다." if resumed else "")


# ---- more fixed operations for the control panel of the monitoring page (user, 01-01: "웹으로 모든 컨트롤 가능하도록")
import re as _re
import backlog_feed as bf
SERVICES = {"check": ("전체 점검: 멈춘 것 다시 켜기", ["bash", "scripts/ensure_djb.sh"]),
            "demo": ("데모 서버 다시 켜기 (주소는 그대로)", ["bash", "-c", "pkill -f 'ddakjibon_slm.web --runtime openvino'; sleep 2; bash scripts/ensure_djb.sh"])}
TASKS = {"rejudge": ("§31 재판정 (slm_rejudge)", "PYTHONPATH=scripts .venv-dh/bin/python scripts/slm_rejudge.py > data/slm/rejudge-web.log 2>&1"),
         "fdr": ("거짓 발견률 보정 다시 (slm_fdr)", "PYTHONPATH=. .venv-dh/bin/python scripts/slm_fdr.py > data/slm/fdr-web.log 2>&1"),
         "timeline": ("타임라인 다시 만들기", ".venv-dh/bin/python scripts/timeline.py > data/timeline/web.log 2>&1 && .venv-dh/bin/python scripts/timeline_page.py >> data/timeline/web.log 2>&1"),
         "drive": ("오늘 Drive 파일 만들기 (올리기는 세션이)", ".venv-dh/bin/python scripts/drive_daily.py day $(date +%F) > output/drive/web.log 2>&1")}


def backlog():
    fed = set(bf.F.read_text(encoding="utf-8").split("\n")) if bf.F.exists() else set()
    return [dict(name=n, runs=sum(1 for x in l if x.strip() and not x.lstrip().startswith("#")), fed=n in fed) for n, l in bf.blocks()]


def feed(name):
    """Put one pre-designed block at the end of the GPU queue now (the same as backlog_feed.py does when the queue is empty)."""
    hit = next((l for n, l in bf.blocks() if n == name), None)
    if hit is None: raise ValueError("그런 묶음이 없습니다")
    fed = set(bf.F.read_text(encoding="utf-8").split("\n")) if bf.F.exists() else set()
    if name in fed: return f"이미 넣은 묶음입니다: {name}"
    with open(bf.Q, "a", encoding="utf-8") as f: f.write(f"\n# backlog block: {name} (fed from the web {time.strftime('%F %T')})\n" + "\n".join(hit) + "\n")
    with open(bf.F, "a", encoding="utf-8") as f: f.write(name + "\n")
    qc.log("feed", name); return f"GPU 대기열 끝에 넣었습니다: {name}"


def service(name):
    lab, cmd = SERVICES[name]
    subprocess.Popen(cmd, stdout=open("data/ensure.log", "ab"), stderr=subprocess.STDOUT, start_new_session=True); qc.log("service", name)
    return f"실행했습니다: {lab}. 30초쯤 뒤 상태를 보세요."


def push():
    """Commit the progress log and push to the public repository (the same as after a verdict)."""
    cmd = "bash scripts/git_progress.sh once && timeout 300 git push -q origin research"
    subprocess.Popen(["bash", "-c", cmd + " >> data/control_push.log 2>&1; echo \"$(date '+%F %T') push exit $?\" >> data/control_push.log"], start_new_session=True)
    qc.log("push"); return "진행 기록을 커밋하고 GitHub에 올리는 중입니다 (1~2분)."


def task(name):
    lab, line = TASKS[name]; tagged = f"{line}  # web {time.strftime('%m%d-%H%M%S')}"
    with open(qc.QUEUES["cpu"], "a", encoding="utf-8") as f: f.write(tagged + "\n")
    qc.log("task", name); return f"CPU 대기열에 넣었습니다: {lab}"


SECRETISH = _re.compile(r"(key|token|pass|pin)[^\s]*\s*[=:]\s*\S+", _re.I)
def joblog(q):
    cur = qc.current(q)
    if not cur or not qc.log_of(cur["line"]): return []
    return [SECRETISH.sub("[가림]", l) for l in qc.tail(qc.log_of(cur["line"]), 25)]


def setpin(pin):
    salt = secrets.token_bytes(16); h = hashlib.pbkdf2_hmac("sha256", pin.encode(), salt, 300_000)
    PIN.parent.mkdir(parents=True, exist_ok=True, mode=0o700); tmp = PIN.with_suffix(".tmp")
    with os.fdopen(os.open(tmp, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600), "w") as f: json.dump(dict(salt=salt.hex(), hash=h.hex(), n=300_000), f)
    os.replace(tmp, PIN)


def check(pin):
    try: d = json.loads(PIN.read_text())
    except (OSError, ValueError): return False
    return hmac.compare_digest(hashlib.pbkdf2_hmac("sha256", str(pin).encode(), bytes.fromhex(d["salt"]), d["n"]).hex(), d["hash"])


def session(handler):
    for part in handler.headers.get("Cookie", "").split(";"):
        k, _, v = part.strip().partition("=")
        if k == "ctl":
            with _lock:
                exp = SESSIONS.get(v)
                if exp and exp > time.time(): return v
                SESSIONS.pop(v, None)
    return None


def send(handler, code, body, kind="application/json", extra=()):
    data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode()
    handler.send_response(code)
    for k, v in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                 ("X-Frame-Options", "DENY"), ("Referrer-Policy", "no-referrer"), ("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'"), *extra):
        handler.send_header(k, v)
    handler.end_headers(); handler.wfile.write(data)


def get(handler): send(handler, 200, PAGE.encode(), "text/html")


def post(handler, key):
    if handler.headers.get("X-Forwarded-Proto") != "https" or handler.headers.get("X-Control") != "1": return handler.send_error(400)
    size = handler.headers.get("Content-Length", "")
    if not size.isdigit() or int(size) > 65536: return handler.send_error(413)
    try: body = json.loads(handler.rfile.read(int(size)))
    except ValueError: return handler.send_error(400)
    act = str(body.get("action", ""))
    if act == "login":
        with _lock:
            if time.monotonic() < GUESS["until"]: return send(handler, 429, {"error": f"잠김: {int(GUESS['until'] - time.monotonic())}초 뒤에 다시"})
            right = check(body.get("pin", "")); GUESS["wrong"] = 0 if right else GUESS["wrong"] + 1
            if GUESS["wrong"] >= 5: GUESS["until"] = time.monotonic() + min(3600, 30 * 2 ** (GUESS["wrong"] - 5))
            if not right: qc.log("login-wrong"); return send(handler, 403, {"error": "PIN이 틀렸습니다"})
            tok = secrets.token_urlsafe(24); SESSIONS[tok] = time.time() + TTL
        qc.log("login"); return send(handler, 200, {"ok": True}, extra=(("Set-Cookie", f"ctl={tok}; Max-Age={TTL}; Path=/{key}/control; HttpOnly; Secure; SameSite=Strict"),))
    tok = session(handler)
    if not tok: return send(handler, 401, {"error": "로그인이 필요합니다"})
    try:
        if act == "logout":
            with _lock: SESSIONS.pop(tok, None)
            return send(handler, 200, {"ok": True}, extra=(("Set-Cookie", f"ctl=; Max-Age=0; Path=/{key}/control; HttpOnly; Secure; SameSite=Strict"),))
        if act == "status":
            return send(handler, 200, {"queues": {q: qc.status(q) for q in qc.QUEUES}, "presets": {k: v[0] for k, v in qc.PRESETS.items()}, "recent": qc.recent(),
                                       "claude_listening": inbox.connected(),
                                       "thread": [dict(id=m["id"], text=m["text"], state=m["state"], reply=(m["replies"][-1]["text"] if m["replies"] else None)) for m in inbox.thread()[-6:]]})
        if act == "slm_status":
            code, d = slm(); return send(handler, 200, {"running": bool(slm_pid()), "ready": bool(d and d.get("ready")), "info": d, "gpu_busy": bool(qc.status("gpu").get("current")),
                                                       "release": Path("runs/slm/release/card.json").exists()})
        if act == "slm_run":
            if not slm_pid(): return send(handler, 409, {"error": "SLM이 꺼져 있습니다. 먼저 'SLM 켜기'를 누르세요."})
            req = {k: str(body.get(k, ""))[:12000] for k in ("task", "text", "a", "b")}; req["chars"] = int(body.get("chars") or 300)
            jid = secrets.token_hex(6); JOBS[jid] = None; qc.log("slm-run", req["task"])        # the tunnel cuts requests near 100 s: answer at once, the page polls
            def work(j=jid):
                code, d = slm("/", req, timeout=900); JOBS[j] = (code or 502, d or {"error": "SLM이 답하지 않습니다"})
            threading.Thread(target=work, daemon=True).start(); return send(handler, 200, {"job": jid})
        if act == "slm_result":
            r = JOBS.get(str(body.get("job")))
            if r is None: return send(handler, 202 if str(body.get("job")) in JOBS else 404, {"wait": True})
            JOBS.pop(str(body.get("job")), None); return send(handler, r[0], r[1])
        q = body.get("queue")
        if act in ("pause", "resume", "stop") and q in qc.QUEUES: msg = getattr(qc, act)(q)
        elif act in ("skip", "unskip", "retry") and q in qc.QUEUES: msg = qc.mark(q, int(body["n"]), act)
        elif act in ("up", "down") and q in qc.QUEUES: msg = qc.move(q, int(body["n"]), act)
        elif act == "add" and body.get("preset") in qc.PRESETS: msg = qc.add(body["preset"])
        elif act == "backlog": return send(handler, 200, {"blocks": backlog()})
        elif act == "feed": msg = feed(str(body.get("name", "")))
        elif act == "service" and body.get("name") in SERVICES: msg = service(body["name"])
        elif act == "push": msg = push()
        elif act == "joblog" and q in qc.QUEUES: return send(handler, 200, {"lines": joblog(q)})
        elif act == "tasks": return send(handler, 200, {"tasks": [dict(id=k, label=v[0]) for k, v in TASKS.items()]})
        elif act == "task" and body.get("name") in TASKS: msg = task(body["name"])
        elif act == "slm_start": msg = slm_start()
        elif act == "slm_stop": msg = slm_stop()
        elif act == "ask":
            text = str(body.get("text", "")).strip()[:2000]
            if not text: return send(handler, 400, {"error": "빈 지시"})
            i = inbox.add(text); qc.log("ask", f"#{i}"); msg = f"Claude 세션에 보냈습니다 (#{i}). 세션이 inbox를 보고 있을 때 답이 옵니다."
        else: return send(handler, 400, {"error": "모르는 조작"})
    except (ValueError, KeyError, TypeError) as e:
        return send(handler, 400, {"error": str(e)})
    return send(handler, 200, {"ok": True, "message": msg})


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><meta name="referrer" content="no-referrer"><title>연구 제어</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f8;--card:#fff;--fg:#1b1f24;--sub:#5c6670;--line:#e3e7ea;--acc:#1f6f8b;--ok:#2e7d4f;--bad:#b3261e;--warn:#9a6700}
@media(prefers-color-scheme:dark){:root{--bg:#121416;--card:#1c1f22;--fg:#e6e9ec;--sub:#9aa4ad;--line:#2c3136;--acc:#5fb3d3;--ok:#6cc08b;--bad:#f2867e;--warn:#e3b341}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif}
main{max-width:860px;margin:0 auto;padding:16px}h1{font-size:20px;margin:4px 0 12px}h2{font-size:16px;margin:0 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin:0 0 14px}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:8px;padding:6px 12px;cursor:pointer;min-height:36px}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}button.danger{color:var(--bad);border-color:var(--bad)}
button:disabled{opacity:.4;cursor:default}.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.sub{color:var(--sub);font-size:13px}.pill{display:inline-block;border-radius:99px;padding:0 8px;font-size:12px;border:1px solid var(--line)}
.ok{color:var(--ok)}.bad{color:var(--bad)}.warn{color:var(--warn)}.run{color:var(--acc);font-weight:600}
table{width:100%;border-collapse:collapse;font-size:13px}td{border-top:1px solid var(--line);padding:5px 4px;vertical-align:middle}
td.b{white-space:nowrap;text-align:right}td.b button{min-height:30px;padding:2px 8px;font-size:12px}
pre{white-space:pre-wrap;word-break:break-all;font-size:12px;color:var(--sub);margin:6px 0 0}
input,textarea,select{font:inherit;padding:8px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg)}
textarea{width:100%;box-sizing:border-box;min-height:70px}#msg{min-height:22px;margin:8px 0}.hide{display:none}
details summary{cursor:pointer;color:var(--sub);font-size:13px}
</style></head><body><main>
<h1>딱지본 연구 제어</h1>
<div id="login" class="card hide"><h2>로그인</h2><div class="row"><input id="pin" type="password" inputmode="numeric" autocomplete="current-password" placeholder="PIN" size="8"><button class="primary" onclick="login()">들어가기</button></div><div class="sub">틀린 PIN이 5번이면 잠깁니다.</div></div>
<div id="panel" class="hide">
<div class="row" style="justify-content:space-between"><span class="sub" id="when"></span><span class="row"><button onclick="load()">새로고침</button><button onclick="logout()">나가기</button></span></div>
<div id="msg"></div>
<div id="queues"></div>
<div class="card"><h2>작업 넣기</h2><div class="row" id="presets"></div><div class="sub">정해 둔 작업만 넣을 수 있습니다. 대기열 끝에 들어갑니다.</div></div>
<div class="card" id="slmcard"><h2>딱지본 SLM 실행 <span id="slmstate" class="pill"></span></h2>
<div class="row" style="margin-bottom:8px"><button class="primary" onclick="slmOn()">SLM 켜기</button><button onclick="slmOff()">끄기</button><span class="sub" id="slminfo"></span></div>
<div class="row"><select id="task" onchange="taskUI()"><option value="continue">이야기 잇기</option><option value="read">인물·관계 판독</option><option value="tie">두 인물의 관계 종류</option></select>
<input id="ta" placeholder="인물 1" size="8" class="hide"><input id="tb" placeholder="인물 2" size="8" class="hide"><input id="chars" type="number" value="300" min="50" max="600" step="50" title="이을 글자 수" style="width:80px"></div>
<textarea id="stext" style="min-height:140px;margin-top:8px" maxlength="12000" placeholder="딱지본 본문을 붙여 넣으세요. 옛 한글은 표준 옛한글 자모로 써도 됩니다."></textarea>
<div class="row" style="margin-top:8px"><button class="primary" id="go" onclick="slmRun()">실행</button><span class="sub" id="slmwait"></span></div>
<div id="sout" style="margin-top:8px"></div>
<div class="sub">켜 있는 동안 GPU 대기열은 쉬고, 끄면 이어 갑니다. 한 시간 동안 요청이 없으면 저절로 꺼집니다.</div></div>
<div class="card"><h2>Claude에게 지시</h2><textarea id="ask" maxlength="2000" placeholder="예: A2 결과가 나오면 보고, 8B는 건너뛰기"></textarea><div class="row" style="margin-top:8px"><button class="primary" onclick="ask()">보내기</button></div><div id="thread" class="sub"></div></div>
<div class="card"><h2>최근 조작</h2><pre id="recent"></pre></div>
</div></main>
<script>
const NAMES={gpu:"GPU 대기열",cpu:"CPU 대기열"},STATE={ok:["끝","ok"],failed:["실패","bad"],skipped:["건너뜀","warn"],stopped:["중지","bad"],running:["실행 중","run"],waiting:["대기","sub"]};
const $=id=>document.getElementById(id);
async function call(action,extra){const r=await fetch(location.pathname.replace(/\/$/,""),{method:"POST",headers:{"Content-Type":"application/json","X-Control":"1"},body:JSON.stringify({action,...extra}),credentials:"same-origin"});let d={};try{d=await r.json()}catch(e){}return [r.status,d]}
function say(t,bad){$("msg").textContent=t||"";$("msg").className=bad?"bad":"ok"}
function show(on){$("login").classList.toggle("hide",on);$("panel").classList.toggle("hide",!on)}
async function login(){const [s,d]=await call("login",{pin:$("pin").value});$("pin").value="";if(s==200){show(true);load()}else say(d.error||("오류 "+s),true)}
async function logout(){await call("logout");show(false)}
function dur(s){const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+"시간 ":"")+m+"분"}
function esc(t){return String(t).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
async function act(action,queue,n,confirmText){if(confirmText&&!confirm(confirmText))return;const [s,d]=await call(action,{queue,n});say(d.message||d.error||("오류 "+s),s!=200);load()}
async function load(){const [s,d]=await call("status");if(s==401){show(false);return}slmLoad();if(s!=200){say(d.error||("오류 "+s),true);return}show(true);
 $("when").textContent="갱신 "+new Date().toLocaleTimeString("ko-KR");let h="";
 for(const [q,v] of Object.entries(d.queues)){
  h+=`<div class="card"><h2>${NAMES[q]} <span class="pill ${v.manager_alive?"ok":"bad"}">${v.manager_alive?"실행기 살아 있음":"실행기 확인 안 됨"}</span> ${v.paused?'<span class="pill warn">일시정지</span>':""}</h2>`;
  if(v.current)h+=`<div><span class="run">실행 중:</span> ${esc(v.current.label)} · ${dur(v.current.seconds)}째</div><pre>${esc(v.current.log.join("\n"))}</pre>`;else h+=`<div class="sub">돌고 있는 작업 없음 · 대기 ${v.waiting}개</div>`;
  h+=`<div class="row" style="margin:10px 0">${v.paused?`<button class="primary" onclick="act('resume','${q}')">재개</button>`:`<button onclick="act('pause','${q}',null,'다음 작업부터 시작하지 않습니다. 지금 작업은 끝까지 합니다.')">일시정지</button>`}
   <button class="danger" ${v.current?"":"disabled"} onclick="act('stop','${q}',null,'지금 작업을 중지합니다. 다시 시도하지 않습니다. 계속할까요?')">지금 작업 중지</button></div>`;
  const rows=v.rows.filter(r=>r.state!="ok"),done=v.rows.length-rows.length;
  h+=`<details ${rows.length?"open":""}><summary>대기·실행·실패 ${rows.length}줄 (끝난 ${done}줄 숨김)</summary><table>`;
  for(const r of rows){const [t,c]=STATE[r.state]||[r.state,""];let b="";
   if(r.state=="waiting")b=`<button onclick="act('up','${q}',${r.n})">▲</button><button onclick="act('down','${q}',${r.n})">▼</button><button onclick="act('skip','${q}',${r.n},'이 줄을 건너뜁니다.')">건너뛰기</button>`;
   if(r.state=="skipped")b=`<button onclick="act('unskip','${q}',${r.n})">되살리기</button>`;
   if(r.state=="failed"||r.state=="stopped")b=`<button onclick="act('retry','${q}',${r.n},'이 줄을 다시 실행합니다.')">다시 실행</button>`;
   h+=`<tr><td><span class="${c}">${t}</span></td><td title="${esc(r.line)}">${esc(r.label)}</td><td class="b">${b}</td></tr>`}
  h+=`</table></details><details><summary>실행기 기록</summary><pre>${esc(v.log.join("\n"))}</pre></details></div>`}
 $("queues").innerHTML=h;
 $("presets").innerHTML=Object.entries(d.presets).map(([k,l])=>`<button onclick="addp('${k}','${esc(l)}')">${esc(l)}</button>`).join("");
 $("recent").textContent=d.recent.join("\n");
 $("thread").innerHTML=(d.claude_listening?'<div class="ok">Claude 세션이 지시를 기다리는 중</div>':'<div class="warn">Claude 세션이 지금 지시를 보고 있지 않습니다 (보낸 지시는 쌓여 있다가 처리됩니다)</div>')+d.thread.map(m=>`<div style="margin-top:6px"><b>#${m.id}</b> ${esc(m.text)}${m.reply?`<br>↳ ${esc(m.reply)}`:` <span class="pill">${esc(m.state||"대기")}</span>`}</div>`).join("")}
async function addp(k,l){if(!confirm(l+" 작업을 대기열 끝에 넣습니다."))return;const [s,d]=await call("add",{preset:k});say(d.message||d.error,s!=200);load()}
async function ask(){const t=$("ask").value.trim();if(!t)return;const [s,d]=await call("ask",{text:t});if(s==200)$("ask").value="";say(d.message||d.error,s!=200);load()}
async function slmLoad(){const [s,d]=await call("slm_status");if(s!=200)return;const st=$("slmstate");
 if(d.ready){st.textContent="준비됨";st.className="pill ok"}else if(d.running){st.textContent=(d.info&&d.info.error)||"올리는 중";st.className="pill warn"}else{st.textContent="꺼짐";st.className="pill"}
 $("slminfo").textContent=d.ready&&d.info?("판독: "+d.info.loaded.read+" · 관계: "+d.info.loaded.tie):(!d.release?"연구용 판이 아직 없습니다":d.gpu_busy?"GPU 학습 중이라 켤 수 없습니다":"")}
function taskUI(){const t=$("task").value;$("ta").classList.toggle("hide",t!="tie");$("tb").classList.toggle("hide",t!="tie");$("chars").classList.toggle("hide",t!="continue")}
async function slmOn(){const [s,d]=await call("slm_start");say(d.message||d.error,s!=200);slmLoad();setTimeout(slmLoad,60000);setTimeout(slmLoad,150000)}
async function slmOff(){if(!confirm("SLM을 끕니다."))return;const [s,d]=await call("slm_stop");say(d.message||d.error,s!=200);slmLoad()}
async function slmRun(){const t=$("task").value;$("go").disabled=true;$("slmwait").textContent="실행 중… (판독은 1~2분)";$("sout").innerHTML="";
 let [s,d]=await call("slm_run",{task:t,text:$("stext").value,a:$("ta").value,b:$("tb").value,chars:+$("chars").value});
 if(s==200&&d.job){const j=d.job;for(;;){await new Promise(r=>setTimeout(r,3000));[s,d]=await call("slm_result",{job:j});if(s!=202)break}}
 $("go").disabled=false;$("slmwait").textContent="";
 if(s!=200){$("sout").innerHTML=`<div class="bad">${esc(d.error||("오류 "+s))}</div>`;return}let h="";
 if(t=="continue")h=`<pre style="color:inherit;font-size:14px">${esc(d.text)}</pre>`;
 if(t=="read"){const o=d.parsed;if(o){h+="<b>인물</b><table>"+(o.people||[]).map(p=>`<tr><td>${esc(p.name)}</td><td>${esc(p.who||"")}</td><td>${esc(p.sex||"")}</td><td>${esc(p.side||"")}</td></tr>`).join("")+"</table>";
  h+="<b>관계</b><table>"+(o.ties||[]).map(x=>`<tr><td>${esc(x.a)} – ${esc(x.b)}</td><td>${esc(x.tie)}</td><td>${esc(x.what||"")}</td><td class="sub">${esc(x.quote||"")}</td></tr>`).join("")+"</table>"}
  else h=`<div class="warn">JSON으로 읽지 못했습니다.</div><pre>${esc(d.reply)}</pre>`}
 if(t=="tie")h="<table>"+d.ranked.slice(0,5).map(([k,v])=>`<tr><td>${esc(k)}</td><td class="b">${(v*100).toFixed(1)}%</td></tr>`).join("")+"</table>";
 $("sout").innerHTML=h+`<div class="sub">${d.seconds}초 · 쓴 판: ${esc(d.adapter)}${d.converted?" · 옛한글 자모를 PUA 표기로 바꿈":""}</div>`}
taskUI();setInterval(()=>{if(!$("panel").classList.contains("hide"))slmLoad()},30000);
$("pin").addEventListener("keydown",e=>{if(e.key=="Enter")login()});
load();setInterval(()=>{if(!$("panel").classList.contains("hide"))load()},20000);
</script></body></html>"""


if __name__ == "__main__":
    if sys.argv[1:2] == ["setpin"]:
        a = getpass.getpass("새 PIN: ").strip()
        if getpass.getpass("한 번 더: ").strip() != a: sys.exit("두 PIN이 다릅니다.")
        setpin(a); print("바꾸었습니다. 서버를 다시 띄울 필요는 없습니다.")
