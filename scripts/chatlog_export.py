"""이 세션의 채팅 기록(사용자 메시지 + Claude 답변 본문)을 docx로 내보낸다.
도구 호출·결과와 시스템 안내는 뺀다. 비밀값(PIN, 주소 키, API 키 꼴)은 가린다."""
import json, re, sys
from pathlib import Path
from docx import Document
from docx.shared import Pt

SRC = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(Path(__file__).parent)); from mask import mask
SECRETS = [(re.compile(r"<system-reminder>.*?</system-reminder>", re.S), ""),
           (re.compile(r"<(ide_selection|ide_opened_file)>.*?</\1>", re.S), "")]

def clean(t):
    for p, r in SECRETS: t = p.sub(r, t)
    return mask(t).strip()

rows = []
for line in SRC.open(encoding="utf-8"):
    try: o = json.loads(line)
    except Exception: continue
    if o.get("type") not in ("user", "assistant") or o.get("isSidechain"): continue
    if o.get("isMeta") or o.get("isCompactSummary"): continue
    m = o.get("message") or {}; c = m.get("content"); ts = (o.get("timestamp") or "")[:16].replace("T", " ")
    parts = [c] if isinstance(c, str) else [b.get("text", "") for b in (c or []) if isinstance(b, dict) and b.get("type") == "text"]
    t = clean("\n".join(parts))
    if not t or t.startswith("<command-") or "SYSTEM NOTIFICATION" in t or t.startswith("<task-notification"): continue
    rows.append((o["type"], ts, t))

d = Document(); st = d.styles["Normal"]; st.font.size = Pt(10)
d.add_heading("딱지본 연구 세션 채팅 기록", 0)
d.add_paragraph(f"원본 세션 {SRC.stem[:8]} · 메시지 {len(rows)}개 · 시각은 UTC. 도구 호출과 결과는 빠져 있고, 비밀값은 [PIN]·[주소키]로 가렸습니다.")
for who, ts, t in rows:
    d.add_heading(("사용자" if who == "user" else "Claude") + f"  {ts}", 2)
    for para in t.split("\n"):
        d.add_paragraph(para)
d.save(OUT)
print(len(rows), sum(1 for r in rows if r[0] == "user"), OUT.stat().st_size)
