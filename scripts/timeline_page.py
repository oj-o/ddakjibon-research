"""Timeline page from data/timeline/timeline.json -> data/timeline/page/index.html (self-contained)."""
import json
from pathlib import Path

o = json.load(open("data/timeline/timeline.json"))
STUDY = {"add": "추리소설 보완", "open": "추리소설 공개모델", "dh": "유형·관계", "genre": "유형·관계", "br": "경계·재사용", "nv": "서사·언어모델"}
for s in o["stages"]: s["study"] = STUDY[s["key"].split("-")[0]]
data = dict(stages=o["stages"], events=o["events"], hourly={k: v for k, v in o["hourly"].items()}, work=o["work"], gaps=o["gaps"], plan=o["plan"], days=o["days"], gemma=o["gemma"],
            made=o["made"], now=o["now"], busy=o["busy_hours"], span=o["span_hours"], share=o["busy_share"], fails=o["failures"], running=o["running"])
J = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
run = o["running"][0] if o["running"] else None
idle = round(sum(g["hours"] for g in o["gaps"]), 1); lost = next((g["hours"] for g in o["gaps"] if "끊겨" in g["why"]), 0)

HTML = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>딱지본 연구 타임라인</title>
<meta name="claude:search" content="딱지본 연구 과정을 시간순으로 보여 주는 타임라인과 시계열 분석 페이지. 연구 단계의 막대 일정표, 연구자 요청과 실패·고침·발견 표시, 시간당 처리량 선 그래프, 예상과 실제 시간 비교, 시간순 기록 표가 있다. 간트 차트, 작업 일지, 연구 일정 분석.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;600;700&family=Noto+Sans+KR:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#e7e4df,#171513);--panel:light-dark(#fff,#211e1b);--ink:light-dark(#191714,#efebe6);--soft:light-dark(#5e5a54,#a8a29a);--line:light-dark(#cfcac2,#3a3531);--bar:light-dark(#3d3a36,#cfc9c0);--acc:light-dark(#c8371e,#ff6a4d);--s1:light-dark(#257de0,#338ced);--s2:light-dark(#f47230,#e76624);--s3:light-dark(#00b894,#00a888);--s4:light-dark(#f2a600,#d28e05)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Schibsted Grotesk","Noto Sans KR",sans-serif;overflow-x:clip}}
.scroll{{overflow-x:auto}}main{{max-width:1240px;margin:auto;padding:28px 16px 60px}}
h1{{font-size:clamp(28px,4.4vw,46px);line-height:1.08;margin:0 0 10px;font-weight:700;max-width:22em}}
h2{{font-size:24px;line-height:1.2;margin:44px 0 6px}}p{{max-width:70ch}}.sub{{color:var(--soft);font-size:14px}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:2px;margin:22px 0;background:var(--line);border:2px solid var(--line)}}
.figs div{{background:var(--panel);padding:14px 16px}}.figs b{{display:block;font-size:34px;line-height:1.1}}.figs .hot b{{color:var(--acc)}}
.panel{{background:var(--panel);padding:18px 16px;border-top:3px solid var(--ink)}}
.gantt{{position:relative}}.lane{{display:grid;grid-template-columns:9.5em 1fr;align-items:center;border-bottom:1px solid var(--line);min-height:30px}}
.lane>span{{font-size:13px;color:var(--soft);padding-right:8px}}.track{{position:relative;height:26px}}
.seg{{position:absolute;top:5px;height:16px;background:var(--bar);border-radius:4px;min-width:3px;cursor:default}}.seg.run{{background:var(--acc)}}
.gap{{position:absolute;top:0;bottom:0;background:repeating-linear-gradient(135deg,transparent 0 5px,color-mix(in srgb,var(--acc) 22%,transparent) 5px 7px)}}
.tick{{position:absolute;top:4px;width:12px;height:18px;margin-left:-6px;display:grid;place-items:center;font-size:12px;cursor:default;color:var(--ink)}}
.tick.bad{{color:var(--acc);font-weight:700}}.axis{{position:relative;height:22px;margin-left:9.5em;font-size:12px;color:var(--soft)}}.axis i{{position:absolute;font-style:normal;transform:translateX(-50%);white-space:nowrap}}
.daygrid{{position:absolute;top:0;bottom:22px;left:9.5em;right:0;pointer-events:none}}.daygrid i{{position:absolute;top:0;bottom:0;border-left:1px dashed var(--line)}}
.key{{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px;color:var(--soft);margin:10px 0 0}}.key i{{display:inline-block;width:18px;height:10px;border-radius:3px;vertical-align:middle;margin-right:6px;background:var(--bar)}}
#tip{{position:fixed;z-index:9;max-width:320px;background:var(--ink);color:var(--bg);padding:8px 10px;font-size:13px;line-height:1.4;border-radius:4px;pointer-events:none;display:none}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:24px}}
.rows{{display:grid;gap:8px;margin-top:10px}}.row{{display:grid;grid-template-columns:minmax(0,13em) 1fr 4em;gap:10px;align-items:center;font-size:14px}}
.bars{{position:relative;height:22px}}.bars i{{position:absolute;left:0;height:9px;border-radius:0 4px 4px 0}}.bars .p{{top:0;background:var(--line)}}.bars .r{{top:12px;background:var(--bar)}}.bars .r.over{{background:var(--acc)}}
.row b{{text-align:right}}
svg{{display:block;width:100%;height:260px;overflow:visible}}svg text{{fill:var(--soft);font-size:12px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}}th{{font-weight:600;border-bottom:2px solid var(--ink)}}
td:first-child{{white-space:nowrap}}.k{{font-weight:600}}.k.bad{{color:var(--acc)}}
.chips{{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}}.chips button{{font:inherit;font-size:14px;min-height:44px;padding:0 14px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:22px;cursor:pointer}}
.chips button[aria-pressed=true]{{background:var(--ink);color:var(--bg);border-color:var(--ink)}}button:focus-visible{{outline:3px solid var(--acc);outline-offset:2px}}
ul.find{{padding-left:1.1em}}ul.find li{{margin:6px 0;max-width:75ch}}
@media(max-width:600px){{table{{font-size:13px}}.stack thead{{display:none}}.stack tr{{display:grid;padding-block:10px}}.stack td{{display:flow-root;border:0;padding:3px 0;padding-inline-start:5em;text-align:start;white-space:normal}}.stack td::before{{content:attr(data-l);float:inline-start;width:4.5em;margin-inline-start:-5em;color:var(--soft)}}.lane{{grid-template-columns:6.5em 1fr}}.axis,.daygrid{{margin-left:6.5em;left:6.5em}}.axis{{left:0}}.row{{grid-template-columns:1fr 3.5em}}.row .bars{{grid-column:1/-1;grid-row:2}}}}
</style><script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script></head><body><main>
<h1>계산이 돈 시간은 {o['busy_share']:.0%}, 가장 긴 공백 {lost}시간은 세션이 끊겨서였다</h1>
<p class="sub">유형·관계 연구를 시작한 12-18 17:03부터 {o['made']}까지 {o['span_hours']}시간을 쟀다. 연구자의 요청 기록, 작업 상태 파일, 실행 기록, 모델 서버 기록, 손으로 적은 사건을 모았다. 10분마다 다시 만든다.</p>
<div class="figs"><div><b>{o['busy_hours']}시간</b>계산이 돈 시간 / {o['span_hours']}시간</div><div class="hot"><b>{idle}시간</b>한 시간 넘게 아무것도 돌지 않은 시간 ({len(o['gaps'])}번)</div><div><b>{o['failures']}건</b>실패와 문제 기록</div><div><b>{f"{run['done']/run['total']:.0%}" if run else "없음"}</b>{(run['title'] + f" {int(run['done'])}/{int(run['total'])}") if run else "실행 중인 단계"}</div></div>
<section class="panel"><div class="gantt" id="gantt"></div>
<div class="key"><span><i></i>끝난 단계</span><span><i style="background:var(--acc)"></i>실행 중</span><span><i style="background:repeating-linear-gradient(135deg,transparent 0 4px,color-mix(in srgb,var(--acc) 40%,transparent) 4px 6px)"></i>계산 공백(1시간 이상)</span><span>● 연구자 요청</span><span style="color:var(--acc)">✕ 실패·문제</span><span>◆ 고침·설계</span><span>★ 발견</span></div>
<p class="sub">막대와 표시에 마우스를 올리면 내용이 나온다. 12-15~12-17은 추리소설 연구다.</p></section>

<h2>연구는 이렇게 흘러왔다</h2><div id="phases"></div>

<div class="two">
<section><h2>모델이 시간당 처리한 건수</h2><p class="sub">한 시간에 끝낸 질문 수. 단계 처음에 많고 끝으로 갈수록 준다. 남은 책이 길고 동시에 처리할 일이 줄기 때문이다.</p><svg id="thru" role="img" aria-label="시간당 처리 건수 선 그래프"></svg><div class="key" id="thruKey"></div></section>
<section><h2>Gemma가 느렸던 이유는 둘이었다</h2><p>모델 일부를 주메모리에 둔 12-18 23시~12-19 15시에 유형별 질문은 시간당 105건에서 27건으로 줄었다. 15:17에 GPU에 모두 올리자 42~53건으로 올랐다(약 1.6배).</p><p>그러나 GPU에 모두 올린 인물 관계 단계도 100건에서 31건으로 줄었다. 느려진 원인의 일부는 메모리가 아니라 단계 끝의 긴 책들이다. 한 건의 응답 시간은 전후가 비슷했다(중앙값 132초→139초). 동시에 처리하는 수가 늘어난 것이 빨라진 이유다.</p>
<h2>예상과 실제</h2><p class="sub">첫 예상(회색)과 실제 시간(검정, 넘친 단계는 붉은색).</p><div class="rows" id="plan"></div></section>
</div>

<h2>하루에 계산이 돈 시간</h2><div class="rows" id="days"></div>

<h2>중간에 나온 결과</h2><ul class="find" id="finds"></ul>

<h2>시간순 기록</h2><div class="chips" id="chips"></div>
<div class="scroll"><table class="stack"><thead><tr><th>시각</th><th>구분</th><th>내용</th></tr></thead><tbody id="log"></tbody></table></div>
<p class="sub" id="made"></p>
<div id="tip" role="tooltip"></div>
<script>
{{
const D={J};
const $=i=>document.getElementById(i),esc=s=>String(s).replace(/[&<>"']/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[c]));
const T0=Date.UTC(2026,11,15,0)/1000-9*3600,T1=D.now+3600,X=t=>((t-T0)/(T1-T0)*100).toFixed(3)+"%";
const lanes=["요청","추리소설 보완","추리소설 공개모델","유형·관계","경계·재사용","서사·언어모델","사건"];
const mark={{"요청":"●","실패":"✕","문제":"✕","고침":"◆","설계":"◆","재시작":"◆","발견":"★"}};
let g=lanes.map(l=>{{let inner="";
 if(l==="요청")inner=D.events.filter(e=>e.kind==="요청").map(e=>`<span class="tick" style="left:${{X(e.ts)}}" data-tip="${{esc(e.t+" 요청: "+e.text)}}">●</span>`).join("");
 else if(l==="사건")inner=D.gaps.map(x=>{{const a=Date.parse("2026-"+x.start.replace(" ","T")+":00+09:00")/1000,b=Date.parse("2026-"+x.end.replace(" ","T")+":00+09:00")/1000;return `<span class="gap" style="left:${{X(a)}};width:${{((b-a)/(T1-T0)*100).toFixed(3)}}%" data-tip="${{esc(x.start+"~"+x.end+" 계산 공백 "+x.hours+"시간: "+x.why)}}"></span>`}}).join("")+D.events.filter(e=>"실패 문제 고침 설계 발견".includes(e.kind)).map(e=>`<span class="tick ${{e.kind==="실패"||e.kind==="문제"?"bad":""}}" style="left:${{X(e.ts)}}" data-tip="${{esc(e.t+" "+e.kind+": "+e.text)}}">${{mark[e.kind]}}</span>`).join("");
 else inner=D.stages.filter(s=>s.study===l).map(s=>`<span class="seg ${{s.state==="running"?"run":""}}" style="left:${{X(s.t0)}};width:${{Math.max(.25,(s.t1-s.t0)/(T1-T0)*100).toFixed(3)}}%" data-tip="${{esc(s.title+" · "+s.start+"~"+s.end+" · "+s.hours+"시간"+(s.state==="running"?" · 진행 "+Math.round(s.done)+"/"+Math.round(s.total):""))}}"></span>`).join("");
 return `<div class="lane"><span>${{l}}</span><div class="track">${{inner}}</div></div>`}}).join("");
const days=[];for(let t=T0;t<T1;t+=86400)days.push(t);
$("gantt").innerHTML=`<div class="daygrid">${{days.map(t=>`<i style="left:${{X(t)}}"></i>`).join("")}}</div>`+g+`<div class="axis">${{days.map(t=>`<i style="left:${{X(t+43200)}}">${{new Date((t+9*3600)*1000).toISOString().slice(5,10)}}</i>`).join("")}}</div>`;
const phases=[["12-15~12-17","추리소설 연구","문자 언어모델을 학습하고, OpenAI API와 공개 모델 4종으로 채점을 견주었다. 12-17에 OpenAI 사용을 멈췄다."],["12-18","유형·관계 연구 시작","303책으로 분류, 군집, 신경망을 돌렸다(2시간). 공개 모델이 GPU 메모리를 얻지 못해 세 번 실패했다."],["12-18~12-20","공개 모델의 읽기","유형별 질문과 인물 관계를 두 모델로 물었다. Gemma가 예상의 5.5배 걸렸다. 12-20 02:09에 모두 끝났다."],["12-19~12-20","경계와 재사용","경계 연구가 코드 오류로 멈췄으나 세션이 끊겨 8시간 뒤에야 고쳤다. 재사용 찾기는 프로세스를 나눠 7분 만에 끝났다."],["12-20~12-21","서사·모델 연구와 20시간 공백","걸음 수 시험 뒤 세션이 끊겨 20.6시간 멈췄다. 12-21에 서버 대기열을 만들어 세션 없이 단계가 이어지게 했다."],["12-21 지금","서사 모델 학습","시드 3개와 학습 곡선으로 장르·시기·작품 모델을 배우는 중이다. 곡선 중간 점은 앞 3만 자로만 재어 5일 예상을 하루 안으로 줄였다."]];
$("phases").innerHTML=`<div class="scroll"><table class="stack"><thead><tr><th>때</th><th>단계</th><th>일어난 일</th></tr></thead><tbody>${{phases.map(p=>`<tr><td>${{p[0]}}</td><td class="k">${{p[1]}}</td><td>${{p[2]}}</td></tr>`).join("")}}</tbody></table></div>`;
// throughput lines: one per model, entities keep their color
const S=[["Qwen","qwen","--s1"],["Gemma","gemma","--s2"]],pts={{}};
for(const [k,v] of Object.entries(D.hourly)){{const m=k.includes("qwen")?"qwen":"gemma";for(const [h,[n]] of Object.entries(v)){{const t=Date.parse("2026-"+h.replace(" ","T")+":00+09:00")/1000;(pts[m]??=[]).push([t,n])}}}}
for(const m in pts)pts[m].sort((a,b)=>a[0]-b[0]);
function draw(){{const svg=$("thru"),w=svg.clientWidth||600,h=260,l=34,b=24,all=Object.values(pts).flat(),a=Math.min(...all.map(p=>p[0])),z=Math.max(...all.map(p=>p[0])),top=Math.ceil(Math.max(...all.map(p=>p[1]))/100)*100,
 x=t=>l+(t-a)/(z-a)*(w-l-50),y=n=>h-b-n/top*(h-b-10);let s="";
 for(let n=0;n<=top;n+=100)s+=`<line x1="${{l}}" x2="${{w}}" y1="${{y(n)}}" y2="${{y(n)}}" stroke="var(--line)"/><text x="${{l-6}}" y="${{y(n)+4}}" text-anchor="end">${{n}}</text>`;
 for(let t=Math.ceil(a/86400)*86400-9*3600;t<=z;t+=43200)if(t>=a)s+=`<text x="${{x(t)}}" y="${{h-4}}" text-anchor="middle">${{new Date((t+9*3600)*1000).toISOString().slice(5,13).replace("T"," ")}}시</text>`;
 const cut=Date.parse("2026-12-19T15:17:00+09:00")/1000;s+=`<line x1="${{x(cut)}}" x2="${{x(cut)}}" y1="8" y2="${{h-b}}" stroke="var(--soft)" stroke-dasharray="3 3"/><text x="${{x(cut)+4}}" y="18">Gemma GPU로</text>`;
 for(const [name,m,c] of S){{const p=pts[m]||[];let d="",prev=null;for(const q of p){{d+=(prev&&q[0]-prev>3700?"M":d?"L":"M")+x(q[0]).toFixed(1)+","+y(q[1]).toFixed(1);prev=q[0]}}
  s+=`<path d="${{d}}" fill="none" stroke="var(${{c}})" stroke-width="2"/>`+p.map(q=>`<circle cx="${{x(q[0])}}" cy="${{y(q[1])}}" r="9" fill="transparent" data-tip="${{name}} ${{new Date((q[0]+9*3600)*1000).toISOString().slice(5,13).replace("T"," ")}}시: ${{q[1]}}건"/>`).join("");
}}
 svg.innerHTML=s}}
const ro=new ResizeObserver(draw);ro.observe($("thru"));
$("thruKey").innerHTML=S.map(([n,,c])=>`<span><i style="background:var(${{c}})"></i>${{n}}</span>`).join("");
const pm=Math.max(...D.plan.map(p=>Math.max(p.plan_min,p.real_min)));
$("plan").innerHTML=D.plan.map(p=>`<div class="row" data-tip="${{esc(p.stage+": 예상 "+p.plan_min+"분, 실제 "+p.real_min+"분")}}"><span>${{esc(p.stage.replace(/^\\d+\\. /,""))}}</span><div class="bars"><i class="p" style="width:${{p.plan_min/pm*100}}%"></i><i class="r ${{p.ratio>1.2?"over":""}}" style="width:${{Math.max(.5,p.real_min/pm*100)}}%"></i></div><b>${{p.ratio}}배</b></div>`).join("");
$("days").innerHTML=Object.entries(D.days).map(([d,v])=>`<div class="row" data-tip="${{d}}: 24시간 가운데 ${{v}}시간 계산"><span>${{d}}</span><div class="bars"><i class="r" style="top:6px;width:${{v/24*100}}%"></i></div><b>${{v}}시간</b></div>`).join("");
$("finds").innerHTML=D.events.filter(e=>e.kind==="발견").map(e=>`<li><b>${{e.t}}</b> ${{esc(e.text)}}</li>`).join("")+(D.running.length?D.running.map(r=>`<li><b>지금</b> ${{esc(r.title)}}: ${{Math.round(r.done)}}/${{Math.round(r.total)}}</li>`).join(""):"");
const kinds=["모두","요청","시작","완료","실패","문제","고침","설계","발견","재시작"];let pick="모두";
function log(){{$("chips").innerHTML=kinds.map(k=>`<button type="button" aria-pressed="${{k===pick}}" data-k="${{k}}">${{k}}</button>`).join("");
 $("log").innerHTML=D.events.filter(e=>pick==="모두"||e.kind===pick).slice().reverse().map(e=>`<tr><td>${{e.t}}</td><td class="k ${{e.kind==="실패"||e.kind==="문제"?"bad":""}}">${{e.kind}}</td><td>${{esc(e.text)}}</td></tr>`).join("")}}
$("chips").addEventListener("click",e=>{{const k=e.target.dataset?.k;if(k){{pick=k;log();document.querySelector(`#chips [data-k="${{k}}"]`).focus()}}}});log();
$("made").textContent=D.made+"에 만들었다. 자료: data/timeline/timeline.json";
const tip=$("tip");document.addEventListener("pointermove",e=>{{const t=e.target.closest?.("[data-tip]");if(!t){{tip.style.display="none";return}}tip.textContent=t.dataset.tip;tip.style.display="block";const r=tip.getBoundingClientRect();tip.style.left=Math.min(innerWidth-r.width-8,e.clientX+12)+"px";tip.style.top=Math.max(8,e.clientY-r.height-12)+"px"}});
addEventListener("claude:export",e=>e.detail.setRows("#log",D.events.map(x=>({{"시각":x.t,"구분":x.kind,"내용":x.text}}))));
}}
</script></main></body></html>"""
Path("data/timeline/page").mkdir(parents=True, exist_ok=True); Path("data/timeline/page/index.html").write_text(HTML, encoding="utf-8")
print("page", len(HTML))
