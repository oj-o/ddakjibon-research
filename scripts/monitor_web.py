#!/usr/bin/env python3
"""Progress pages: GET /<key>/ and /<key>/status.json; every other path is 404.
Two keys: monitor_key opens the page of all sessions, monitor_key_study only the ddakjibon study. The study page never shows the other key.
GET/POST /<study key>/control: the control page (control_web.py, PIN login).
POST /<key>/ask and /<key>/thread need the passphrase of inbox.py and reach the Claude session that runs `inbox.py wait`.

Start detached:  setsid nohup python3 scripts/monitor_web.py > /dev/null 2>&1 < /dev/null &
"""
import argparse
import hmac
import json
import os
import re
import secrets
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import control_web
import inbox
import openai_progress
import progress

PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="robots" content="noindex"><meta name="referrer" content="no-referrer"><title>작업 진행 현황</title>
<style>
:root{color-scheme:light dark;--bg:#f6f7f8;--card:#fff;--fg:#1b1f24;--sub:#5c6670;--track:#e3e7ea;--bar:#1f6f8b;--on:#fff;--ok:#2e7d4f;--bad:#b3261e}
@media(prefers-color-scheme:dark){:root{--bg:#14171a;--card:#1e2327;--fg:#e8ebed;--sub:#9aa5ae;--track:#323a41;--bar:#58b0cd;--on:#10181c;--ok:#6cc08b;--bad:#ff8a80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.5 system-ui,"Noto Sans KR",sans-serif}
main{max-width:920px;margin:0 auto;padding:16px 16px 40px}
#tabs{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 16px}
#tabs button{flex:1 1 140px;min-height:56px;padding:8px 12px;text-align:left;font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--track);border-radius:10px;cursor:pointer}
#tabs button:focus-visible{outline:3px solid var(--bar);outline-offset:2px}#tabs button[aria-selected=true]{background:var(--bar);color:var(--on);border-color:var(--bar)}
#tabs b{display:block;line-height:1.3}#tabs small{font-variant-numeric:tabular-nums}
section{background:var(--card);border-radius:12px;padding:16px;margin-bottom:14px}h1{font-size:1.15rem;margin:0 0 6px}h2{font-size:1rem;margin:0 0 4px}
#pct{font-size:2.8rem;font-weight:700;line-height:1.1;font-variant-numeric:tabular-nums}p{margin:8px 0 0}
.track{height:8px;background:var(--track);border-radius:4px;overflow:hidden;margin-top:6px}.fill{height:100%;background:var(--bar)}
.done .fill{background:var(--ok)}#gpu{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px 20px;margin-top:10px}.row{padding:9px 0}.line{display:flex;justify-content:space-between;gap:12px;font-variant-numeric:tabular-nums}
.line span:last-child{text-align:right}.line span:last-child,.sub{color:var(--sub);font-size:.88rem}.now .name{font-weight:700}.scroll{overflow-x:auto;margin-top:8px}table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid var(--track);vertical-align:top}th{color:var(--sub);font-weight:600;white-space:nowrap}td.n,th.n{text-align:right}
h3{font-size:.95rem;margin:18px 0 2px}ul{margin:6px 0 0;padding-left:20px}li{margin:4px 0}.lead{margin-top:6px}svg{display:block;width:100%;height:90px;margin-top:6px}.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 5px 0 0}
textarea,input{width:100%;font:inherit;color:var(--fg);background:var(--bg);border:1px solid var(--track);border-radius:8px;padding:10px;margin-top:8px}textarea{min-height:96px;resize:vertical}label{display:block;margin-top:10px;font-size:.9rem}
.go{min-height:44px;margin-top:10px;padding:8px 18px;font:inherit;font-weight:600;color:var(--on);background:var(--bar);border:0;border-radius:8px;cursor:pointer}.msg{border-top:1px solid var(--track);padding:10px 0;white-space:pre-wrap;overflow-wrap:anywhere}.reply{margin:6px 0 0 12px;padding-left:10px;border-left:3px solid var(--bar)}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 4px}.chips button{min-height:44px;padding:6px 14px;font:inherit;font-size:.92rem;color:var(--fg);background:var(--bg);border:1px solid var(--track);border-radius:22px;cursor:pointer}
.chips button[aria-pressed=true]{background:var(--bar);color:var(--on);border-color:var(--bar)}button:focus-visible,summary:focus-visible{outline:3px solid var(--bar);outline-offset:2px}
.entry{padding:12px 0;border-top:1px solid var(--track)}.entry:first-child{border-top:0}.entry b{display:block}.entry .brief{color:var(--sub);font-size:.92rem;margin-top:2px}
summary{cursor:pointer;list-style:none;display:flex;justify-content:space-between;align-items:center;gap:14px}summary::-webkit-details-marker{display:none}
summary::after{content:"자세히";flex:none;font-size:.85rem;font-weight:400;color:var(--bar);border:1px solid var(--bar);border-radius:16px;padding:5px 12px}details[open]>summary::after{content:"접기"}
.bad,.line .bad:last-child{color:var(--bad);font-weight:600}
.ctl{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-top:10px}.box{border:1px solid var(--track);border-radius:10px;padding:10px 12px}.box h3{margin:0 0 6px}
.b{min-height:34px;padding:4px 11px;margin:3px 4px 3px 0;font:inherit;font-size:.86rem;font-weight:600;border:0;border-radius:8px;cursor:pointer;color:var(--c,#1f6f8b);background:var(--k,#e1eff4)}
.b.g{--c:#2e7d4f;--k:#e1f2e7}.b.y{--c:#9a6700;--k:#fbf0d4}.b.r{--c:#b3261e;--k:#fbe3e1}.b.v{--c:#5b4bb7;--k:#ebe8fa}.b.s{--c:#4b5560;--k:#eceff1}
@media(prefers-color-scheme:dark){.b{--k:#1d3640}.b.g{--k:#1d3526}.b.y{--k:#3a3019}.b.r{--k:#3d1f1d}.b.v{--k:#2a2545}.b.s{--k:#2b3035}}
.qrow{display:flex;gap:6px;align-items:center;padding:4px 0;border-top:1px solid var(--track);font-size:.85rem}.qrow span{flex:1;overflow-wrap:anywhere}.qrow .b{min-height:28px;padding:2px 8px;margin:0}
@media(min-width:760px){#q-gpu{grid-column:span 2}}.qrow span{word-break:keep-all}
.st{font-size:.75rem;padding:1px 7px;border-radius:10px;background:var(--track)}pre.log{font-size:.75rem;white-space:pre-wrap;overflow-wrap:anywhere;max-height:220px;overflow:auto;background:var(--bg);border-radius:8px;padding:8px;margin:6px 0 0}
</style></head><body><main>
<h1 id="head" style="font-size:1.35rem">작업 진행 현황</h1><div class="sub" id="about"></div>
<section id="plan" style="margin-top:14px" hidden><h2 id="plan-h">오늘 예상 스케줄</h2><div class="sub" id="plan-note"></div><div class="scroll"><table id="plan-t"></table></div></section>
<section id="ctlbox" style="margin-top:14px" hidden><h2>제어</h2><div class="sub">대기열, 다음 연구, 서버, 기록을 여기서 다룹니다. 정해진 조작만 있고 자유 명령은 없습니다. 그 밖의 일은 아래 'Claude에게 지시'로 보내세요.</div>
<div id="ctl-login" style="display:flex;gap:8px;align-items:flex-end;flex-wrap:wrap"><label style="flex:1;min-width:160px">제어 PIN<input id="ctl-pin" type="password" autocomplete="off" inputmode="numeric"></label><button class="go" id="ctl-in" type="button">로그인</button></div>
<div id="ctl-main" hidden><p class="sub" id="ctl-msg" role="status"></p><div class="ctl">
<div class="box" id="q-gpu"></div><div class="box" id="q-cpu"></div>
<div class="box"><h3>다음 연구 묶음</h3><div class="sub">미리 정한 실험 묶음. 대기열이 비면 위에서부터 자동으로 들어갑니다. '넣기'는 지금 바로 GPU 대기열 끝에 넣습니다.</div><div id="bl"></div></div>
<div class="box"><h3>작업 넣기 (CPU)</h3><div id="tk"></div><h3 style="margin-top:12px">서버·기록</h3>
<button class="b g" data-svc="check" type="button">전체 점검</button><button class="b y" data-svc="demo" type="button">데모 재시작</button><button class="b v" id="ctl-push" type="button">기록 푸시</button>
<div class="sub">전체 점검은 멈춘 서버·대기열을 다시 켭니다. 데모 재시작은 주소가 그대로입니다. 기록 푸시는 진행 기록을 GitHub에 올립니다.</div>
<h3 style="margin-top:12px">최근 조작</h3><pre class="log" id="ctl-recent"></pre><button class="b s" id="ctl-out" type="button">로그아웃</button></div>
</div></div></section>
<section style="margin-top:14px"><h2>연구 내용과 분석</h2><div id="research"></div></section>
<h2 style="margin-top:18px">진행 상황</h2><div id="tabs" role="tablist" aria-label="세션 선택"></div>
<div id="panel" role="tabpanel"><section><h1 id="name"></h1><div class="sub" id="scope"></div><div id="pct">–</div>
<div class="track"><div class="fill" id="all" style="width:0"></div></div><p id="note"></p></section>
<section><details><summary><h2>단계별 진행</h2></summary><div id="stages"></div></details></section></div>
<section id="agentsbox" hidden><h2>이 컴퓨터의 Claude 세션</h2><div class="sub">지금 열려 있는 모든 Claude 세션. 이름, 상태, 마지막 활동만 보입니다.</div><div class="scroll" id="agents"></div></section>
<section><h2>GPU</h2><div class="sub" id="share">서버의 모든 작업이 함께 쓰는 GPU 한 장</div><div id="gpu"></div>
<details style="margin-top:14px"><summary><h3 style="margin:0" id="uses">쓰고 있는 프로그램과 최근 1시간</h3></summary><div class="scroll" id="procs"></div>
<h3>최근 1시간</h3><div class="sub"><span class="key" style="background:var(--bar)"></span>사용률 <span class="key" style="background:var(--ok);margin-left:12px"></span>메모리 (0~100%)</div><svg id="hist" viewBox="0 0 240 100" preserveAspectRatio="none" role="img" aria-label="최근 1시간 GPU 사용률과 메모리"></svg></details></section>
<section><h2>Claude에게 지시</h2><div class="sub" id="link"></div>
<form id="ask"><label>암호<input id="pass" type="password" autocomplete="current-password"></label>
<label>지시 내용<textarea id="text" maxlength="2000" placeholder="예: 근거 비교 결과를 논문에도 넣어 줘"></textarea></label>
<button class="go">보내기</button> <button class="go" type="button" id="see">지시와 답변 보기</button></form><p class="sub" id="sent"></p><div id="thread"></div></section>
<div class="sub" id="time">불러오는 중</div>
<p class="sub">남은 시간은 추정치입니다. 5초마다 자동으로 갱신됩니다.</p></main>
<script>
const $=id=>document.getElementById(id);let data=null;
function el(tag,cls,text){const e=document.createElement(tag);e.className=cls;if(text!==undefined)e.textContent=text;return e}
function draw(){if(!data)return;
 const pick=decodeURIComponent(location.hash.slice(1)),s=data.sessions.find(x=>x.id===pick)||data.sessions[0];
 const tabs=$("tabs");while(tabs.children.length>data.sessions.length)tabs.lastChild.remove();
 data.sessions.forEach((x,i)=>{let b=tabs.children[i];
  if(!b){b=el("button","");b.type="button";b.setAttribute("role","tab");b.setAttribute("aria-controls","panel");b.append(el("b",""),el("small",""));
   b.onclick=()=>{history.replaceState(null,"","#"+encodeURIComponent(b.dataset.id));draw()};tabs.append(b)}
  b.dataset.id=x.id;b.setAttribute("aria-selected",x===s);b.children[0].textContent=x.name;b.children[1].textContent=x.short});
 const study=data.page!=="all";document.title=$("head").textContent=data.page==="types"?"딱지본 소설의 유형과 관계":study?"추리소설 딱지본 연구":"전체 작업 진행 현황";
 $("about").textContent=study?"이 연구의 내용과 분석, 진행 상황만 보여 줍니다.":"이 서버에서 하는 모든 작업의 진행 상황입니다.";
 plan(data.plan);$("ctlbox").hidden=!(data.page==="study"||data.page==="types");
 if(study){$("share").textContent=data.procs.length?"이 연구가 GPU를 쓰고 있습니다 (메모리 "+data.memory+"). 아래는 다른 작업까지 합한 값입니다.":"지금 이 연구가 쓰는 GPU 작업은 없습니다. 아래는 다른 작업까지 합한 값입니다.";$("uses").textContent="이 연구가 쓰는 프로그램과 최근 1시간";research(data.research)}
 else if(data.study&&!$("research").firstChild){$("research").append(el("div","sub","연구 내용과 분석은 연구마다 별도 페이지에 있습니다."));[["추리소설 딱지본 연구",data.study],["딱지본 소설의 유형과 관계",data.types]].forEach(([n,k])=>{const a=el("a","go",n);a.href="../"+k+"/";a.style.cssText="display:inline-flex;align-items:center;text-decoration:none;margin-right:8px";$("research").append(a)})}
 procs(data.procs);hist(data.history);agents(data.agents);$("link").textContent=data.claude?"Claude가 지시를 기다리고 있습니다":"지금은 Claude가 다른 일을 하거나 꺼져 있습니다. 지시는 저장되고, 다시 연결되면 처리합니다.";
 $("gpu").replaceChildren(...(data.gpu.length?data.gpu.map(g=>{const c=el("div","cell"),l=el("div","line"),t=el("div","track"),f=el("div","fill");
  l.append(el("span","",g.name),el("span","",g.value));f.style.width=g.percent+"%";t.append(f);c.append(l,t);return c}):[el("div","bad","GPU 정보를 읽을 수 없습니다")]));$("name").textContent=s.name;$("scope").textContent=s.scope;$("pct").textContent=s.percent.toFixed(1)+"%";
 $("all").style.width=s.percent+"%";$("note").textContent=s.note;$("note").className=s.bad?"bad":"";
 $("stages").replaceChildren(...s.stages.map(g=>{const row=el("div","row"+(g.done?" done":"")+(g.current?" now":"")),l=el("div","line");
  l.append(el("span","name",(g.current?"▶ ":"")+g.name),el("span",g.bad?"bad":"",g.count+" · "+g.left));
  const t=el("div","track"),f=el("div","fill");f.style.width=g.percent+"%";t.append(f);row.append(l,t);return row}));
 $("time").textContent="서버 기준 "+data.time+" 갱신";$("time").className="sub"}
async function tick(){
 try{const r=await fetch("status.json",{cache:"no-store"});if(!r.ok)throw 0;data=await r.json();draw()}
 catch(e){$("time").textContent="서버에 연결할 수 없습니다. 다시 시도하는 중입니다.";$("time").className="bad"}
 setTimeout(tick,5000)}
function table(head,rows){const t=el("table",""),h=el("tr","");const num=i=>rows.length&&rows.every(r=>/^[-+−<]?[0-9–]/.test(String(r[i]))||r[i]==="");
 head.forEach((x,i)=>h.append(el("th",num(i)?"n":"",x)));t.append(h);rows.forEach(r=>{const tr=el("tr","");r.forEach((x,i)=>tr.append(el("td",num(i)?"n":"",x)));t.append(tr)});return t}
let shown="",group="",opened=new Set();
function entry(g,x){const id=g+"/"+x.title,label=el("div","");label.append(el("b","",x.title));if(x.brief)label.append(el("div","brief",x.brief));
 if(!x.items&&!x.rows&&!x.text){const d=el("div","entry");d.append(label);return d}
 const d=el("details","entry"),s=el("summary","");s.append(label);d.append(s);d.open=opened.has(id);d.ontoggle=()=>{d.open?opened.add(id):opened.delete(id)};
 if(x.text)d.append(el("p","sub",x.text));if(x.items){const u=el("ul","");x.items.forEach(i=>u.append(el("li","",i)));d.append(u)}
 if(x.rows){const w=el("div","scroll");w.append(table(x.head,x.rows));d.append(w)}return d}
function plan(p){const sec=$("plan");if(!p||!p.rows.length){sec.hidden=true;return}sec.hidden=false;$("plan-h").textContent="오늘 예상 스케줄 ("+p.day.slice(5)+", 1시간 간격)";$("plan-note").textContent=p.note;
 const h=new Date().getHours(),t=$("plan-t"),hr=el("tr");p.head.forEach(c=>hr.append(el("th","",c)));t.replaceChildren(hr);
 p.rows.forEach(r=>{const tr=el("tr");const a=parseInt(r[0]),b=parseInt((r[0].split("–")[1]||"").trim())||a+1;if(h>=a&&h<b){tr.style.cssText="background:var(--track);font-weight:600";tr.setAttribute("aria-current","time")}r.forEach(c=>tr.append(el("td","",c)));t.append(tr)})}
function research(r){const key=JSON.stringify(r)+group;if(key===shown)return;shown=key;const b=$("research");if(!r||!r.groups){b.replaceChildren(el("p","sub","준비 중"));return}
 const g=r.groups.find(x=>x.title===group)||r.groups[0],chips=el("div","chips"),list=el("div","");
 r.groups.forEach(x=>{const c=el("button","",x.title);c.type="button";c.setAttribute("aria-pressed",x===g);c.onclick=()=>{group=x.title;research(r);[...$("research").querySelectorAll(".chips button")].find(k=>k.textContent===group).focus()};chips.append(c)});
 list.append(...g.entries.map(x=>entry(g.title,x)));b.replaceChildren(el("p","lead",r.now),el("div","sub",r.updated+" 작성"),chips,list)}
function agents(a){$("agentsbox").hidden=!a;if(!a)return;$("agents").replaceChildren(a.length?table(["세션","상태","마지막 활동"],a.map(x=>[x.name,x.state,x.when])):el("p","sub","없음"))}
function procs(p){if(!p.length){$("procs").replaceChildren(el("p","sub","없음"));return}$("procs").replaceChildren(table(["프로그램","종류","하는 일","메모리","사용률"],p.map(x=>[x.name,x.kind,x.work,x.memory,x.use])))}
function hist(h){const n=240,ns="http://www.w3.org/2000/svg",line=(i,c)=>{const e=document.createElementNS(ns,"polyline");e.setAttribute("points",h.map((v,k)=>(n-h.length+k)+","+(99-v[i]*.98).toFixed(1)).join(" "));e.setAttribute("fill","none");e.setAttribute("style","stroke:var("+c+");stroke-width:2;vector-effect:non-scaling-stroke");return e};$("hist").replaceChildren(line(1,"--ok"),line(0,"--bar"))}
async function post(path,body){if(location.protocol!=="https:"){$("sent").textContent="암호가 노출되지 않도록 https 주소에서만 보낼 수 있습니다.";return null}
 const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json","X-Monitor":"1"},body:JSON.stringify({pass:$("pass").value,...body})});
 if(r.status===403){$("sent").textContent="암호가 맞지 않습니다.";return null}if(r.status===429){$("sent").textContent="시도가 너무 많습니다. 잠시 뒤 다시 해 주세요.";return null}if(!r.ok){$("sent").textContent="보내지 못했습니다.";return null}return r.json()}
let open=false;async function see(){const r=await post("thread",{});if(!r)return open=false;open=true;const state={waiting:"대기",working:"처리 중",done:"완료"};
 $("thread").replaceChildren(...r.thread.slice().reverse().map(m=>{const d=el("div","msg",m.text);d.prepend(el("div","sub",m.when+" · "+state[m.state]));m.replies.forEach(a=>d.append(el("div","reply",a.text)));return d}));if(!r.thread.length)$("sent").textContent="아직 지시가 없습니다."}
$("ask").onsubmit=async e=>{e.preventDefault();const text=$("text").value.trim();if(!text)return;try{if(await post("ask",{text})){$("text").value="";$("sent").textContent="보냈습니다.";see()}}catch(x){$("sent").textContent="보내지 못했습니다."}};
$("see").onclick=()=>see().catch(()=>{});setInterval(()=>{if(open)see().catch(()=>{})},15000);

const CTL={on:false,busy:false};
async function cpost(body){if(location.protocol!=="https:")throw new Error("https 주소에서만 제어할 수 있습니다");const r=await fetch("control",{method:"POST",headers:{"Content-Type":"application/json","X-Control":"1"},body:JSON.stringify(body)});
 const j=await r.json().catch(()=>({}));if(r.status===401){CTL.on=false;ctlShow();throw new Error("로그인이 필요합니다")}if(!r.ok)throw new Error(j.error||("오류 "+r.status));return j}
function ctlShow(){$("ctl-login").hidden=CTL.on;$("ctl-main").hidden=!CTL.on}
function cb(cls,text,fn){const b=el("button","b "+cls,text);b.type="button";b.onclick=async()=>{if(cls.includes("r")&&!confirm(text+"?"))return;b.disabled=true;try{const j=await fn();if(j&&j.message)$("ctl-msg").textContent=j.message;await ctlLoad()}catch(e){$("ctl-msg").textContent=e.message}b.disabled=false};return b}
const QN={gpu:"GPU 대기열",cpu:"CPU 대기열"},SN={waiting:"대기",running:"실행 중",ok:"끝",failed:"실패",skipped:"건너뜀",stopped:"중지"};
function qbox(q,d){const box=$("q-"+q),h=el("h3","",QN[q]+(d.paused?" · 일시정지":""));const cur=d.current;
 const top=el("div","sub",cur?("▶ "+cur.label+" · "+Math.round(cur.seconds/60)+"분째"):"지금 도는 작업 없음");
 const bar=el("div","");bar.append(d.paused?cb("g","▶ 재개",()=>cpost({action:"resume",queue:q})):cb("y","⏸ 일시정지",()=>cpost({action:"pause",queue:q})));
 if(cur){bar.append(cb("r","■ 현재 작업 중지",()=>cpost({action:"stop",queue:q})),cb("s","로그",async()=>{const j=await cpost({action:"joblog",queue:q});lg.textContent=j.lines.join("\\n")||"(로그 없음)";lg.hidden=false}))}
 const lg=el("pre","log");lg.hidden=true;const list=el("div","");
 d.rows.filter(r=>r.state==="waiting"||r.state==="skipped"||r.state==="failed").slice(0,10).forEach(r=>{const row=el("div","qrow");row.append(el("span","",r.label),el("em","st",SN[r.state]));
  if(r.state==="waiting")row.append(cb("s","↑",()=>cpost({action:"up",queue:q,n:r.n})),cb("s","↓",()=>cpost({action:"down",queue:q,n:r.n})),cb("y","건너뛰기",()=>cpost({action:"skip",queue:q,n:r.n})));
  else if(r.state==="skipped")row.append(cb("g","되돌리기",()=>cpost({action:"unskip",queue:q,n:r.n})));else row.append(cb("g","다시",()=>cpost({action:"retry",queue:q,n:r.n})));list.append(row)});
 const w=d.rows.filter(r=>r.state==="waiting").length;box.replaceChildren(h,top,bar,lg,el("div","sub",`대기 ${w}개`+(w>10?" (앞 10개만 보임)":"")),list)}
async function ctlLoad(){if(!CTL.on||CTL.busy)return;CTL.busy=true;try{const s=await cpost({action:"status"});qbox("gpu",s.queues.gpu);qbox("cpu",s.queues.cpu);$("ctl-recent").textContent=(s.recent||[]).slice(-8).join("\\n");
 const b=await cpost({action:"backlog"});$("bl").replaceChildren(...b.blocks.map(x=>{const r=el("div","qrow");r.append(el("span","",x.name),el("em","st",x.runs+"판"));r.append(x.fed?el("em","st","넣음"):cb("v","넣기",()=>cpost({action:"feed",name:x.name})));return r}));
 if(!$("tk").firstChild){const t=await cpost({action:"tasks"});$("tk").replaceChildren(...t.tasks.map(x=>cb("v",x.label,()=>cpost({action:"task",name:x.id}))))}}
 catch(e){$("ctl-msg").textContent=e.message}CTL.busy=false}
$("ctl-in").onclick=async()=>{try{await cpost({action:"login",pin:$("ctl-pin").value});$("ctl-pin").value="";CTL.on=true;ctlShow();ctlLoad()}catch(e){alert(e.message)}};
$("ctl-out").onclick=async()=>{await cpost({action:"logout"}).catch(()=>{});CTL.on=false;ctlShow()};
document.querySelectorAll("[data-svc]").forEach(b=>b.onclick=async()=>{try{const j=await cpost({action:"service",name:b.dataset.svc});$("ctl-msg").textContent=j.message}catch(e){$("ctl-msg").textContent=e.message}});
$("ctl-push").onclick=async()=>{try{const j=await cpost({action:"push"});$("ctl-msg").textContent=j.message}catch(e){$("ctl-msg").textContent=e.message}};
setInterval(ctlLoad,10000);cpost({action:"status"}).then(()=>{CTL.on=true;ctlShow();ctlLoad()}).catch(()=>{});
addEventListener("hashchange",draw);tick();
</script></body></html>"""

HOME = Path.home()
# Any session can appear by writing job files; see job_progress.py for the fields. Only the title, session
# name, counts, state and times are published. A source's label is used when a file names no session.
SOURCES = (("Tacit_2026.worktrees/*/cache/jobs/*.json", "현장 영상 전사"),
           (".local/state/job-monitor/*.json", "기타 작업"))
KEEP_DAYS, STALE_SECONDS = 7, 2400

STUDY = {"딱지본 언어모델 학습", "OpenAI API 연구", "딱지본 추가 연구", "공개 모델 비교"}  # sessions of the detective study page
TYPES_STUDY = {"경계와 본문 재사용", "서사 분석과 언어모델", "유형별 연구방법", "딱지본 유형·관계 학습", "딱지본 SLM 제작"}  # sessions of the page on all types

_cache = {"at": 0.0, "body": {}}
_lock = threading.Lock()
_guess, GUESS = threading.Lock(), {"wrong": 0, "until": 0.0}


def gpu():
    """Usage of the whole card, shared by every session and service on this server."""
    fields = "utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        use, used, total, heat, watt, limit = (float(x) for x in out.split(", "))
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError):
        return []
    return [{"name": "사용률", "value": f"{use:.0f}%", "percent": use},
            {"name": "메모리", "value": f"{used / 1024:.1f} / {total / 1024:.1f} GiB", "percent": 100 * used / total},
            {"name": "전력", "value": f"{watt:.0f} / {limit:.0f} W", "percent": min(100, 100 * watt / limit)},
            {"name": "온도", "value": f"{heat:.0f}°C", "percent": min(100, heat)}]


GIB = 1024
SERVED = re.compile(r"--served-model-name[ =](\S+)")
RUNS = {"scripts/dh_neural.py": "유형·관계 신경망 학습", "scripts/followup_gpu.py": "딱지본 문자 모델 추가 학습", "scripts/genre_transfer.py": "딱지본 문자 모델 학습"}
HISTORY = deque(maxlen=240)  # one point every 15 s


def command(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except OSError:
        return ""


def describe(pid, name):
    """(name, kind, work) of a GPU process in public words: no path, account or full command line."""
    chain, at = [], pid
    for _ in range(4):
        chain.append(command(at))
        try:
            at = int(Path(f"/proc/{at}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
        if at <= 1:
            break
    line = " ".join(chain)
    for script, work in RUNS.items():
        if script in line:
            return "PyTorch", "이 연구 · 학습", work
    served = SERVED.search(line)
    if served:
        label = served.group(1).split("@")[0]
        if "1215-worktree/data/models" in line:
            return f"vLLM: {label}", "이 연구 · 추론", "공개 모델로 작품 채점과 저본 대조"
        if "pooling" in line:
            return f"vLLM: {label}", "다른 서비스 · 임베딩", "문서 검색용 벡터 계산 (상시 대기)"
        return f"vLLM: {label}", "다른 서비스 · 대화 모델", "언어 모델 응답 (상시 대기)"
    if "Xorg" in name or "gnome" in name:
        return Path(name).name, "화면", "서버 모니터 화면 표시"
    return re.sub(r"[^\w.:+-]", "", Path(name).name)[:30] or "알 수 없음", "기타", "확인되지 않은 작업"


def processes():
    try:
        out = subprocess.run(["nvidia-smi", "pmon", "-c", "1", "-s", "um"], capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in out.splitlines():
        p = line.split()
        if len(p) < 12 or p[0] == "#" or not p[1].isdigit():
            continue
        name, kind, work = describe(int(p[1]), p[-1])
        memory = float(p[9]) if p[9].isdigit() else 0.0
        found.append((memory, {"name": name, "kind": kind, "work": work, "memory": f"{memory / GIB:.1f} GiB",
                               "use": f"{p[3]}%" if p[3].isdigit() else "0%"}))
    return [row for _, row in sorted(found, key=lambda x: -x[0])]


def sample():
    while True:
        now = gpu()
        if now:
            HISTORY.append([round(now[0]["percent"]), round(now[1]["percent"])])
        time.sleep(15)


def schedule():
    """Today's expected schedule (data/schedule/DATE.md, the user 01-01): its note and the hourly table rows."""
    day = f"{datetime.now():%Y-%m-%d}"
    try: lines = Path(f"data/schedule/{day}.md").read_text(encoding="utf-8").splitlines()
    except OSError: return None
    rows = [[c.strip().replace("**", "") for c in l.strip().strip("|").split("|")] for l in lines if l.startswith("|") and not set(l) <= set("|-: ")]
    note = " ".join(l for l in lines if l and not l.startswith("|"))
    return {"day": day, "note": note, "head": rows[0] if rows else [], "rows": rows[1:]}


def research(name="research"):
    try:
        return json.loads(Path(f"data/monitor/{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def when(stamp):
    return f"{datetime.fromtimestamp(stamp):%m-%d %H:%M}"


def own_session():
    found = progress.stages()
    total = sum(m for *_, m in found)
    left = sum(m * (1 - min(1, d / n)) for _, d, n, m in found)
    active = next((name for name, d, n, _ in found if d < n), None)
    running = progress.alive()
    failures = sum(" FAILED " in l for l in progress.text("status.log").splitlines())
    percent = 100 * (1 - left / total)
    if active is None:
        note = "모두 완료"
    elif running:
        note = f"실행 중 · 남은 시간 약 {progress.clock(left)} (예상 완료 {when(time.time() + left * 60)})"
    else:
        note = "멈춤: 서버 확인이 필요합니다"
    if failures:
        note += f" · 실패 기록 {failures}건 (단계별 최대 3회 시도)"
    return {"id": "ddakji", "name": "딱지본 언어모델 학습", "percent": percent, "scope": "전체 진행률 (시간 기준 추정)",
            "short": "완료" if active is None else f"{percent:.1f}%" if running else "멈춤", "note": note,
            "bad": active is not None and not running,
            "stages": [{"name": name, "count": f"{d:,}/{n:,}", "percent": 100 * min(1, d / n), "done": d >= n,
                        "current": name == active, "bad": False,
                        "left": "완료" if d >= n else f"남은 {progress.clock(m * (1 - d / n))}"} for name, d, n, m in found]}


def read_stage(path, label):
    """One job file as (session name, sort key, remaining seconds or None, stage)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    done, total, updated = float(raw["done"]), float(raw["total"]), float(raw["updated"])
    state, age = str(raw.get("state", "running")), time.time() - updated
    if age > KEEP_DAYS * 86400:
        return None
    left = raw.get("seconds_left")
    left = None if left is None else max(0.0, updated + float(left) - time.time())
    bad = state not in ("pending", "running", "done") or (state == "running" and age > STALE_SECONDS)
    if state == "done":
        text = "완료"
    elif state == "pending":
        text = str(raw.get("expect") or "대기")[:60]
    elif state != "running":
        text = "실패 또는 중단"
    elif bad:
        text = f"멈춘 것 같음 (마지막 갱신 {when(updated)})"
    else:
        text = "남은 시간 계산 중" if left is None else f"남은 {progress.clock(left / 60)}"
    stage = {"name": str(raw["title"])[:80], "count": f"{done:,.0f}/{total:,.0f}{str(raw.get('unit', ''))[:10]}",
             "percent": 100 * max(0, min(1, done / total)) if total > 0 else 0.0, "done": state == "done",
             "current": state == "running" and not bad, "bad": bad, "left": text}
    return str(raw.get("session") or label)[:40], (state == "pending", float(raw.get("started", updated))), left, stage


def other_sessions():
    groups = {}
    for pattern, label in SOURCES:
        for path in HOME.glob(pattern):
            try:
                item = read_stage(path, label)
            except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
                continue  # half-written or foreign file
            if item:
                groups.setdefault(item[0], []).append(item[1:])
    result = []
    for name, items in groups.items():
        items.sort(key=lambda item: item[0])
        stages = [stage for *_, stage in items]
        finished = sum(stage["done"] for stage in stages)
        # Stage lengths are unknown, so the headline is the current stage, not an invented overall figure.
        _, left, focus = next((i for i in items if i[2]["current"]), None) or next(
            (i for i in items if i[2]["bad"]), None) or next((i for i in items if not i[2]["done"]), items[-1])
        if finished == len(stages):
            scope, note, short = "모든 단계 완료", "모두 완료", "완료"
        else:
            scope = f"현재 단계: {focus['name']} ({len(stages)}단계 중 {finished}단계 완료)"
            short = f"{focus['percent']:.1f}%" if focus["current"] else "확인 필요" if focus["bad"] else "대기"
            note = focus["left"]
            if focus["current"]:
                note = "실행 중 · " + ("남은 시간 계산 중" if left is None else
                                    f"남은 시간 약 {progress.clock(left / 60)} (예상 완료 {when(time.time() + left)})")
        result.append({"id": name, "name": name, "percent": focus["percent"], "scope": scope, "note": note,
                       "short": short, "bad": focus["bad"], "stages": stages})
    return sorted(result, key=lambda s: (s["short"] == "완료", s["name"]))


def claude_sessions():
    """Every Claude session open on this computer, from Claude's own registry: name, busy or idle, last activity.
    Folders and conversation text are never read or published."""
    out = []
    for path in sorted((HOME / ".claude/sessions").glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            pid = int(raw["pid"]); os.kill(pid, 0)
        except (OSError, ValueError, KeyError, TypeError):
            continue  # closed session or half-written file
        state = {"busy": "작업 중", "idle": "대기"}.get(str(raw.get("status")), str(raw.get("status") or "알 수 없음"))[:20]
        stamp = float(raw.get("statusUpdatedAt") or raw.get("updatedAt") or 0) / 1000
        out.append({"name": str(raw.get("name") or "이름 없음")[:40], "state": state, "when": when(stamp) if stamp else "–"})
    return sorted(out, key=lambda x: (x["state"] != "작업 중", x["name"]))


def all_sessions():
    try:
        api = openai_progress.session(progress.clock, when)
    except (OSError, ValueError, KeyError):
        api = None
    found = [s for s in (api, own_session()) if s] + [s for s in other_sessions() if s["name"] != "OpenAI API 연구"]
    return sorted(found, key=lambda s: s["short"] == "완료")  # running work first


def status(page):
    """Cached for 3 s so many viewers cost no more than one."""
    with _lock:
        if time.monotonic() - _cache["at"] > 3 or not _cache["body"]:
            procs, sessions = processes(), all_sessions()
            base = {"time": f"{datetime.now():%m-%d %H:%M:%S}", "gpu": gpu(), "history": list(HISTORY), "claude": inbox.connected()}
            own = [p for p in procs if p["kind"].startswith("이 연구")]
            pages = {"all": {**base, "page": "all", "procs": procs, "sessions": sessions, "agents": claude_sessions(), "study": Handler.keys["study"], "types": Handler.keys["types"], "plan": schedule()},
                     "study": {**base, "page": "study", "procs": own, "memory": f"{sum(float(p['memory'].split()[0]) for p in own):.1f} GiB",
                               "sessions": [s for s in sessions if s["name"] in STUDY], "research": research(), "plan": schedule()}}
            pages["types"] = {**pages["study"], "page": "types", "sessions": [s for s in sessions if s["name"] in TYPES_STUDY], "research": research("research_types")}
            _cache["body"] = {k: json.dumps(v, ensure_ascii=False).encode() for k, v in pages.items()}
            _cache["at"] = time.monotonic()
        return _cache["body"][page]


class Handler(BaseHTTPRequestHandler):
    keys = {}
    timeout = 10
    server_version = "monitor"
    sys_version = ""

    def page(self, name):
        """Which page the key in the path opens, or None."""
        return next((page for page, key in self.keys.items() if hmac.compare_digest(name.encode(), key.encode())), None)

    def do_GET(self):
        parts = self.path.split("?")[0].split("/")
        if len(parts) == 3 and parts[2] == "control" and self.page(parts[1]) in ("study", "types"):      # control page (control_web.py), study keys only
            return control_web.get(self)
        page = self.page(parts[1]) if len(parts) == 3 and parts[2] in ("", "status.json") else None
        if page is None:
            self.send_error(404)
            return
        body, kind = (status(page), "application/json") if parts[2] else (PAGE.encode(), "text/html")
        self.send_response(200)
        for name, value in (("Content-Type", f"{kind}; charset=utf-8"), ("Content-Length", str(len(body))),
                            ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                            ("X-Frame-Options", "DENY")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        parts = self.path.split("?")[0].split("/")
        if len(parts) == 3 and parts[2] == "control" and self.page(parts[1]) in ("study", "types"):
            return control_web.post(self, parts[1])
        if len(parts) != 3 or parts[2] not in ("ask", "thread") or self.page(parts[1]) is None:
            return self.send_error(404)
        # The passphrase must not cross the local network in clear, and other sites must not be able to post.
        if self.headers.get("X-Forwarded-Proto") != "https" or self.headers.get("X-Monitor") != "1":
            return self.send_error(400)
        size = self.headers.get("Content-Length", "")
        if not size.isdigit() or int(size) > 16384:
            return self.send_error(413)
        with _guess:
            if time.monotonic() < GUESS["until"]:
                return self.send_error(429)
            try:
                body = json.loads(self.rfile.read(int(size)))
                right = hmac.compare_digest(str(body["pass"]).encode(), inbox.passphrase().encode())
            except (ValueError, KeyError, TypeError):
                return self.send_error(400)
            GUESS["wrong"] = 0 if right else GUESS["wrong"] + 1
            if GUESS["wrong"] >= 5:
                GUESS["until"] = time.monotonic() + min(3600, 30 * 2 ** (GUESS["wrong"] - 5))
        if not right:
            return self.send_error(403)
        if parts[2] == "ask":
            text = str(body.get("text", "")).strip()[:2000]
            if not text:
                return self.send_error(400)
            answer = {"id": inbox.add(text)}
        else:
            answer = {"thread": [{**m, "when": when(m["time"])} for m in inbox.thread()[-30:]]}
        data = json.dumps(answer, ensure_ascii=False).encode()
        self.send_response(200)
        for name, value in (("Content-Type", "application/json; charset=utf-8"), ("Content-Length", str(len(data))), ("Cache-Control", "no-store")):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="0.0.0.0")
    args = parser.parse_args()
    for page, name in (("all", "monitor_key"), ("study", "monitor_key_study"), ("types", "monitor_key_types")):
        path = progress.RUN / name
        if not path.exists():
            with os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
                out.write(secrets.token_urlsafe(12))
        Handler.keys[page] = path.read_text().strip()
    inbox.passphrase()
    threading.Thread(target=sample, daemon=True).start()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    (progress.RUN / "monitor.pid").write_text(f"{os.getpid()}\n")
    server.serve_forever()


if __name__ == "__main__":
    main()
