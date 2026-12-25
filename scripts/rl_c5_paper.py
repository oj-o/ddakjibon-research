"""C5 of study ⑩: the 'executable paper' prototype. One self-contained HTML file (no network): the wasm kernel (base64),
the shared JS (rust_lang_study/c5/js/c5.js) and derived inputs only (per-book shares with group ranks and the numpy PCG64
state of each test; the stemma family's informative-site bit masks). No novel text is embedded.
The reader can recompute (1) the series table of paper ⑧ (group bootstrap, Holm, 'both models' decision) and (2) the
bootstrap support of the 춘향 family tree of paper ④ (300/299/300), with a different number of replicates if wished, and
(3) flatten any typed Hangul text.
Then the HTML is tested under Node: the very scripts in the page are extracted and run (no DOM), and the results are
compared with data/ch/people.json, data/br/stemma.json and the native kernel. Writes output/rl_executable_paper.html and
data/rl/c5_paper_test.json."""
import base64, hashlib, json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path.cwd(); SCR = Path(os.environ.get("SCRATCH", "/tmp/claude-1000/s/790160340990/scratchpad")) / "c5"
WASM = SCR / "artifacts/default/A/c5k.wasm"; JS = ROOT / "rust_lang_study/c5/js/c5.js"; HTML = ROOT / "output/rl_executable_paper.html"

CORE = r"""
// ---- core (no DOM): used by the page and by the Node test
function c5Instance(b64) {
  const bin = typeof atob === "function" ? Uint8Array.from(atob(b64), c => c.charCodeAt(0)) : new Uint8Array(Buffer.from(b64, "base64"));
  return new WebAssembly.Instance(new WebAssembly.Module(bin), {});
}
function recomputeSeries(inst, D, B) {
  const fams = [...new Set(D.tests.map(t => t.family))];
  const tests = D.tests.map(t => ({ ...t, family: fams.indexOf(t.family) }));
  const r = C5.runWasm(inst, C5.KIND.gboot, C5.packGboot(tests, B)), u = C5.unpackGboot(r.out, tests.length);
  const by = {}; D.tests.forEach((t, i) => { (by[t.key] = by[t.key] || {})[t.model] = { ...u.results[i], orig: t.orig }; });
  const rows = Object.keys(by).map(k => {
    const g = by[k].gemma, q = by[k].qwen;
    const both = g.p_holm <= 0.05 && q.p_holm <= 0.05 && Math.sign(g.diff) === Math.sign(q.diff);
    return { key: k, gemma: g, qwen: q, both, both_paper: D.both[k] };
  });
  return { rows, seconds: r.seconds, B };
}
function matchesPaper(row) {   // B = 2000 only: rounded values as printed in data/ch/people.json
  const ok = m => { const x = row[m], o = x.orig; return Number(x.diff.toFixed(3)) === o.diff && Number(x.ci_lo.toFixed(3)) === o.ci[0] && Number(x.ci_hi.toFixed(3)) === o.ci[1] && x.p_round4 === o.p && x.p_holm === o.p_holm; };
  return ok("gemma") && ok("qwen") && row.both === row.both_paper;
}
function recomputeStemma(inst, F, boot) {
  const r = C5.runWasm(inst, C5.KIND.fitch, C5.packFitch({ ...F, boot })); return { ...C5.unpackFitch(r.out, boot), seconds: r.seconds };
}
function flatText(inst, s) {
  const bytes = new TextEncoder().encode(s.replace(/\u0000/g, "")), r = C5.runWasm(inst, C5.KIND.flat, bytes).out;
  const dv = new DataView(r.buffer), n = Number(dv.getBigUint64(0, true)); let out = "";
  for (let i = 0; i < n; i++) out += String.fromCharCode(0xAC00 + dv.getUint16(8 + 2 * i, true));
  return out;
}
"""

UI = r"""
// ---- page
const D = JSON.parse(document.getElementById("data-series").textContent), F = JSON.parse(document.getElementById("data-stemma").textContent);
const B64 = document.getElementById("wasm").textContent.trim(); const inst = c5Instance(B64);
const $ = id => document.getElementById(id), pct = x => (100 * x).toFixed(1), f3 = x => x.toFixed(3);
(async () => { if (crypto.subtle) { const h = await crypto.subtle.digest("SHA-256", Uint8Array.from(atob(B64), c => c.charCodeAt(0))); $("wsha").textContent = [...new Uint8Array(h)].map(b => b.toString(16).padStart(2, "0")).join(""); } })();
$("runS").onclick = () => {
  const B = Math.max(100, Math.min(200000, parseInt($("B").value) || 2000)); $("sOut").textContent = "계산 중…";
  setTimeout(() => {
    const R = recomputeSeries(inst, D, B); let ok = 0, html = "<table><tr><th>항목</th><th>모델</th><th>차(신−고대)</th><th>95% 구간</th><th>p</th><th>홀름 p</th><th>두 모델 판정</th><th>원고(B=2000)</th></tr>";
    for (const r of R.rows) {
      if (B === 2000 && matchesPaper(r)) ok++;
      for (const m of ["gemma", "qwen"]) { const x = r[m];
        html += `<tr class="${r.both ? "yes" : ""}"><td>${m === "gemma" ? r.key : ""}</td><td>${m}</td><td>${f3(x.diff)}</td><td>[${f3(x.ci_lo)}, ${f3(x.ci_hi)}]</td><td>${x.p_round4}</td><td>${x.p_holm}</td><td>${m === "gemma" ? (r.both ? "확인" : "—") : ""}</td><td>${m === "gemma" ? (r.both_paper ? "확인" : "—") : ""}</td></tr>`; }
    }
    html += "</table>";
    const nb = R.rows.filter(r => r.both).length, np = R.rows.filter(r => r.both_paper).length;
    $("sOut").innerHTML = `<p>재표집 ${B}번, ${R.seconds.toFixed(2)}초. 두 모델 모두 확인된 항목 ${nb}개(원고 ${np}개).` + (B === 2000 ? ` 원고 수치와 모두 같은 항목: ${ok} / ${R.rows.length}.` : " B가 2000이 아니면 원고와 다른 재표집이다(같은 난수 상태에서 더 길게 뽑는다).") + "</p>" + html;
  }, 20);
};
$("runT").onclick = () => {
  const n = Math.max(10, Math.min(3000, parseInt($("nb").value) || 300)); $("tOut").textContent = "계산 중…";
  setTimeout(() => { const R = recomputeStemma(inst, F, n);
    $("tOut").innerHTML = `<p>나무 105개 중 가장 짧은 나무 길이 ${R.length}, 동률 ${R.ties}. 재표집 ${n}번(시드 0~${n - 1}), ${R.seconds.toFixed(2)}초.</p><table><tr><th>가지(증인 번호)</th><th>지지</th></tr>` +
      Object.entries(R.splits).map(([k, v]) => `<tr><td>{${k}}</td><td>${v} / ${n}</td></tr>`).join("") + "</table>"; }, 20);
};
$("runF").onclick = () => { $("fOut").textContent = flatText(inst, $("ftext").value); };
"""


def main():
    gi = json.load(open("data/rl/c5_gboot_input.json")); ref = json.load(open("data/rl/c5_ref.json")); fi = json.load(open("data/rl/c5_fitch_input.json"))
    tests = [dict(key=t["key"], model=t["model"], family=t["family"], va=t["va"], ga=t["ga"], vb=t["vb"], gb=t["gb"], state=t["state"], has_uint32=t["has_uint32"],
                  uinteger=t["uinteger"], orig=t["orig"]) for t in gi["tests"] if t["family"].startswith("series:")]
    both = {k.split("|", 1)[1]: v for k, v in ref["gboot"]["both"].items() if k.startswith("series|")}
    D = dict(B=gi["B"], tests=tests, both=both, note="per-book shares (ch_people features) with leakage-group ranks and numpy PCG64 states; derived numbers only")
    wasm = WASM.read_bytes(); wsha = hashlib.sha256(wasm).hexdigest(); b64 = base64.b64encode(wasm).decode()
    css = "body{font-family:sans-serif;max-width:60em;margin:2em auto;padding:0 1em;line-height:1.6}table{border-collapse:collapse;font-size:.85em}td,th{border:1px solid #bbb;padding:.15em .4em;text-align:right}td:first-child{text-align:left}tr.yes{background:#e8f3e8}code{background:#f3f3f3;padding:0 .2em}button{font-size:1em;margin:.3em}section{border-top:1px solid #ccc;margin-top:1.5em}"
    html = f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>실행되는 논문 시제품: 딱지본 연작 ⑫</title>
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval'; style-src 'unsafe-inline'">
<style>{css}</style></head><body>
<h1>실행되는 논문 시제품</h1>
<p><em>딱지본 디지털인문학 연작 ⑫ · 2026-12-24 · 가능성 검토.</em> 이 파일 하나에 Rust로 컴파일한 웹어셈블리 커널과 파생 자료가 들어 있다. 네트워크를 쓰지 않는다(콘텐츠 보안 정책으로 막음). 소설 본문은 들어 있지 않다.</p>
<p>커널: <code>rust_lang_study/c5</code>, rustc 1.97.1, <code>wasm32-unknown-unknown</code>, 기본 release 설정. 내장된 wasm의 SHA-256: <code>{wsha}</code> (이 브라우저에서 다시 잼: <code id="wsha">…</code>). 같은 소스를 다른 경로·시각에 다시 빌드해도 같은 해시가 나온다(<code>data/rl/c5_builds.json</code>).</p>
<section><h2>1. 인물의 사회 구성: 고대소설 대 신소설 (원고 ⑧ 3.1)</h2>
<p>책 단위 몫을 누설 묶음 단위로 재표집해 차와 95% 구간, 양쪽 p를 내고, 모델마다 60개 검정에 홀름 보정을 한다. 두 모델 모두 보정 p ≤ 0.05이고 방향이 같을 때만 '확인'이다. 난수는 원래 분석(numpy PCG64)의 상태에서 그대로 이어 뽑으므로 B = 2000이면 원고와 비트 단위로 같은 값이 나와야 한다. B를 늘리면 보정 p의 바닥(0.03)이 내려간다.</p>
<p>재표집 횟수 B <input id="B" value="2000" size="7"> <button id="runS">다시 계산</button> (B = 100,000은 수십 초 걸린다)</p><div id="sOut"></div></section>
<section><h2>2. 춘향 계열 6본의 계보 지지도 (원고 ④)</h2>
<p>정보 자리 3,776개의 이문 부호(읽기 번호)로 나무 105개의 Fitch 길이를 모두 잰다. 지지도는 <code>np.random.default_rng(r)</code>(r = 0, 1, …)로 자리를 다시 뽑아 센다. 300번이면 원고의 300 / 299 / 300이 나와야 한다.</p>
<p>재표집 <input id="nb" value="300" size="5">번 <button id="runT">다시 계산</button></p><div id="tOut"></div></section>
<section><h2>3. 표기 평탄화 (원고 ③④의 전처리)</h2>
<p>옛 표기의 차이(ㆍ, 구개음화 전후, 받침 표기 등)를 지운 '평탄한' 음절열을 만든다. 아무 한글이나 넣어 본다.</p>
<textarea id="ftext" rows="3" cols="60">텬하 뎨일 명창이 됴션에 잇스니</textarea><br><button id="runF">평탄화</button><pre id="fOut"></pre></section>
<section><h2>이 시제품이 보장하는 것과 못 하는 것</h2>
<p>보장: 같은 입력에서 Python 원본(numpy 2.5.5), 네이티브 Rust, 이 wasm이 같은 비트의 값을 낸다(<code>data/rl/c5_check.json</code>). 못 하는 것: 입력 자체(모델이 읽은 인물 판독, 이문 대조)는 GPU 모델과 긴 전처리의 산물이라 여기서 다시 만들 수 없다. 이 파일은 '분석의 마지막 단계'만 다시 실행한다.</p></section>
<script id="data-series" type="application/json">{json.dumps(D, ensure_ascii=False)}</script>
<script id="data-stemma" type="application/json">{json.dumps(dict(n=fi["n"], sites=fi["sites"], m=fi["m"]))}</script>
<script id="wasm" type="application/octet-stream">{b64}</script>
<script id="c5lib">{JS.read_text()}</script>
<script id="core">{CORE}</script>
<script id="ui">{UI}</script>
</body></html>
"""
    HTML.write_text(html, encoding="utf-8")
    # ---- Node test: run the page's own scripts (c5lib + core), no DOM
    test = SCR / "paper_test.js"
    test.write_text(r"""
const fs = require("fs"), html = fs.readFileSync(process.argv[2], "utf8");
const get = id => html.match(new RegExp(`<script id="${id}"[^>]*>([\\s\\S]*?)</script>`))[1];
(function (module) { eval(get("c5lib")); })(undefined); const C5 = globalThis.C5;   // as in a browser: no CommonJS module
eval(get("core") + "; globalThis.T = {c5Instance, recomputeSeries, matchesPaper, recomputeStemma, flatText};");
const D = JSON.parse(get("data-series")), F = JSON.parse(get("data-stemma")), inst = T.c5Instance(get("wasm").trim());
const R = T.recomputeSeries(inst, D, 2000), S = T.recomputeStemma(inst, F, 300), R2 = T.recomputeSeries(inst, D, 20000);
const out = { series_rows: R.rows.length, series_match_paper: R.rows.filter(T.matchesPaper).length, both_found: R.rows.filter(r => r.both).map(r => r.key), seconds_B2000: R.seconds,
  B20000: { seconds: R2.seconds, both_found: R2.rows.filter(r => r.both).map(r => r.key) },
  stemma: { length: S.length, ties: S.ties, splits: S.splits, seconds: S.seconds },
  flat_sample: T.flatText(inst, "텬하 뎨일 명창이 됴션에 잇스니"), network_refs: (html.match(/https?:\/\//g) || []).length, bytes: html.length };
console.log(JSON.stringify(out));
""")
    r = subprocess.run(["node", str(test), str(HTML)], capture_output=True, text=True, check=True); res = json.loads(r.stdout)
    st = json.load(open("data/br/stemma.json")); fam = next(f for f in st["families"] if f["informative"] > 0)
    res["stemma_equal_to_stemma_json"] = res["stemma"]["splits"] == fam["splits"] and res["stemma"]["length"] == fam["length"]
    sys.path.insert(0, "scripts"); from genre_reuse import flat
    res["flat_sample_python"] = flat("텬하 뎨일 명창이 됴션에 잇스니", ready=True); res["flat_sample_equal"] = res["flat_sample_python"] == res["flat_sample"]
    res["wasm_sha256"] = wsha; res["html_bytes_on_disk"] = HTML.stat().st_size; res["html_sha256"] = hashlib.sha256(HTML.read_bytes()).hexdigest()
    json.dump(res, open("data/rl/c5_paper_test.json", "w"), ensure_ascii=False, indent=1); print(json.dumps(res, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
