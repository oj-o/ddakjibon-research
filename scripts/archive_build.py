"""연구 결과물을 드라이브 아카이브용으로 묶는다: 문서(docx), 원자료(zip), 코드(zip), 목록(manifest)."""
import hashlib, json, os, re, sys, zipfile, shutil
from pathlib import Path
sys.path.insert(0, "scripts"); import paper_build
R = Path("."); OUT = Path("output/archive_2026-12-25"); shutil.rmtree(OUT, ignore_errors=True)
for s in ["1_연구과정", "2_결과보고", "3_논문", "4_원자료", "5_코드"]: (OUT / s).mkdir(parents=True)
MAXF = 60e6                     # 이보다 큰 단일 파일은 서버에만 두고 목록에 기록
SKIP_DIRS = {"data/models", "data/raw", "data/external", "data/openai/pages", "rust_lang_study/c6/target"}
SKIP_EXT = {".pt", ".safetensors", ".bin", ".ckpt", ".pid", ".pdf"}
SKIP_NAME = re.compile(r"monitor_key|tunnel.*\.out|monitor_web\.log|\.runner\.pid|\.current$")
man = {"included": [], "server_only": []}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def doc(md, sub):
    p = paper_build.build(md, OUT / sub); man["included"].append({"file": str(md), "as": f"{sub}/{p.name}"})
# 문서
for md in sorted(R.glob("*.md")):
    doc(md, "2_결과보고" if md.name.startswith("RESULTS") or md.name == "LITERATURE_NOT_OPEN.md" else "1_연구과정")
for md in sorted(Path("output").glob("*.md")): doc(md, "1_연구과정")
for f in sorted(Path("output/chatlog").glob("*.docx")): shutil.copy(f, OUT / "1_연구과정" / ("채팅기록_" + f.name)); man["included"].append({"file": str(f), "as": "1_연구과정/채팅기록_" + f.name})
for md in sorted(Path("papers").glob("*.md")): doc(md, "3_논문")
for f in ["output/논문_검토용.docx", "output/연구별_의의_논문.docx", "output/딱지본_306문서_분류목록.xlsx", "output/첨부2_원자료.xlsx", "output/rl_executable_paper.html"]:
    shutil.copy(f, OUT / "3_논문"); man["included"].append({"file": f, "as": "3_논문/" + Path(f).name})
# zip 묶기
def walk(root):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if str(Path(dp, d)) not in SKIP_DIRS and d not in {"target", "__pycache__", ".git"}]
        for n in fn: yield Path(dp, n)
def pack(zname, roots, sub):
    zp = OUT / sub / zname
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for r in roots:
            for p in (walk(r) if Path(r).is_dir() else [Path(r)]):
                s = p.stat().st_size; e = {"file": str(p), "bytes": s, "sha256": sha(p)}
                if p.suffix in SKIP_EXT or SKIP_NAME.search(p.name) or s > MAXF:
                    man["server_only"].append(e); continue
                z.write(p); e["zip"] = f"{sub}/{zname}"; man["included"].append(e)
    return zp
for d in sorted(Path("data").iterdir()):
    if str(d) in SKIP_DIRS: man["server_only"].append({"file": str(d) + "/", "bytes": sum(f.stat().st_size for f in d.rglob("*") if f.is_file()), "note": "통째로 제외"}); continue
    if d.is_dir(): pack(f"data_{d.name}.zip", [d], "4_원자료")
pack("data_기타파일.zip", [p for p in Path("data").iterdir() if p.is_file()], "4_원자료")
pack("runs_기록.zip", ["runs"], "4_원자료")
pack("code_scripts.zip", ["scripts"] + [p for p in R.glob("*.sh")], "5_코드")
for d in ["rust_study", "rust_study_methods", "rust_lang_study"]:
    if Path(d).exists(): pack(f"code_{d}.zip", [d], "5_코드")
for s in ["data/raw", "data/models", "data/external", "data/openai/pages", "rust_lang_study/c6/target"]:
    if Path(s).exists() and not any(x.get("file") == s + "/" for x in man["server_only"]):
        man["server_only"].append({"file": s + "/", "bytes": sum(f.stat().st_size for f in Path(s).rglob("*") if f.is_file()), "note": "통째로 제외"})
json.dump(man, open(OUT / "manifest.json", "w"), ensure_ascii=False, indent=1)
sizes = {str(p.relative_to(OUT)): p.stat().st_size for p in OUT.rglob("*") if p.is_file()}
print(len(sizes), sum(sizes.values()) / 1e6, "MB")
for k, v in sorted(sizes.items(), key=lambda x: -x[1])[:12]: print(f"{v/1e6:8.1f}  {k}")
print("server_only", len(man["server_only"]), sum(x["bytes"] for x in man["server_only"]) / 1e9, "GB")
