"""C4: what the dq checker reports before running, and what the same mistake does in plain Python.
For each file in rust_lang_study/c3c4/queries/bad/: the rendered diagnostics of `c4 check` (no text is read: schema only),
and the plain-Python version of the same mistake: when it fails (exception, after how long) or what silent number it gives.
Writes data/rl/c4_pitfalls.json. Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c4_pitfalls.py"""
import glob, json, re, subprocess, sys, time
sys.path.insert(0, "scripts")
from genre_reuse import flat
from rl_c4_python import decompose

BIN = "rust_lang_study/c3c4/target/release/c4"


def timed(f):
    t = time.perf_counter()
    try: v = f(); return dict(outcome="값", value=v, seconds=round(time.perf_counter() - t, 3))
    except Exception as e: return dict(outcome="예외", value=f"{type(e).__name__}: {e}", seconds=round(time.perf_counter() - t, 3))


def main():
    t0 = time.perf_counter(); books = [json.loads(l) for l in open("data/rl/c4_corpus.jsonl", encoding="utf-8")]; load = round(time.perf_counter() - t0, 3)
    cnt = lambda pat, layer, keep=lambda b: True: sum(len(re.findall(pat, b[layer])) for b in books if keep(b))
    py = {
        "b01_field.dq": dict(python='[b for b in books if b["pubisher"] == "新舊書林"]', **timed(lambda: len([b for b in books if b["pubisher"] == "新舊書林"])),
                             silent_variant=dict(code='b.get("pubisher") == "新舊書林"', books=len([b for b in books if b.get("pubisher") == "新舊書林"]))),
        "b02_type.dq": dict(python='b["year"] >= "1910"', **timed(lambda: len([b for b in books if b["year"] >= "1910"]))),
        "b03_enum.dq": dict(python='b["series"] == "신소설"', **timed(lambda: len([b for b in books if b["series"] == "신소설"]))),
        "b04_shadow.dq": dict(python='re.findall("순사|순사보|재판|재판소", text)', **timed(lambda: dict(
            순사보_걸림=sum(1 for b in books for m in re.finditer("순사|순사보|재판|재판소", b["kept"]) if m.group() == "순사보"), 순사보_실제=cnt("순사보", "kept"),
            재판소_걸림=sum(1 for b in books for m in re.finditer("순사|순사보|재판|재판소", b["kept"]) if m.group() == "재판소"), 재판소_실제=cnt("재판소", "kept")))),
        "b05_layer.dq": dict(python='re.findall("ᄒᆞ고|ᄉᆞ랑", b["plain"])', **timed(lambda: dict(plain=cnt("ᄒᆞ고|ᄉᆞ랑", "plain"), kept=cnt("ᄒᆞ고|ᄉᆞ랑", "kept")))),
        "b06_years.dq": dict(python='1920 <= b["year"] < 1910', **timed(lambda: len([b for b in books if b["year"] >= 1920 and b["year"] < 1910]))),
        "b07_corpus.dq": dict(python="말뭉치 해시를 확인하는 코드가 따로 없으면 바뀐 말뭉치로 그냥 돈다", outcome="검사 없음", value=None, seconds=None),
        "b08_nolayer.dq": dict(python="층위는 코드 속 변수 이름(b['kept'] 등)으로만 남고, 결과 파일에는 적히지 않는다", outcome="검사 없음", value=None, seconds=None),
        "b09_compat.dq": dict(python='re.findall("[ㄷㅌ][ㅑㅕㅛㅠ]", jamo_text)', **timed(lambda: dict(
            호환자모=sum(len(re.findall("[ㄷㅌ][ㅑㅕㅛㅠ]", decompose(b["kept"])[0])) for b in books if b["series"] in ("고대", "신")),
            조합형자모=sum(len(re.findall("[ᄃᄐ][ᅣᅧᅭᅲ]", decompose(b["kept"])[0])) for b in books if b["series"] in ("고대", "신"))))),
        "b10_keydup.dq": dict(python='sum(b["key"].count(flat(w)) for w in ["소져", "소저", "의사"])  # 흔한 버릇', **timed(lambda: dict(
            낱말별_합=sum(b["key"].count(flat(w, ready=True)) for b in books for w in ["소져", "소저", "의사"]),
            정규식_한번=cnt("소저|이사", "key")))),
        "b11_syntax.dq": dict(python="파이썬도 구문 오류는 실행 전에 잡는다(SyntaxError)", outcome="실행 전", value=None, seconds=None),
        "b12_var.dq": dict(python='re.findall("|".join(job), t)  # jobs를 job으로', **timed(lambda: len(re.findall("|".join(job), books[0]["kept"])))),  # noqa: F821
    }
    rows = []
    for f in sorted(glob.glob("rust_lang_study/c3c4/queries/bad/*.dq")):
        r = subprocess.run([BIN, "check", f, "data/rl/c4_schema.json"], capture_output=True, text=True)
        codes = re.findall(r"^(error|warning|note)\[(\w+)\]", r.stdout, re.M)
        sec = float(re.search(r"parse\+check ([\d.]+)s", r.stderr).group(1))
        name = f.split("/")[-1]
        rows.append(dict(file=name, exit=r.returncode, codes=[f"{a}[{b}]" for a, b in codes], check_seconds=sec, rendered=r.stdout, python=py[name]))
        print(name, r.returncode, codes, py[name].get("outcome"), py[name].get("value"))
    json.dump(dict(python_load_seconds=load, cases=rows), open("data/rl/c4_pitfalls.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__": main()
