"""C4: the ten queries written by hand in Python (re), with no use of the dq language, to check the Rust interpreter.
Each query below is a filter, a layer, a matcher and a grouping, written the usual Python way.
Output JSON is built to the same shape as `c4 run` so the two can be compared byte for byte.
Run: PYTHONHASHSEED=0 .venv-dh/bin/python scripts/rl_c4_python.py [out.json]"""
import bisect, hashlib, json, re, subprocess, sys, time, unicodedata
sys.path.insert(0, "scripts")
from genre_reuse import flat

CORPUS = "data/rl/c4_corpus.jsonl"
Q = "rust_lang_study/c3c4/queries"
BIN = "rust_lang_study/c3c4/target/release/c4"


def decompose(text):
    """Hangul syllables to conjoining jamo (NFD of each syllable); every jamo remembers its character."""
    out, where = [], []
    for k, c in enumerate(text):
        d = unicodedata.normalize("NFD", c) if "가" <= c <= "힣" else c
        out.append(d); where += [k] * len(d)
    return "".join(out), where


def words(ws, layer):
    if layer != "key": return ws
    seen = []
    for w in ws:
        f = flat(w, ready=True)
        if f not in seen: seen.append(f)
    return seen


def lits(ws, layer):
    r = re.compile("|".join(map(re.escape, words(ws, layer))))
    return lambda t: [(m.start(), m.end()) for m in r.finditer(t)]


def jamo(p):
    r = re.compile(p)
    def f(t):
        j, w = decompose(t)
        return [(w[m.start()], w[m.end() - 1] + 1) for m in r.finditer(j)]
    return f


def near(fa, fb, n):
    def f(t):
        A, B = fa(t), fb(t); ends = [e for _, e in B]
        out = []
        for s, e in A:
            k = bisect.bisect_right(ends, s - n)          # first b with b.end + n > s
            if k < len(B) and B[k][0] < e + n: out.append((s, e))
        return out
    return f


JOBS = ["순사", "순검", "경찰", "경관", "형사", "탐정", "재판소", "판사", "검사", "변호사", "의사", "교사", "기자", "학생"]
LAW3 = ["순사", "순검", "경찰", "경관", "형사", "재판소", "재판", "법정", "판사", "검사", "변호사", "감옥", "징역"]
WOMEN = ["부인", "낭자", "소져", "소저", "처녀", "아씨", "계집", "녀학생", "여학생"]
LAW10 = ["순사", "순검", "경찰", "경관", "형사", "재판소", "판사", "검사", "변호사", "징역"]
GS = ("고대", "신")
BIG5 = ("新舊書林", "博文書館", "唯一書館", "朝鮮書館", "德興書林")

# file, layer, filter, matcher, group keys, top, examples
QUERIES = [
    ("q01.dq", "kept", lambda b: b["series"] in GS, lits(JOBS, "kept"), ["series"], None, 0),
    ("q02.dq", "key", lambda b: b["series"] in GS, lits(JOBS, "key"), ["series"], None, 0),
    ("q03.dq", "kept", lambda b: b["series"] in GS, near(lits(LAW3, "kept"), lits(WOMEN, "kept"), 30), ["series"], None, 3),
    ("q04.dq", "kept", lambda b: b["series"] in GS, jamo("[ᄃᄐ][ᅣᅧᅭᅲ]"), ["series"], None, 0),
    ("q05.dq", "kept", lambda b: b["year"] >= 1900, jamo("ᆞ"), ["decade"], None, 0),
    ("q06.dq", "kept", lambda b: b["publisher"] in BIG5, jamo("[ᄭᄯᄲ]"), ["publisher"], None, 0),
    ("q07.dq", "kept", lambda b: b["kin"] == "춘향전", jamo("ᆞ"), ["kin", "title"], None, 0),
    ("q08.dq", "kept", lambda b: b["series"] == "신", lits(["기차", "정거장", "뎡거장", "전보", "뎐보", "신문", "병원", "학교", "학당"], "kept"), ["type"], None, 0),
    ("q09.dq", "kept", lambda b: b["series"] == "신" and b["year"] >= 1900, lits(["자유결혼", "자유연애", "연애", "련애", "사랑"], "kept"), ["decade"], None, 0),
    ("q10.dq", "kept", lambda b: b["series"] == "고대", lits(LAW10, "kept"), ["title"], 12, 4),
]


def key_of(b, k):
    if k == "decade": return "미상" if b["year"] == 0 else str(b["year"] // 10 * 10)
    if k == "publisher": return b["publisher"] or "미상"
    if k == "kin": return b["kin"] or "(없음)"
    return b[k]


def answer(books, sha, qfile, layer, keep, find, group, top, examples):
    qsha = hashlib.sha256(open(f"{Q}/{qfile}", "rb").read()).hexdigest()
    g, ex, sel, total = {}, [], 0, 0
    for b in books:
        if not keep(b): continue
        t = b[layer]; hits = find(t); sel += 1; total += len(hits)
        a = g.setdefault(tuple(key_of(b, k) for k in group), [0, 0, 0, 0])
        a[0] += len(hits); a[1] += bool(hits); a[2] += 1; a[3] += len(t)
        for s, e in hits[:max(0, examples - len(ex))]:
            ex.append(dict(id=b["id"], title=b["title"], at=s, context=t[max(0, s - 10):s] + "【" + t[s:e] + "】" + t[e:e + 10]))
    rows = sorted(g.items())
    if top: rows = sorted(rows, key=lambda r: -r[1][0])[:top]
    def rate(c, n):
        if n == 0: return None
        m = c * 10_000_000 // n; return f"{m // 1000}.{m % 1000:03d}"
    groups = [dict(key=list(k), count=a[0], books=a[1], total=a[2], chars=a[3], rate=rate(a[0], a[3])) for k, a in rows]
    name = re.search(r'^name "(.*)"', open(f"{Q}/{qfile}").read(), re.M).group(1)
    return dict(name=name, layer=layer, corpus_sha256=sha, query_sha256=qsha, books_selected=sel, matches=total, groups=groups, examples=ex)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "data/rl/c4_python.json"
    sha = hashlib.sha256(open(CORPUS, "rb").read()).hexdigest()
    books = [json.loads(l) for l in open(CORPUS, encoding="utf-8")]
    rows = []
    for q in QUERIES:
        t = time.perf_counter(); v = answer(books, sha, *q); dt = time.perf_counter() - t
        py = json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        rs = {}
        for engine in ("walk", "compiled"):
            r = subprocess.run([BIN, "run", f"{Q}/{q[0]}", engine], capture_output=True, text=True, check=True)
            rs[engine] = r.stdout.strip()
        rows.append(dict(file=q[0], name=v["name"], python_s=round(dt, 4), matches=v["matches"], same_walk=py == rs["walk"], same_compiled=py == rs["compiled"],
                         python_sha256=hashlib.sha256(py.encode()).hexdigest(), rust_sha256=hashlib.sha256(rs["compiled"].encode()).hexdigest(), result=v))
        print(q[0], v["matches"], "walk", py == rs["walk"], "compiled", py == rs["compiled"], f"{dt:.3f}s", flush=True)
    json.dump(dict(corpus_sha256=sha, all_same=all(r["same_walk"] and r["same_compiled"] for r in rows), queries=rows), open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__": main()
