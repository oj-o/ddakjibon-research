"""Characters and society: who the characters of each book are, who harms whom, and how this changes between the two series
and over time. Input: data/dh/people.jsonl (two open models listed up to 12 characters and 18 ties per book, with sex, side and a
one-line description) and data/nv/read.jsonl (the protagonist's start, end, rise, closer). CPU only. Writes data/ch/people.json.

Rules fixed before looking at the results:
- A character's social place comes from keyword rules on the model's one-line description (ROLE, first match in order),
  after dropping every 'X의' phrase (another person's name or title). Revised once after reading the first 60 checks (2026-12-23).
  The rules are checked against 200 random descriptions written to data/ch/rule_check.tsv (for reading; no person checks here).
- Each model is a separate coder. A difference counts only if both models' 95% intervals exclude 0 in the same direction.
- Unit: the book (shares within a book), intervals by resampling leakage groups (2,000), Holm over the tests of each table.
- Periods: ~1913, 1914~16, 1917~19, 1920~ (the narrative study's)."""
import collections, json, re, sys
import numpy as np
from pathlib import Path
sys.path.insert(0, "scripts")
from dh_data import documents
OUT = Path("data/ch"); OUT.mkdir(exist_ok=True); B = 2000; rng = np.random.default_rng(3)
PERIODS = {"~1913": (0, 1913), "1914~16": (1914, 1916), "1917~19": (1917, 1919), "1920~": (1920, 2000)}
period = lambda y: next((k for k, (a, b) in PERIODS.items() if y and a <= y <= b), None)
ROLE = [  # (place, pattern) — order matters: the first match wins
    ("근대 직업·지식인", r"학생|유학|의학|박사|교사|교장|의사|기자|신문|은행|회사|사장|지배인|순사|경찰|형사|탐정|변호사|판사|검사|목사|배우|음악가|사무원|졸업|학교|전도|간호|직공|공장|기생충"),
    ("왕실", r"왕자|공주|왕비|황후|태자|세자|황제|임금|국왕|[가-힣]?왕(?:으로|이다|이자|의|$| )|천자|텬자|대왕|군주|통치자|창업주"),
    ("초월·종교", r"승려|스님|중이|도사|선관|선녀|신선|옥황|상뎨|상제|부처|보살|귀신|용왕|요괴|여우|무당|노승|산신|혼령|도승|천신|텬신|신령"),
    ("기생·화류", r"기생|퇴기|창기|작부|기녀|창녀"),
    ("하인·예속", r"하인|하녀|시비|종으로|종이|노비|머슴|시녀|유모|몸종|마부|교군|노복|비자|궁녀|심부름"),
    ("고관·벼슬", r"승상|재상|상서|상셔|판서|판셔|한림|학사|정승|대신|부사|군수|태수|감사|어사|사또|관리|벼슬|참판|좌수|현령|원님|관원|포교|아전|이방|병부|추밀|츄밀|시랑|도독"),
    ("무장", r"장수|장군|대원수|원수로|병사|군사|대장|부장|선봉"),
    ("상인·부자", r"상인|장사|부자|부호|객주|거부|재산가|대금업|고리대"),
    ("양반·선비", r"선비|양반|진사|생원|처사|학자|도령|소저|소져|공자|명문|재상가|사대부"),
    ("서민·빈민", r"농부|어부|나무꾼|백성|가난|촌|걸인|거지|과부|노파|할멈|노인|평민|소작"),
    ("도적·악당", r"(?<!주)도적|강도|악한|사기|불한당|무뢰|협잡|건달|깡패"),
]
KIN_HARM = [("계모·후처", r"계모|후처|의붓|서모"), ("첩", r"첩"), ("시댁", r"시어머니|시아버지|시누이|시댁|시부모|싀"),
            ("형제·친척", r"형|아우|동생|삼촌|숙부|조카|친척|사촌|오라비|누이|동서|외삼촌"), ("남편·아내", r"남편|아내|본처|정실")]


def own(who):
    """The character's own words: drop every 'X의' (another person's title or name), so 박판서의 딸 is a daughter, not an official."""
    return re.sub(r"\S+의(?=\s|$)", " ", who)


def place(who):
    who = own(who)
    for k, p in ROLE:
        if re.search(p, who): return k
    return "그 밖"


def kinharm(who):
    for k, p in KIN_HARM:
        if re.search(p, who): return k
    return None


def gstats(vals, groups):
    v, g = np.asarray(vals, float), np.asarray(groups); u = sorted(set(g)); idx = [np.flatnonzero(g == x) for x in u]
    s, n = np.array([v[i].sum() for i in idx]), np.array([len(i) for i in idx]); boot = []
    for _ in range(B):
        k = rng.integers(0, len(u), len(u)); boot.append(s[k].sum() / n[k].sum())
    return round(float(v.mean()), 3), [round(float(q), 3) for q in np.percentile(boot, [2.5, 97.5])]


def gdiff(va, ga, vb, gb):
    """mean(b) - mean(a), groups resampled within each side; two-sided p from the bootstrap."""
    def prep(v, g):
        v, g = np.asarray(v, float), np.asarray(g); u = sorted(set(g)); idx = [np.flatnonzero(g == x) for x in u]
        return np.array([v[i].sum() for i in idx]), np.array([len(i) for i in idx])
    (sa, na), (sb, nb) = prep(va, ga), prep(vb, gb); d = []
    for _ in range(B):
        i, j = rng.integers(0, len(sa), len(sa)), rng.integers(0, len(sb), len(sb)); d.append(sb[j].sum() / nb[j].sum() - sa[i].sum() / na[i].sum())
    d = np.array(d); m = float(np.mean(vb) - np.mean(va)); p = min(1., 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1 / B)
    return dict(diff=round(m, 3), ci=[round(float(q), 3) for q in np.percentile(d, [2.5, 97.5])], p=round(p, 4))


def holm(tests):
    ks = sorted(tests, key=lambda k: tests[k]["p"]); run = 0
    for i, k in enumerate(ks): run = max(run, min(1., tests[k]["p"] * (len(ks) - i))); tests[k]["p_holm"] = round(run, 4)
    return tests


def main():
    docs = {d["id"]: d for d in documents()}; P = collections.defaultdict(dict)
    for r in map(json.loads, open("data/dh/people.jsonl", encoding="utf-8")):
        if r.get("output") and r["doc"] in docs: P[r["doc"]][r["model"]] = r["output"]
    models = ["gemma", "qwen"]; books = [d for d in P if all(m in P[d] for m in models)]
    # rule check sample
    allp = [(m, d, p) for d in books for m in models for p in P[d][m].get("people", [])]
    with open(OUT / "rule_check.tsv", "w", encoding="utf-8") as f:
        for k in rng.choice(len(allp), 200, replace=False): m, d, p = allp[k]; f.write(f"{m}\t{docs[d]['title']}\t{p['who']}\t{place(p['who'])}\t{kinharm(p['who']) or ''}\n")
    # per book, per model features
    F = collections.defaultdict(dict)
    for d in books:
        for m in models:
            ppl = P[d][m].get("people", []); ties = P[d][m].get("ties", [])
            if not ppl: continue
            pl = [place(p["who"]) for p in ppl]; harm = [p for p in ppl if p["side"] == "해치는 편"]; cen = [p for p in ppl if p["side"] == "중심인물"]
            f = {f"place:{k}": pl.count(k) / len(pl) for k, _ in ROLE + [("그 밖", "")]}
            f.update({"women": np.mean([p["sex"] == "여" for p in ppl]), "harmers": len(harm) / len(ppl)})
            if harm:
                f["harm_women"] = np.mean([p["sex"] == "여" for p in harm])
                hp = [place(p["who"]) for p in harm]; f.update({f"harm_place:{k}": hp.count(k) / len(hp) for k, _ in ROLE + [("그 밖", "")]})
                kh = [kinharm(p["who"]) for p in harm]; f["harm_kin"] = np.mean([k is not None for k in kh])
                f.update({f"harm_kin:{k}": np.mean([x == k for x in kh]) for k, _ in KIN_HARM})
            if cen:
                f["centre_women"] = np.mean([p["sex"] == "여" for p in cen]); cp = [place(p["who"]) for p in cen]
                f.update({f"centre_place:{k}": cp.count(k) / len(cp) for k, _ in ROLE + [("그 밖", "")]})
            tt = [t["tie"] for t in ties if t.get("tie")]
            if tt: f.update({f"tie:{k}": tt.count(k) / len(tt) for k in ("어버이와 자식", "부부", "첩과 남편", "동기간", "정혼·연인", "친척", "주인과 하인", "군신", "상관과 부하", "스승과 제자", "벗", "도움", "해침", "전쟁 상대")})
            F[d][m] = f
    keys = sorted({k for d in F for m in F[d] for k in F[d][m]})
    series = lambda d: docs[d]["series"]; out = dict(books=len(books), models=models, rules=[k for k, _ in ROLE], kin_rules=[k for k, _ in KIN_HARM])
    # 1. series: old vs new, each model
    tab = {}
    for k in keys:
        row = {}
        for m in models:
            a = [d for d in F if m in F[d] and k in F[d][m] and series(d) == "고대"]; b = [d for d in F if m in F[d] and k in F[d][m] and series(d) == "신"]
            if len(a) < 10 or len(b) < 10: continue
            va, vb = [F[d][m][k] for d in a], [F[d][m][k] for d in b]
            row[m] = dict(old=gstats(va, [docs[d]["group"] for d in a]), new=gstats(vb, [docs[d]["group"] for d in b]), n=[len(a), len(b)], **gdiff(va, [docs[d]["group"] for d in a], vb, [docs[d]["group"] for d in b]))
        if len(row) == 2: tab[k] = row
    for m in models: holm({k: v[m] for k, v in tab.items()})
    for k, v in tab.items():
        v["both"] = all(v[m]["p_holm"] <= .05 for m in models) and len({np.sign(v[m]["diff"]) for m in models}) == 1
    out["series"] = tab
    # 2. periods within each series (and all books): mean per period, each model
    per = {}
    for s in ("고대", "신", None):
        for k in keys:
            row = {}
            for m in models:
                cells = {}
                for pk in PERIODS:
                    ds = [d for d in F if m in F[d] and k in F[d][m] and period(docs[d]["year"]) == pk and (s is None or series(d) == s)]
                    if len(ds) >= 8: cells[pk] = [*gstats([F[d][m][k] for d in ds], [docs[d]["group"] for d in ds]), len(ds)]
                if len(cells) >= 3: row[m] = cells
            if len(row) == 2: per.setdefault(s or "모두", {})[k] = row
    out["periods"] = per
    # trend test: first period vs 1920~ among 신 books, both models
    tr = {}
    for k in keys:
        row = {}
        for m in models:
            a = [d for d in F if m in F[d] and k in F[d][m] and series(d) == "신" and period(docs[d]["year"]) == "~1913"]
            b = [d for d in F if m in F[d] and k in F[d][m] and series(d) == "신" and period(docs[d]["year"]) == "1920~"]
            if len(a) >= 8 and len(b) >= 8: row[m] = gdiff([F[d][m][k] for d in a], [docs[d]["group"] for d in a], [F[d][m][k] for d in b], [docs[d]["group"] for d in b])
        if len(row) == 2: tr[k] = row
    for m in models: holm({k: v[m] for k, v in tr.items()})
    for k, v in tr.items(): v["both"] = all(v[m]["p_holm"] <= .05 for m in models) and len({np.sign(v[m]["diff"]) for m in models}) == 1
    out["new_1913_vs_1920"] = tr
    # 3. by type: main shares, model mean
    out["types"] = {}
    for t in sorted({docs[d]["type"] for d in F}):
        ds = [d for d in F if docs[d]["type"] == t]
        out["types"][t] = {k: round(float(np.mean([F[d][m][k] for d in ds for m in models if k in F[d].get(m, {})])), 3) for k in keys if any(k in F[d].get(m, {}) for d in ds for m in models)} | {"books": len(ds)}
    # 4. protagonist arcs: sex of the protagonist (both models agree on the first central character's sex) x agreed nv_read answers
    R = collections.defaultdict(dict)
    for r in map(json.loads, open("data/nv/read.jsonl", encoding="utf-8")):
        if r["status"] == "ok" and r["module"] == "tell": R[r["doc"]][r["model"]] = r["output"]
    def sex(d):
        s = set()
        for m in models:
            c = [p for p in P[d][m].get("people", []) if p["side"] == "중심인물"] or P[d][m].get("people", [])[:1]
            s.add(c[0]["sex"] if c else None)
        return s.pop() if len(s) == 1 else None
    arcs = collections.defaultdict(lambda: collections.defaultdict(collections.Counter)); n_arc = collections.Counter()
    for d in books:
        sx = sex(d)
        if sx not in ("남", "여") or len(R.get(d, {})) < 2: continue
        n_arc[(series(d), sx)] += 1
        for item in ("start", "end", "rise", "closer", "value"):
            a = {R[d][m].get(item) for m in models}
            if len(a) == 1: arcs[f"{series(d)}·{sx}"][item][a.pop()] += 1
    out["arcs"] = {k: {i: dict(c.most_common()) for i, c in v.items()} for k, v in arcs.items()}; out["arc_books"] = {f"{a}·{b}": n for (a, b), n in n_arc.items()}
    # rise route by protagonist sex (both series together): marriage share, women vs men
    rise = {sx: [] for sx in ("남", "여")}; grp = {sx: [] for sx in ("남", "여")}
    for d in books:
        sx = sex(d); a = {R.get(d, {}).get(m, {}).get("rise") for m in models}
        if sx in rise and len(a) == 1 and None not in a and a != {"오르지 않음"}: rise[sx].append(float(a.pop() == "혼인")); grp[sx].append(docs[d]["group"])
    out["rise_by_marriage"] = dict(men=[*gstats(rise["남"], grp["남"])] + [len(rise["남"])], women=[*gstats(rise["여"], grp["여"])] + [len(rise["여"])], **gdiff(rise["남"], grp["남"], rise["여"], grp["여"]))
    # 5. the most frequent harmer descriptions, by series (examples to read)
    ex = collections.defaultdict(collections.Counter)
    for d in books:
        for m in models:
            for p in P[d][m].get("people", []):
                if p["side"] == "해치는 편": ex[series(d)][kinharm(p["who"]) or place(p["who"])] += 1
    out["harmer_counts"] = {s: dict(c.most_common()) for s, c in ex.items()}
    json.dump(out, open(OUT / "people.json", "w"), ensure_ascii=False, indent=1)
    for k, v in tab.items():
        if v["both"]: print("series", k, {m: (v[m]["old"][0], v[m]["new"][0], v[m]["diff"], v[m]["p_holm"]) for m in models})
    for k, v in tr.items():
        if v["both"]: print("1913→1920", k, {m: (v[m]["diff"], v[m]["p_holm"]) for m in models})
    print("arcs", out["arc_books"], out["rise_by_marriage"])


if __name__ == "__main__":
    main()
