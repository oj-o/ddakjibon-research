"""Study ⑩ C1 helper: for the quotes that dh_people_analyze.found() rejects, is the quote there verbatim after all
(spaces removed, NFC)? Separates checker blind spots (hanja-heavy quotes give a short Hangul key) from quotes that are not in the text.
Writes data/rl/c1_quote_recheck.json."""
import json, re, sys, unicodedata, collections
sys.path.insert(0, "scripts")
from genre_catalog import load
from genre_reuse import flat

raw = {r["id"]: r["text"] for r in load()}
norm = lambda s: re.sub(r"\s+", "", unicodedata.normalize("NFC", s))
key = {}; Q = json.load(open("data/rl/c1_quotes.json")); out = []; c = collections.Counter()
for r in map(json.loads, open("data/dh/people.jsonl", encoding="utf-8")):
    d = r["doc"]; ok = Q[f"{r['model']}|{d}"]
    if d not in key: key[d] = norm(raw[d])
    for i, t in enumerate(r["output"]["ties"]):
        if ok[i]: continue
        q = norm(t["quote"]); verb = q in key[d]; short = len(flat(t["quote"])) < 6; dots = "..." in t["quote"] or "…" in t["quote"]
        hang = len(re.findall(r"[가-힣]", q)) / max(1, len(q))
        why = "verbatim_but_key_short" if verb and short else "verbatim" if verb else "ellipsis_stitched" if dots else "not_in_text"
        c[(r["model"], why)] += 1; out.append(dict(model=r["model"], doc=d, tie=i, quote=t["quote"], why=why, hangul_share=round(hang, 2)))
json.dump(dict(counts={f"{m}|{w}": n for (m, w), n in sorted(c.items())}, rows=out), open("data/rl/c1_quote_recheck.json", "w"), ensure_ascii=False, indent=0)
print(c)
S = {(s["model"], s["doc"], s["item"]["Tie"]) for s in json.load(open("data/rl/c1_sample.json")) if s["kind"] == "quote_not_found"}
for o in out:
    if (o["model"], o["doc"], o["tie"]) in S: print(o["doc"][-5:], o["tie"], o["why"], o["quote"][:40])
