"""Study ⑩ C1 helper: print the 50 sampled failures (data/rl/c1_sample.json) with what is needed to judge them:
title, the record's people, the failing tie, the other tie (duplicates), and for quotes the closest passage of the text."""
import json, sys
sys.path.insert(0, "scripts")
from genre_catalog import load
from genre_reuse import flat

raw = {r["id"]: r for r in load()}
rows = {(r["model"], r["doc"]): r for r in map(json.loads, open("data/dh/people.jsonl", encoding="utf-8"))}
for s in json.load(open("data/rl/c1_sample.json", encoding="utf-8")):
    r = rows[(s["model"], s["doc"])]; o = r["output"]; book = raw[s["doc"]]
    print(f"=== #{s['sample_no']} {s['kind']} {s['model']} {book['title']} ({s['doc'][-5:]}) item={s['item']}")
    print("  detail:", s["detail"])
    item = s["item"]
    if s["kind"] in ("too_many_centres", "no_centre", "duplicate_name") or (isinstance(item, dict) and "Person" in item):
        for p in o["people"]: print("   P", p["name"], p["sex"], p["side"], "|", p["who"])
    if isinstance(item, dict) and "Tie" in item:
        t = o["ties"][item["Tie"]]; print("  tie:", json.dumps(t, ensure_ascii=False))
        if s["kind"] == "target_missing": print("  names:", [p["name"] for p in o["people"]])
        if s["kind"] == "sex_conflict": print("  sexes:", {p["name"]: p["sex"] for p in o["people"] if p["name"] in (t["a"], t["b"])}, [p["who"] for p in o["people"] if p["name"] in (t["a"], t["b"])])
        if s["kind"] == "duplicate_tie":
            for j, u in enumerate(o["ties"]):
                if j != item["Tie"] and {u["a"], u["b"]} == {t["a"], t["b"]}: print("  other:", j, json.dumps(u, ensure_ascii=False))
        if s["kind"] == "quote_not_found":
            key, where = flat(book["text"], places=True); q = flat(t["quote"])
            best = max(range(max(1, len(key) - len(q))), key=lambda i: sum(q[k:k + 3] in key[i:i + len(q) + 6] for k in range(0, max(1, len(q) - 2), 2))) if q else 0
            a = where[best] if best < len(where) else 0; print("  closest:", book["text"][max(0, a - 10): a + len(t["quote"]) + 30].replace("\n", " "))
