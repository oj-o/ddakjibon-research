"""Study ⑩ C1 helper: for every tie of data/dh/people.jsonl, is the quote found in the book's text? Uses the same test as
dh_people_analyze.found() (flat spelling key, whole or half of the 5-grams). CPU only. Writes data/rl/c1_quotes.json."""
import json, sys
sys.path.insert(0, "scripts")
from genre_catalog import load
from genre_reuse import flat
from dh_people_analyze import found

raw = {r["id"]: r["text"] for r in load()}; key = {}; out = {}
for r in map(json.loads, open("data/dh/people.jsonl", encoding="utf-8")):
    d = r["doc"]
    if d not in key: key[d] = flat(raw[d])
    out[f"{r['model']}|{d}"] = [bool(found(t["quote"], key[d])) for t in (r.get("output") or {}).get("ties", [])]
json.dump(out, open("data/rl/c1_quotes.json", "w"), ensure_ascii=False)
print(len(out), sum(map(len, out.values())), sum(sum(v) for v in out.values()))
