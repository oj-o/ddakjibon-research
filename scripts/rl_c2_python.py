"""Study ⑩ C2 helper: the reference answers. Runs ch_people.place() and kinharm() (unchanged, imported) on every one-line
description in data/dh/people.jsonl, and saves the original ROLE/KIN_HARM pattern strings. Writes data/rl/c2_python.json."""
import json, re, sys
sys.path.insert(0, "scripts")
import ch_people as c

rows = []
for r in map(json.loads, open("data/dh/people.jsonl", encoding="utf-8")):
    for i, p in enumerate((r.get("output") or {}).get("people", [])):
        rows.append(dict(model=r["model"], doc=r["doc"], i=i, who=p["who"], side=p["side"], own=c.own(p["who"]), place=c.place(p["who"]), kin=c.kinharm(p["who"])))
import inspect
own_pat = re.search(r're\.sub\(r"(.*?)", " "', inspect.getsource(c.own)).group(1)
json.dump(dict(own=own_pat, role=c.ROLE, kin=c.KIN_HARM, rows=rows), open("data/rl/c2_python.json", "w"), ensure_ascii=False)
print(len(rows))
