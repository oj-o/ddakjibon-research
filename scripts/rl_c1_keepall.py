"""Study ⑩ C1 follow-up: dh_people_analyze with every tie kept (no name or quote filter); argv[1] = output folder holding a people.jsonl link. Character networks from the two open models (EXPERIMENT_DH.md, question 6): size, concentration on the centre, share of hostile ties, women; by type. Group-weighted."""
import collections, json, re
import numpy as np, networkx as nx
from pathlib import Path
import openai_study as s
from dh_data import documents
from genre_catalog import load
from genre_reuse import flat

OUT = Path(__import__("sys").argv[1]); HOSTILE = {"해침", "전쟁 상대"}; KIN_TIES = {"어버이와 자식", "부부", "첩과 남편", "동기간", "친척", "정혼·연인"}


def found(q, key):
    k = flat(q); return len(k) >= 6 and (k in key or sum(k[i:i + 5] in key for i in range(len(k) - 4)) >= max(2, (len(k) - 4) / 2))


def main():
    docs = {d["id"]: d for d in documents()}; raw = {r["id"]: r["text"] for r in load()}; key = {i: flat(raw[i]) for i in docs}; rows = [json.loads(l) for l in open(OUT / "people.jsonl")]; per = collections.defaultdict(dict)
    for r in rows:
        if r["status"] != "ok" or r["doc"] not in docs: continue
        o = r["output"]; names = {p["name"]: p for p in o["people"]}; ties = [t for t in o["ties"] if t["a"] != t["b"]]; ok = ties
        g = nx.Graph(); g.add_nodes_from(names)
        for t in ok:
            if t["a"] in names and t["b"] in names: g.add_edge(t["a"], t["b"])
        deg = sorted((d for _, d in g.degree()), reverse=True); n = g.number_of_nodes(); m = len(ok)
        per[r["doc"]][r["model"]] = dict(people=len(names), ties=len(ties), quoted=len(ok), hostile=sum(t["tie"] in HOSTILE for t in ok) / max(1, m), kin=sum(t["tie"] in KIN_TIES for t in ok) / max(1, m),
            centre=deg[0] / max(1, sum(deg) / 2) if deg else 0, women=sum(p["sex"] == "여" for p in names.values()) / max(1, n), centre_women=any(p["sex"] == "여" for p in names.values() if p["side"] == "중심인물"), harmers=sum(p["side"] == "해치는 편" for p in names.values()) / max(1, n),
            parts=nx.number_connected_components(g), names=sorted(names), tielist=[(t["a"], t["b"], t["tie"]) for t in ok])
    out = {"books": {}, "types": {}, "agree": {}}; fields = ("people", "quoted", "hostile", "kin", "centre", "women", "harmers")
    share = [v["qwen"]["quoted"] / max(1, v["qwen"]["ties"]) for v in per.values() if "qwen" in v] + [v["gemma"]["quoted"] / max(1, v["gemma"]["ties"]) for v in per.values() if "gemma" in v]; out["quotes_found"] = round(float(np.mean(share)), 3)
    for f in fields + ("centre_women",):
        a = [(v["qwen"][f], v["gemma"][f]) for v in per.values() if len(v) == 2]; out["agree"][f] = round(float(np.corrcoef(*zip(*a))[0, 1]), 3) if len(a) > 2 else None
    same = []
    for v in per.values():
        if len(v) == 2: x, y = ({flat(n) for n in v[m]["names"]} for m in ("qwen", "gemma")); same.append(len(x & y) / max(1, len(x | y)))
    out["agree"]["same_names"] = round(float(np.mean(same)), 3); rng = np.random.default_rng(0)
    for i, v in per.items():
        d = docs[i]; both = {f: float(np.mean([v[m][f] for m in v])) for f in fields + ("centre_women",)}; out["books"][i[-5:]] = dict(title=d["title"], type=d["type"], series=d["series"], year=d["year"], group=d["group"], **{k: round(x, 3) for k, x in both.items()}, ties={m: v[m]["tielist"] for m in v})
    for t in sorted({b["type"] for b in out["books"].values()}):
        bs = [b for b in out["books"].values() if b["type"] == t]; gs = collections.defaultdict(list); [gs[b["group"]].append(b) for b in bs]; G = list(gs.values()); row = dict(books=len(bs), groups=len(G))
        for f in fields + ("centre_women",):
            vals = np.array([np.mean([b[f] for b in g]) for g in G]); boot = [rng.choice(vals, len(vals)).mean() for _ in range(2000)]; row[f] = [round(float(vals.mean()), 3), *[round(float(q), 3) for q in np.percentile(boot, [2.5, 97.5])]]
        out["types"][t] = row
    json.dump(out, open(OUT / "people_analysis.json", "w"), ensure_ascii=False); print(out["quotes_found"], out["agree"]); [print(t, r) for t, r in out["types"].items()]


if __name__ == "__main__": main()
